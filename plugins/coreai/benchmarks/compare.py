"""Prepare equivalent models and run rotating host-to-host comparisons."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys

import numpy as np
from importlib.metadata import version


def command(args, **kwargs):
    return subprocess.check_output([str(a) for a in args], text=True, **kwargs)


def save_fixture(folder, graph, inputs, expected):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "graph.json").write_text(json.dumps(graph, separators=(",", ":")))
    request = {}
    for index, (value_id, values) in enumerate(zip(graph["inputs"], inputs)):
        value = graph["values"][value_id]
        assert value["tensor"]["dtype"] == "float32"
        assert values.size == math.prod(value["tensor"]["shape"])
        values.astype("<f4").tofile(folder / f"input-{index}.f32")
        request[value["name"]] = {"dtype": "float32", "shape": value["tensor"]["shape"], "data": values.tolist()}
    output = graph["values"][graph["outputs"][0]]["tensor"]
    assert len(graph["outputs"]) == 1 and output["dtype"] == "float32"
    assert expected.size == math.prod(output["shape"])
    expected.astype("<f4").tofile(folder / "expected.f32")
    (folder / "inputs.json").write_text(json.dumps(request))
    (folder / "expected.json").write_text(json.dumps({"dtype": "float32", "shape": output["shape"], "data": expected.tolist()}))


def prepare_fixtures(args, env):
    for batch in (1, 32, 128, 256):
        source = args.dense / f"case{batch}"
        save_fixture(args.output / f"dense{batch}", json.loads((source / "graph.json").read_text()),
                     [np.fromfile(source / "x.bin", "<f4")], np.fromfile(source / "expected.bin", "<f4"))
    source = args.mlp
    save_fixture(args.output / "mlp", json.loads((source / "graph.json").read_text()),
                 [np.fromfile(source / "x.bin", "<f4")], np.fromfile(source / "expected.bin", "<f4"))
    attention = args.root / "crates/g0-ir/tests/fixtures/runtime-attention.json"
    references = (attention.parent / "runtime-attention-ort.txt").read_text().splitlines()
    for i, (batch, sequence) in enumerate(((1, 3), (4, 7), (2, 1))):
        shape = f"{batch},{sequence},4"
        graph = json.loads(command([args.cli, "json", attention, "--shape", f"X={shape}", "--shape", f"V={shape}"], env=env))
        values = np.arange(batch * sequence * 4, dtype=np.float32) / np.float32(10) - np.float32(1)
        expected = np.asarray(references[i].split(), dtype=np.float32)
        save_fixture(args.output / f"attention{batch}x{sequence}", graph, [values, values], expected)


def compile_models(args, env, folder):
    graph = json.loads((folder / "graph.json").read_text())
    emitted = command([args.cli, "coreai", folder / "graph.json"], env=env)
    (folder / "model.py").write_text(emitted)
    command([sys.executable, "-B", folder / "model.py", folder / "model.aimodel"])
    (folder / "model.rs").write_text(command([args.cli, "rust", folder / "graph.json"], env=env))
    inputs = ",".join(f'&load("input-{i}.f32")' for i in range(len(graph["inputs"])))
    call = ",".join(f"std::hint::black_box(inputs[{i}])" for i in range(len(graph["inputs"])))
    source = f'''
include!("model.rs");
fn load(name: &str) -> Vec<f32> {{
    std::fs::read(name).unwrap().chunks_exact(4).map(|p| f32::from_le_bytes(p.try_into().unwrap())).collect()
}}
fn main() {{
    let inputs = [{inputs}];
    let expected = load("expected.f32");
    for i in 0..111 {{
        let t = std::time::Instant::now();
        let actual = std::hint::black_box(run_{graph["name"]}({call}));
        let ns = t.elapsed().as_nanos();
        assert_eq!(actual.len(), expected.len());
        let mut err = 0.0f32;
        for (a,b) in actual.iter().zip(&expected) {{
            assert!(a.is_finite() && (a-b).abs() <= 1e-4+1e-4*b.abs());
            err = err.max((a-b).abs());
        }}
        println!("{{i}} {{ns}} {{err}}");
    }}
}}
'''
    # The generated graph names in the fixture are already valid Rust identifiers.
    (folder / "bench.rs").write_text(source)
    command(["rustc", "+1.99.1", "--edition", "2021", "-C", "opt-level=3", "bench.rs", "-o", "rust-bench"], cwd=folder)
    return graph["name"]


def measure(args, folder, entrypoint, round_index, engine):
    raw = folder / f"{engine}-{round_index}.txt"
    input_args = [folder / "model.aimodel", entrypoint, folder / "inputs.json", folder / "expected.json"]
    if engine == "cubecl":
        command_args = [args.cube, "prepared", "auto", round_index, folder]
    elif engine == "rust":
        command_args = [folder / "rust-bench"]
    elif engine.startswith("python_"):
        command_args = [sys.executable, "-B", Path(__file__).with_name("python_bench.py"), *input_args, engine.split("_", 1)[1]]
    else:
        command_args = [args.native, *input_args, engine.split("_", 1)[1]]
    with raw.open("w") as output, raw.with_suffix(".stderr").open("w") as errors:
        subprocess.run([str(a) for a in command_args], cwd=folder, stdout=output, stderr=errors, check=True)
    lines = raw.read_text().splitlines()
    assert len(lines) == 111, raw
    rows = [line.split(",") if engine == "cubecl" else line.split() for line in lines]
    index, duration, error, setup = (3, 4, 6, 5) if engine == "cubecl" else (0, 1, 2, 3)
    assert [int(r[index]) for r in rows] == list(range(111))
    return {"warm": [int(r[duration]) / 1000 for r in rows[11:]], "first": int(rows[0][duration]) / 1000,
            "setup": int(rows[0][setup]) / 1000 if len(rows[0]) > setup else None,
            "error": max(float(r[error]) for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    for name in ("dense", "mlp", "output", "cli", "emitter", "native", "cube"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for key, value in vars(args).items():
        setattr(args, key, value.absolute())
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PATH=str(args.emitter.parent) + os.pathsep + os.environ.get("PATH", ""))
    prepare_fixtures(args, env)
    engines = ["python_auto", "python_cpu", "native_auto", "native_cpu", "native_gpu", "native_ane", "cubecl", "rust"]
    available = json.loads(command([args.native.with_name("g0-ir-coreai-run"), "--available-compute"]))
    engines = [e for e in engines if not e.startswith("native_") or e.split("_", 1)[1] in available]
    fixtures = sorted(p for p in args.output.iterdir() if p.is_dir())
    entrypoints = {folder: compile_models(args, env, folder) for folder in fixtures}
    metadata = {"platform": platform.platform(), "revision": command(["git", "rev-parse", "HEAD"], cwd=args.root).strip(),
                "macos": command(["sw_vers"]).strip(), "swift": command(["xcrun", "swiftc", "--version"]).strip(),
                "rust": command(["rustc", "+1.99.1", "--version"]).strip(), "coreai_core": version("coreai-core"),
                "native_binary_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(),
                "cubecl_binary_sha256": hashlib.sha256(args.cube.read_bytes()).hexdigest(),
                "source_hashes": {str(p.relative_to(args.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [args.root / "plugins/coreai/native/Tensor.swift",
                                            args.root / "plugins/coreai/native/PreparedSession.swift",
                                            args.root / "plugins/coreai/native/Benchmark.swift",
                                            args.root / "plugins/coreai/benchmarks/compare.py",
                                            args.root / "plugins/coreai/benchmarks/python_bench.py",
                                            args.root / "plugins/cubecl/src/bin/g0-ir-cubecl-bench.rs"]},
                "rounds": 4, "warm_samples_per_round": 100, "warmups": 10,
                "arguments": {k: str(v) for k, v in vars(args).items()}, "engines": engines,
                "fixture_hashes": {str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for folder in fixtures for p in folder.iterdir() if p.suffix in {".json", ".f32"}}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    measurements = {(folder.name, engine): [] for folder in fixtures for engine in engines}
    for round_index in range(4):
        for folder in fixtures:
            for engine in engines[round_index:] + engines[:round_index]:
                print(folder.name, engine, round_index, flush=True)
                values = measure(args, folder, entrypoints[folder], round_index, engine)
                measurements[folder.name, engine].append(values)
    with (args.output / "summary.csv").open("w") as result:
        writer = csv.writer(result)
        writer.writerow(["fixture", "engine", "samples", "p50_us", "p95_us", "p99_us", "first_median_us", "setup_median_us", "max_error"])
        for (fixture, engine), rounds in measurements.items():
            warm = sorted(v for r in rounds for v in r["warm"])
            setup = [r["setup"] for r in rounds if r["setup"] is not None]
            writer.writerow([fixture, engine, len(warm), statistics.median(warm), warm[math.ceil(len(warm)*.95)-1],
                             warm[math.ceil(len(warm)*.99)-1], statistics.median(r["first"] for r in rounds),
                             statistics.median(setup) if setup else "", max(r["error"] for r in rounds)])


if __name__ == "__main__":
    main()
