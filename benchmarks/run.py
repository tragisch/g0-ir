"""Run from the G0-IR root using the PyTorch plugin environment (stdlib for --smoke)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import runpy
import struct
import subprocess as sp
import sys
import tempfile
from time import perf_counter_ns as now

ROOT = Path(os.environ.get("BUILD_WORKSPACE_DIRECTORY", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from benchmarks.direct import build_source
CORPUS = Path("crates/g0-ir/tests/fixtures/conformance")
FLAGS = ["--edition=2021", "-O", "-C", "target-cpu=native", "-Awarnings"]


def fixtures():
    cnn = "conv_relu_pool_dense"
    data = (CORPUS / f"{cnn}.input.f32").read_bytes()
    expected = struct.unpack("<6f", (CORPUS / f"{cnn}.expected.f32").read_bytes())
    yield cnn, [[v[0] for v in struct.iter_unpack("<f", data)]], expected, None

    delay = "delay_three"
    template = (CORPUS / f"{delay}.g0-ir.json").read_text()
    for width in (2, 1, 16, 256, 4096):
        name = delay if width == 2 else f"{delay}_{width}"
        graph = json.loads(template)
        graph["name"] = name
        for value in graph["values"]:
            value["tensor"]["shape"] = [width if value["id"] < 3 else 2 * width]
        inputs = [float(i % 2 == 0) for i in range(width)]
        expected = [bool(x) for x in inputs] * 2
        yield name, [inputs], expected, None, graph


def torch_models():
    global torch
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    torch.set_num_threads(1)
    for path in ("examples/pytorch_tinymodel/tiny_model.py",
                 "benchmarks/pytorch_deepmodel/deep_model.py",
                 "examples/pytorch_transformer/encoder_model.py"):
        module = runpy.run_path(path)
        yield module["GRAPH_NAME"], module["example_inputs"], module["model"]
    for k, n in [(63, 17), (512, 1024), (1024, 1024), (1024, 512)]:
        torch.manual_seed(42)
        model = torch.nn.Linear(k, n, bias=False).eval()
        yield f"mv_{k}_{n}", (torch.randn(1, k),), model


def record(first, times, error, batch, **extra):
    ordered = sorted(times)
    return dict(first_ns=first, max_abs=error, samples_ns=times, batch_size=batch, **extra,
                **{f"p{p}_ns": ordered[math.ceil(p * len(times) / 100) - 1] / batch
                   for p in (50, 90, 95, 99)})


def validate(result, expected):
    if len(result) != len(expected) or not all(
            math.isclose(x, y, abs_tol=1e-4, rel_tol=1e-5) for x, y in zip(result, expected)):
        raise ValueError(f"output mismatch: {result[:5]} vs {expected[:5]}")
    return max(abs(x - y) for x, y in zip(result, expected))


def rust_run(cmd, expected, batch, phases=None):
    with sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, text=True) as proc:
        try:
            if phases is not None:
                values = json.loads(proc.stdout.readline())
                phase_names = ("parse", "validate", "resolve", "optimize", "emit", "prepare")
                if len(values) != 6:
                    raise ValueError("benchmark executable must support the current measurement protocol")
                phases.update(zip(phase_names[:len(values)], values, strict=True))
            outputs = json.loads(proc.stdout.readline())
            if len(outputs) != 4:
                raise ValueError("benchmark executable must emit four correctness probes")
            error = validate(outputs[0], expected)
            proc.stdin.write("go\n")
            proc.stdin.flush()
            first, allocs, size = map(int, proc.stdout.readline().split())
            times = json.loads(proc.stdout.readline())
            if proc.wait() or len(times) != count:
                raise RuntimeError(cmd)
            return record(first, times, error, batch, allocations=allocs, allocated_bytes=size), outputs
        finally:
            if proc.poll() is None:
                proc.kill()


def build_case(d, name, inputs, expected, eager, fixture_graph=None):
    recurrent = name.startswith("delay_three")
    batch = 64 if recurrent else {"mv_63_17": 64, "conv_relu_pool_dense": 16, "tinymodel": 16}.get(name, 1)
    path = d / "model.json"
    phases = {}
    if eager:
        from plugins.pytorch.torch_to_g0_ir import export_model
        start = now()
        export_model(eager, inputs, graph_name=name, output_path=path, weights_path=d/"model.girw")
        phases["export"] = now() - start
    elif fixture_graph is not None:
        path.write_text(json.dumps(fixture_graph, separators=(",", ":")))
    else:
        path.write_bytes((CORPUS / f"{name}.g0-ir.json").read_bytes())
    literals = []
    for i, x in enumerate(inputs):
        values = x.flatten().tolist() if eager else x
        (d / f"{i}.bin").write_bytes(x.numpy().tobytes() if eager else struct.pack(f"<{len(x)}f", *x))
        literals.append(f"black_box(&{json.dumps(values)})")
    args = ",".join(literals)
    call = (f"step_{name}(&mut state,{args})" if recurrent
            else f"run_{name}({args})")
    init = "let mut state=Default::default();" if recurrent else ""
    reference = [benchmark, d, str(warm), str(count), str(batch)]
    source = d / "model.rs"

    def compile_model(binary):
        size = source.stat().st_size
        with source.open("a") as out:
            out.write((ROOT / "benchmarks/src/measure.rs").read_text())
            out.write(f"\nfn main(){{{init}measure(||{call},{warm},{count},{batch});}}")
        start = now()
        sp.run([rustc, *FLAGS, source, "-o", binary], check=True)
        return size, now() - start

    binaries = {"rust": d / "standalone"}
    if baseline:
        previous = [baseline[1], *reference[1:]]
        rust_run(previous, expected, batch, {})
        binaries["previous_rust"] = d / "previous"
        compile_model(binaries["previous_rust"])
        (d / "optimized.json").unlink(missing_ok=True)
        (d / "order.json").unlink(missing_ok=True)
    rust_run(reference, expected, batch, phases)
    binary = binaries["rust"]
    size, phases["compile"] = compile_model(binary)
    started = now()
    direct_source = build_source(d)
    phases["direct_emit"] = now() - started
    direct_binary = d / "direct"
    started = now()
    sp.run([rustc, *FLAGS, *direct_link_flags, "--cfg", "g0_ir_direct",
            ROOT / "benchmarks/src/benchmark.rs", "-o", direct_binary], check=True,
           env={**os.environ, "G0_IR_DIRECT_SOURCE": str(direct_source)})
    phases["direct_compile"] = now() - started
    shared_reference = [direct_binary, *reference[1:]]
    binaries["direct"] = [*shared_reference, "direct"]
    results = []
    for i in range(repeats):
        run = {}
        results.append(run)
        engines = {"reference": shared_reference}
        if baseline:
            engines["previous_reference"] = previous
        engines.update(binaries)
        outputs = {}
        for label in list(engines)[::(-1 if i % 2 else 1)]:
            cmd = engines[label]
            run[label], outputs[label] = rust_run(
                [cmd] if isinstance(cmd, Path) else cmd, expected, batch,
                None if isinstance(cmd, Path) else {})
        if outputs["direct"] != outputs["reference"]:
            raise ValueError(f"{name}: static reference and executor probes differ")
        for label, probes in outputs.items():
            run[label]["probe_max_abs"] = max(
                validate(probe, expected_probe)
                for probe, expected_probe in zip(probes, outputs["reference"], strict=True))
        if eager:
            start = now()
            actual = eager(*inputs)
            first = now() - start
            error = validate(actual.flatten().tolist(), expected)
            for _ in range(warm):
                eager(*inputs)
            times = []
            for _ in range(count):
                start = now()
                for _ in range(batch):
                    eager(*inputs)
                times.append(now() - start)
            results[i]["pytorch"] = record(first, times, error, batch)
    for run in results:
        direct = run["direct"]
        for engine, measurements in run.items():
            if engine != "direct":
                measurements["relative_to_direct"] = {
                    f"p{p}": measurements[f"p{p}_ns"] / direct[f"p{p}_ns"]
                    for p in (50, 95)
                }
    ratios = [r["reference"]["relative_to_direct"]["p50"] for r in results]
    overhead = [r["reference"]["p50_ns"] - r["direct"]["p50_ns"] for r in results]
    print(name, "p50 ratios", [round(r, 3) for r in ratios],
          "overhead %", [round((r - 1) * 100, 1) for r in ratios],
          "overhead ns", [round(ns, 1) for ns in overhead], flush=True)
    return dict(phases_ns=phases, source_bytes=size, binary_bytes=binary.stat().st_size,
                model_bytes=sum(f.stat().st_size for f in [path, *d.glob("*.girw")]),
                runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--case", action="append", help="Run only the named workload (repeatable)")
    parser.add_argument("--output", type=Path, default=Path("target/benchmarks.json"))
    parser.add_argument("--baseline", nargs=2, metavar=("REVISION", "EXECUTABLE"))
    args = parser.parse_args()
    baseline = args.baseline
    repeats, warm, count = (1, 2, 5) if args.smoke else (5, 50, 500)
    compiler = "@rules_rust//rust/toolchain:current_rustc_files"
    bazel_flags = ["-c", "opt", "--@rules_rust//rust/settings:extra_rustc_flag=-Ctarget-cpu=native",
                   "--@rules_rust//rust/settings:extra_rustc_flag=--cfg=g0_ir_benchmark"]
    sp.run(["bazel", "build", *bazel_flags, "//:benchmark", compiler], check=True)

    def built_file(label):
        path = sp.check_output(["bazel", "cquery", *bazel_flags, "--output=files", label],
                               text=True).strip()
        return (ROOT / path).resolve(strict=True)

    benchmark = built_file("//:benchmark")
    rustc = built_file(compiler)
    core = built_file("//crates/g0-ir:g0_ir_lib")
    vex = built_file("@vex_format//:vex_format")
    direct_link_flags = ["--extern", f"g0_ir={core}", "-L", f"dependency={core.parent}",
                         "-L", f"dependency={vex.parent}"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = {}
    report = dict(revision=sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  hardware=platform.platform(), cpu=platform.processor(), flags=FLAGS, bazel_flags=bazel_flags,
                  direct_sha256=hashlib.sha256((ROOT / "benchmarks/direct.py").read_bytes()).hexdigest(),
                  matmul_sha256=hashlib.sha256((ROOT / "crates/g0-ir/src/kernels/matmul.rs").read_bytes()).hexdigest(),
                  measure_sha256=hashlib.sha256((ROOT / "benchmarks/src/measure.rs").read_bytes()).hexdigest(),
                  compiler=sp.check_output([rustc, "-vV"], text=True).strip(),
                  repeats=repeats, warmup=warm, samples=count, cases=cases)
    if baseline:
        report["baseline_revision"] = baseline[0]
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                report["cpu"] = line.split(":", 1)[1].strip()
                break
    if sys.platform == "darwin":
        cpu = sp.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if cpu.returncode == 0:
            report["cpu"] = cpu.stdout.strip()
    for fixture in fixtures():
        if args.case and fixture[0] not in args.case:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            cases[fixture[0]] = build_case(Path(tmp), *fixture)
    if not args.smoke:
        for name, inputs, model in torch_models():
            if args.case and name not in args.case:
                continue
            with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
                expected = model(*inputs).flatten().tolist()
                cases[name] = build_case(Path(tmp), name, inputs, expected, model)
        report.update(torch=torch.__version__, seeds={"text_encoder": 0, "linear": 42, "tinymodel": 42, "deep_mlp": 42})
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n")
