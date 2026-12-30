#!/usr/bin/env python3
"""
End-to-end Transformer Encoder verification: PyTorch -> G0-IR (.json + .girw) -> Backends.

Usage from repo root:
    uv run --project plugins/pytorch python examples/pytorch_transformer/compare.py
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = HERE / "build"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from encoder_model import GRAPH_NAME, PAD_ID, SEQ, VOCAB, example_inputs, model  # noqa: E402
from plugins.pytorch.torch_to_g0_ir import export_model  # noqa: E402

JSON = HERE / f"{GRAPH_NAME}.g0-ir.json"
WEIGHTS = HERE / f"{GRAPH_NAME}.girw"


def step(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        sys.exit(f"{' '.join(map(str, command))} failed:\n{result.stderr}")
    return result


def test_inputs(count: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The export example plus random batches with random padding lengths."""
    generator = torch.Generator().manual_seed(1)
    batches = [example_inputs]
    batch = example_inputs[0].shape[0]
    for _ in range(count):
        ids = torch.randint(1, VOCAB, (batch, SEQ), generator=generator)
        lengths = torch.randint(1, SEQ + 1, (batch,), generator=generator)
        padding = torch.arange(SEQ)[None, :] >= lengths[:, None]
        ids[padding] = PAD_ID
        batches.append((ids, padding))
    return batches


def run_generated_module(source: Path, batches, iterations: int):
    """Runs the module `g0-ir pytorch` generated, single-threaded like the rest."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("generated", source)
    generated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generated)
    module = generated.Model().eval()
    torch.set_num_threads(1)
    outputs, times = [], []
    with torch.no_grad():
        for ids, padding in batches:
            outputs.append(module(ids, padding).flatten())
            if iterations:
                started = time.perf_counter()
                for _ in range(iterations):
                    module(ids, padding)
                times.append((time.perf_counter() - started) * 1e6 / iterations)
    return outputs, times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--skip-export", action="store_true",
                        help="reuse existing .g0-ir.json/.girw")
    parser.add_argument("--inputs", type=int, default=8,
                        help="number of additional random batches")
    parser.add_argument("--iterations", type=int, default=0,
                        help="iterations per input for optional timing (default: disabled)")
    parser.add_argument("--backend", choices=["rust", "nm_lib", "nm_lib_raw", "pytorch"],
                        default="rust",
                        help="target backend to compare against PyTorch")
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)

    if not args.skip_export:
        step("1. PyTorch -> G0-IR (plugins/pytorch)")
        ir = export_model(model, example_inputs, graph_name=GRAPH_NAME,
                          output_path=JSON, weights_path=WEIGHTS)
        operations = sorted({node["operation"] for node in ir["nodes"]})
        print(f"{JSON.name}: opset {ir['opset_version']}, {len(ir['nodes'])} nodes")
        print(f"{WEIGHTS.name}: {WEIGHTS.stat().st_size / 1024:.0f} KiB")
        print("Operations:", ", ".join(operations))

    step("2. g0-ir check")
    run(["cargo", "build", "--release", "--quiet", "--manifest-path", str(ROOT / "Cargo.toml")], cwd=ROOT)
    g0_ir = ROOT / "target" / "release" / "g0-ir"
    print(run([str(g0_ir), "check", str(JSON)]).stdout.strip())

    if args.backend == "rust":
        step("3. g0-ir rust --weights")
        source = BUILD / f"{GRAPH_NAME}.rs"
        source.write_text(run([str(g0_ir), "rust", str(JSON), "--weights", str(HERE)]).stdout)
        print(f"{source.relative_to(HERE)}: {source.stat().st_size / 1e6:.1f} MB")

        step("4. rustc -O")
        binary = BUILD / "harness"
        started = time.perf_counter()
        run(["rustc", "--edition=2021", "-O", "-C", "target-cpu=native",
             str(HERE / "harness.rs"), "-o", str(binary)], cwd=ROOT)
        if args.iterations:
            print(f"compiled in {time.perf_counter() - started:.1f} s -> {binary.relative_to(HERE)}")
        else:
            print(f"compiled -> {binary.relative_to(HERE)}")
        command = [str(binary), str(args.iterations)]
        label = "Rust"
    elif args.backend == "pytorch":
        step("3./4. g0-ir pytorch -> nn.Module")
        # g0-ir finds g0-ir-pytorch next to itself in target/release.
        run(["cargo", "build", "--release", "--quiet", "-p", "g0-ir-pytorch",
             "--manifest-path", str(ROOT / "Cargo.toml")], cwd=ROOT)
        source = BUILD / f"{GRAPH_NAME}_torch.py"
        source.write_text(run([str(g0_ir), "pytorch", str(JSON), "--weights", str(HERE)]).stdout)
        print(f"{source.relative_to(HERE)}: {source.stat().st_size / 1e3:.0f} KB")
        command = None
        label = "PyTorch from G0-IR"
    else:
        step("3./4. nm_lib via C-API (plugins/nm_lib --features ffi)")
        run(["cargo", "build", "--release", "--quiet", "--features", "ffi",
             "-p", "g0-ir-nm_lib", "--example", "nm_lib_harness",
             "--manifest-path", str(ROOT / "Cargo.toml")], cwd=ROOT)
        binary = ROOT / "target/release/examples/nm_lib_harness"
        command = [str(binary), str(JSON), str(args.iterations)]
        if args.backend == "nm_lib_raw":
            command.append("--raw")
            print("nm_lib imports raw G0-IR JSON")
        else:
            print("G0-IR prepares model directory (build/nm_lib_model)")
        label = "nm_lib"

    step("5. Compare with PyTorch")
    batches = test_inputs(args.inputs)
    stdin = "".join(
        " ".join(map(str, ids.flatten().tolist())) + "\n"
        + " ".join(str(int(p)) for p in padding.flatten().tolist()) + "\n"
        for ids, padding in batches
    )
    if command is None:
        rust_outputs, rust_times = run_generated_module(source, batches, args.iterations)
    else:
        ran = run(command, input=stdin)
        rust_outputs = [torch.tensor([float(v) for v in line.split()])
                        for line in ran.stdout.splitlines()]
        rust_times = [float(line) for line in ran.stderr.split()] if args.iterations else []

    torch.set_num_threads(1)
    worst_abs, worst_rel, agree, total = 0.0, 0.0, 0, 0
    torch_times = []
    with torch.no_grad():
        for (ids, padding), actual in zip(batches, rust_outputs):
            expected = model(ids, padding)
            actual = actual.view_as(expected)
            diff = (actual - expected).abs()
            worst_abs = max(worst_abs, diff.max().item())
            worst_rel = max(worst_rel, (diff / expected.abs().clamp_min(1e-3)).max().item())
            agree += (actual.argmax(-1) == expected.argmax(-1)).sum().item()
            total += expected.shape[0] * expected.shape[1]
            if args.iterations:
                started = time.perf_counter()
                for _ in range(args.iterations):
                    model(ids, padding)
                torch_times.append((time.perf_counter() - started) * 1e6 / args.iterations)

    print(f"Inputs:      {len(batches)} batches of {tuple(batches[0][0].shape)} tokens")
    print(f"Max abs err: {worst_abs:.2e}")
    print(f"Max rel err: {worst_rel:.2e}")
    print(f"Argmax match:{agree}/{total} tokens")
    if args.iterations:
        rust_us = sorted(rust_times)[len(rust_times) // 2]
        torch_us = sorted(torch_times)[len(torch_times) // 2]
        print(f"Median latency (1 thread): {label} {rust_us:.0f} µs, "
              f"PyTorch eager {torch_us:.0f} µs per call")

    if worst_abs > 1e-4 or agree != total:
        sys.exit(f"ERROR: {label} output diverges from PyTorch")
    print(f"\nOK: {label} matches PyTorch (atol 1e-4)")


if __name__ == "__main__":
    main()
