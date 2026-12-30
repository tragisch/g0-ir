"""Exercise the installed native runner and Swift session against G0-IR fixtures."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


REJECTED = {
    "dense_relu_softmax_bf16", "dense_tanh_linear_f16", "delay_one", "delay_three",
    "packed_int8", "interval_attention", "bounded_trig_extrema", "gather_embedding",
    "ids_padding_embedding", "unsupported_int64_add", "unsupported_float64",
}
FILE_DTYPES = {"f32": "<f4", "f64": "<f8", "i64": "<i8", "bool": "?"}


def command(args, *, check=True, **kwargs):
    result = subprocess.run([str(a) for a in args], capture_output=True, text=True, **kwargs)
    if check and result.returncode:
        raise RuntimeError(f"{args}: {result.stderr}")
    return result


def load_values(path):
    return np.fromfile(path, dtype=FILE_DTYPES[path.suffix[1:]])


def tensor(graph, value_id, data):
    value = graph["values"][value_id]
    return {"dtype": value["tensor"]["dtype"], "shape": value["tensor"]["shape"], "data": data.tolist()}


def author(cli, env, graph_path, model, *, optimize=True, weights=None):
    args = [cli, "coreai", graph_path]
    if not optimize:
        args += ["--no-optimize"]
    if weights is not None:
        args += ["--weights", weights]
    script = model.with_suffix(".py")
    script.write_text(command(args, env=env).stdout)
    command([sys.executable, "-B", script, model])


def run_model(runner, model, graph, request, folder, policy="auto"):
    input_path = folder / "inputs.json"
    input_path.write_text(json.dumps(request))
    return json.loads(command([runner, model, graph["name"], input_path, "--compute", policy]).stdout)


def compare(actual, descriptor, expected, tolerance):
    assert actual["dtype"] == descriptor["dtype"], (actual, descriptor)
    assert actual["shape"] == descriptor["shape"], (actual, descriptor)
    assert len(actual["data"]) == expected.size
    got = np.asarray(actual["data"])
    if descriptor["dtype"] in {"int32", "int64", "bool"}:
        np.testing.assert_array_equal(got, expected)
    else:
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=tolerance)


def verify_corpus(args, env, folder):
    corpus = args.root / "crates/g0-ir/tests/fixtures/conformance"
    manifest = json.loads((corpus / "manifest.json").read_text())
    accepted = set()
    rejected = set()
    for case in manifest["cases"]:
        name = case["name"]
        path = corpus / case["graph"]
        graph = json.loads(path.read_text())
        model = folder / f"{name}.aimodel"
        emitted = command([args.cli, "coreai", path], env=env, check=False)
        if name in REJECTED:
            assert emitted.returncode, name
            rejected.add(name)
            continue
        assert emitted.returncode == 0, (name, emitted.stderr)
        script = model.with_suffix(".py")
        script.write_text(emitted.stdout)
        command([sys.executable, "-B", script, model])
        request = {}
        for index, value_id in enumerate(graph["inputs"]):
            name_in_graph = graph["values"][value_id]["name"]
            filename = case["inputs"][index]["file"] if "inputs" in case else case["input"]
            request[name_in_graph] = tensor(graph, value_id, load_values(corpus / filename))
        actual = run_model(args.runner, model, graph, request, folder)
        descriptor = graph["values"][graph["outputs"][0]]["tensor"]
        filename = case["outputs"][0] if "outputs" in case else case["expected"]
        compare(actual, descriptor, load_values(corpus / filename), case.get("tolerance", manifest["tolerance"]))
        accepted.add(name)
        print(f"corpus {name}: passed", flush=True)
    assert rejected == REJECTED
    assert len(accepted) == 29, accepted
    print(f"native corpus: {len(accepted)} accepted, {len(rejected)} rejected", flush=True)


def verify_session(args, env, folder):
    path = args.root / "crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json"
    graph = json.loads(path.read_text())
    model = folder / "execution_mlp.aimodel"
    request = {"input": {"shape": [1, 2], "data": [1.0, 2.0]}}
    expected = np.asarray([0.8859476, 0.1140524])
    descriptor = graph["values"][graph["outputs"][0]]["tensor"]
    native_policies = json.loads(command([args.runner, "--available-compute"]).stdout)
    assert "auto" in native_policies and "cpu" in native_policies
    for optimize in (True, False):
        target = model if optimize else folder / "unoptimized.aimodel"
        author(args.cli, env, path, target, optimize=optimize)
        for policy in native_policies:
            compare(run_model(args.runner, target, graph, request, folder, policy), descriptor, expected, 1e-5)
            description = json.loads(command([args.runner, target, graph["name"], "--describe", "--compute", policy]).stdout)
            assert description["policy"] == policy and description["available"] == native_policies
            assert description["mayFallBack"] == (policy in ("gpu", "ane"))
            assert description["inputPorts"] == [{"name": "input", "shape": [1, 2], "dtype": "float32"}]
            assert description["outputPort"]["dtype"] == "float32"
    print(command([args.session_test, model]).stdout, end="", flush=True)
    stdin = "\n".join([json.dumps(request), "{invalid", json.dumps({"input": {"shape": [2, 1], "data": [1, 2]}}), json.dumps(request)]) + "\n"
    responses = [json.loads(line) for line in command([args.runner, model, graph["name"], "--stdin", "--compute", "cpu"], input=stdin).stdout.splitlines()]
    assert len(responses) == 4
    compare(responses[0]["output"], descriptor, expected, 1e-5)
    assert "error" in responses[1] and "error" in responses[2]
    compare(responses[3]["output"], descriptor, expected, 1e-5)
    for invalid in ([args.runner, folder / "missing.aimodel", graph["name"], "--stdin"],
                    [args.runner, model, "not_a_function", "--stdin"],
                    [args.runner, model, graph["name"], "--stdin", "--compute", "unknown"]):
        result = command(invalid, input="", check=False)
        assert result.returncode and not result.stdout and result.stderr, result
    print("runner framing, retry, specialization and errors: passed", flush=True)


def verify_types(args, env, folder):
    # Explicit logical types and a noncontiguous transpose from an authored model.
    for dtype, data, expected in (
        ("float16", [0.125, -2.0, 3.5, 0.25, 4.0, -0.5], [0.125, 0.25, 0.0, 4.0, 3.5, 0.0]),
        ("bfloat16", [0.125, -2.0, 3.5, 0.25, 4.0, -0.5], [0.125, 0.25, 0.0, 4.0, 3.5, 0.0]),
    ):
        path = folder / f"{dtype}.json"
        graph = {
            "format_version": 4, "opset_version": 2, "name": dtype, "metadata": {},
            "inputs": [0], "outputs": [2],
            "values": [{"id": i, "name": name, "producer": i, "tensor": {"dtype": dtype, "shape": shape, "layout": None, "quantization": None, "name": name}, "data": None}
                       for i, name, shape in ((0, "x", [2, 3]), (1, "r", [2, 3]), (2, "y", [3, 2]))],
            "nodes": [{"id": i, "name": name, "operation": op, "inputs": inputs, "outputs": [i], "attributes": attributes, "metadata": {}}
                      for i, name, op, inputs, attributes in ((0, "x", "Input", [], {}), (1, "r", "ReLU", [0], {}), (2, "y", "Transpose", [1], {"perm": [1, 0]}))],
        }
        path.write_text(json.dumps(graph))
        model = folder / f"{dtype}.aimodel"
        author(args.cli, env, path, model)
        actual = run_model(args.runner, model, graph, {"x": {"shape": [2, 3], "dtype": dtype, "data": data}}, folder)
        compare(actual, graph["values"][2]["tensor"], np.asarray(expected), 1e-5)
        print(f"native {dtype} transpose: passed", flush=True)

    # The profile admits int32 Gather selectors, while the otherwise similar
    # int64 corpus case remains rejected. Keep integer input values exact.
    corpus = args.root / "crates/g0-ir/tests/fixtures/conformance"
    graph = json.loads((corpus / "gather_embedding.g0-ir.json").read_text())
    graph["values"][0]["tensor"]["dtype"] = "int32"
    path = folder / "gather_int32.json"
    path.write_text(json.dumps(graph))
    model = folder / "gather_int32.aimodel"
    author(args.cli, env, path, model)
    ids = load_values(corpus / "gather_embedding.ids.i64")
    actual = run_model(args.runner, model, graph, {"ids": tensor(graph, 0, ids)}, folder)
    compare(actual, graph["values"][graph["outputs"][0]]["tensor"], load_values(corpus / "gather_embedding.expected.f32"), 1e-4)
    print("native int32 Gather: passed", flush=True)


def verify_weights(args, env, folder):
    fixtures = args.root / "crates/g0-ir/tests/fixtures"
    graph = json.loads((fixtures / "spec/valid/external_weights.g0-ir.json").read_text())
    for value, shape in zip(graph["values"], ([1, 8], [8, 3], [1, 3])):
        value["tensor"]["shape"] = shape
    graph["values"][1]["data"].update(package="weights_v2.girw", offset=192, byte_length=96, element_count=24)
    weights = folder / "weights"
    weights.mkdir()
    package = weights / "weights_v2.girw"
    package.write_bytes((fixtures / "weights_v2.girw").read_bytes())
    matrix = np.frombuffer(package.read_bytes()[192:288], dtype="<f4")
    x = np.arange(8, dtype=np.float32) / 8
    request = {"input": tensor(graph, 0, x)}
    expected = x @ matrix.reshape(8, 3)
    path = folder / "external.json"
    path.write_text(json.dumps(graph))
    model = folder / "external.aimodel"
    author(args.cli, env, path, model, weights=weights)
    compare(run_model(args.runner, model, graph, request, folder, "cpu"), graph["values"][2]["tensor"], expected, 1e-4)
    assert command([args.cli, "coreai", path], env=env, check=False).returncode
    damaged = bytearray(package.read_bytes())
    damaged[192] ^= 0x80
    package.write_bytes(damaged)
    assert command([args.cli, "coreai", path, "--weights", weights], env=env, check=False).returncode
    graph["values"][1]["data"] = {"kind": "inline", "storage_dtype": "float32", "values": matrix.tolist()}
    path = folder / "inline.json"
    path.write_text(json.dumps(graph))
    model = folder / "inline.aimodel"
    author(args.cli, env, path, model)
    compare(run_model(args.runner, model, graph, request, folder, "cpu"), graph["values"][2]["tensor"], expected, 1e-4)
    print("native inline/external FP32, missing and corrupt packages: passed", flush=True)


def verify_attention(args, env, folder):
    fixture = args.root / "crates/g0-ir/tests/fixtures/runtime-attention.json"
    references = (fixture.parent / "runtime-attention-ort.txt").read_text().splitlines()
    for index, (batch, sequence) in enumerate(((1, 3), (4, 7), (2, 1), (1, 3))):
        shape = f"{batch},{sequence},4"
        concrete = folder / f"attention-{index}.json"
        concrete.write_text(command([args.cli, "json", fixture, "--shape", f"X={shape}", "--shape", f"V={shape}"], env=env).stdout)
        graph = json.loads(concrete.read_text())
        model = concrete.with_suffix(".aimodel")
        author(args.cli, env, concrete, model)
        values = np.arange(batch * sequence * 4, dtype=np.float32) / np.float32(10) - np.float32(1)
        request = {graph["values"][i]["name"]: tensor(graph, i, values) for i in graph["inputs"]}
        expected = np.asarray(references[index].split(), dtype=np.float32)
        for policy in ("auto", "cpu"):
            actual = run_model(args.runner, model, graph, request, folder, policy)
            compare(actual, graph["values"][graph["outputs"][0]]["tensor"], expected, 1e-5)
    print("native concrete ONNX attention: A/B/C/A passed", flush=True)


BINDINGS = ((1, 3), (4, 7), (2, 1), (1, 3))


def reference(cli, env, graph_path, name, shape, values):
    """Output of the reference executor for one binding of a runtime graph."""
    out = command([cli, "run", graph_path, "--shape", f"{name}={','.join(map(str, shape))}",
                   "--input", f"{name}={','.join(repr(float(v)) for v in values)}"], env=env).stdout
    return np.asarray(out[out.index("): [") + 4:out.rindex("]")].split(","), dtype=np.float64)


def verify_dynamic(args, env, folder):
    """Runtime graphs keep dynamic dimensions; one runner process and session
    runs every binding, rejects invalid requests and recovers from a Core AI
    runtime failure."""
    fixtures = args.root / "plugins/coreai/tests/fixtures"
    for source in ("onnx", "torch-onnx"):
        graph_path = fixtures / f"dynamic-transformer-{source}.json"
        envelope = json.loads(graph_path.read_text())
        graph = envelope["graph"]
        model = folder / f"dynamic-{source}.aimodel"
        author(args.cli, env, graph_path, model)
        script = model.with_suffix(".py").read_text()
        assert "TensorSpec([-1, -1, 8]" in script and script.count("coreai.reshape(") == script.count("coreai.concat("), script
        requests, expected = [], []
        for batch, sequence in BINDINGS:
            shape = [batch, sequence, 8]
            values = np.sin(np.arange(batch * sequence * 8) * 0.37).astype(np.float32) * np.float32(0.9)
            requests.append({"x": {"dtype": "float32", "shape": shape, "data": values.tolist()}})
            expected.append(reference(args.cli, env, graph_path, "x", shape, values))
        bad_rank = {"x": {"dtype": "float32", "shape": [3, 8], "data": [0.0] * 24}}
        bad_extent = {"x": {"dtype": "float32", "shape": [1, 3, 4], "data": [0.0] * 12}}
        lines = [requests[0], bad_rank, requests[1], bad_extent, requests[2], requests[3]]
        refused = command([args.runner, model, graph["name"], "--describe", "--compute", "cpu",
                           "--signature", graph_path], check=False)
        assert refused.returncode and "cpu policy is unsupported for models with dynamic dimensions" in refused.stderr, refused
        unsigned = command([args.runner, model, graph["name"], "--describe"], check=False)
        assert unsigned.returncode and "needs its runtime graph signature" in unsigned.stderr, unsigned
        for policy in ("auto", "gpu"):
            served = command([args.runner, model, graph["name"], "--stdin", "--compute", policy,
                              "--signature", graph_path],
                             input="".join(json.dumps(line) + "\n" for line in lines)).stdout.splitlines()
            responses = [json.loads(line) for line in served]
            assert len(responses) == len(lines), served
            assert responses[1]["error"] and "expected float32 [-1, -1, 8]" in responses[1]["error"], responses[1]
            assert responses[3]["error"] and "expected float32 [-1, -1, 8]" in responses[3]["error"], responses[3]
            outputs = [responses[i]["output"] for i in (0, 2, 4, 5)]
            for (batch, sequence), output, want in zip(BINDINGS, outputs, expected):
                assert output["shape"] == [batch, sequence, 8], output["shape"]
                got = np.asarray(output["data"], dtype=np.float64)
                assert np.all(np.abs(got - want) <= 1e-5 + 1e-5 * np.abs(want)), (source, batch, sequence)
            assert outputs[3]["data"] == outputs[0]["data"], "repeated binding differs"
        if source == "onnx":
            print(command([args.session_test, model, graph_path]).stdout, end="", flush=True)
        print(f"native dynamic {source} transformer: A/B/C/A in one session passed", flush=True)
    # Inputs that disagree on a runtime dimension are rejected by the runtime
    # graph signature before any write; Core AI itself would accept some such
    # bindings and abort the process on others. A runtime failure inside Core
    # AI (missing port) keeps the session usable, see verify_session.
    attention = args.root / "crates/g0-ir/tests/fixtures/runtime-attention.json"
    model = folder / "dynamic-attention.aimodel"
    author(args.cli, env, attention, model)
    references = (attention.parent / "runtime-attention-ort.txt").read_text().splitlines()
    values = (np.arange(12, dtype=np.float32) / np.float32(10) - np.float32(1)).tolist()
    good = {name: {"dtype": "float32", "shape": [1, 3, 4], "data": values} for name in ("X", "V")}
    mismatched = {"X": good["X"], "V": {"dtype": "float32", "shape": [1, 2, 4], "data": values[:8]}}
    served = command([args.runner, model, "main_graph", "--stdin", "--compute", "auto", "--signature", attention],
                     input="".join(json.dumps(line) + "\n" for line in (good, mismatched, good))).stdout.splitlines()
    first, failed, retried = (json.loads(line) for line in served)
    assert "conflicts with" in failed["error"] and not failed.get("output"), failed
    expected = np.asarray(references[0].split(), dtype=np.float64)
    for response in (first, retried):
        got = np.asarray(response["output"]["data"], dtype=np.float64)
        assert np.all(np.abs(got - expected) <= 1e-5 + 1e-5 * np.abs(expected))
    assert first["output"] == retried["output"]
    print("native dynamic attention: conflicting binding rejected, same session retried", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--emitter", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--session-test", type=Path, required=True)
    args = parser.parse_args()
    env = dict(os.environ, PATH=str(args.emitter.resolve().parent) + os.pathsep + os.environ.get("PATH", ""))
    with tempfile.TemporaryDirectory(prefix="g0-coreai-native-") as temporary:
        folder = Path(temporary)
        verify_session(args, env, folder)
        verify_corpus(args, env, folder)
        verify_types(args, env, folder)
        verify_weights(args, env, folder)
        verify_attention(args, env, folder)
        verify_dynamic(args, env, folder)


if __name__ == "__main__":
    main()
