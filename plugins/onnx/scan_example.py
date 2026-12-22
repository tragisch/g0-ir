"""Generate the project-authored Custom-RNN target for ONNX-P3 (MIT)."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh

W = np.array([[0.5, -0.2], [0.1, 0.3]], np.float32)
R = np.array([[0.7, 0.1], [-0.4, 0.2]], np.float32)
BIAS = np.array([0.1, -0.1], np.float32)


def info(name, shape):
    return h.make_tensor_value_info(name, T.FLOAT, shape)


def make_model():
    body = h.make_graph([
        h.make_node("MatMul", ["x", "W"], ["xw"]),
        h.make_node("MatMul", ["h", "R"], ["hr"]),
        h.make_node("Add", ["xw", "hr"], ["sum"]),
        h.make_node("Add", ["sum", "b"], ["z"]),
        h.make_node("Tanh", ["z"], ["next"]),
        h.make_node("Identity", ["next"], ["sample"]),
    ], "rnn_cell", [info("h", [1, 2]), info("x", [1, 2])],
        [info("next", [1, 2]), info("sample", [1, 2])],
        [nh.from_array(W, "W"), nh.from_array(R, "R"), nh.from_array(BIAS, "b")])
    graph = h.make_graph([h.make_node("Scan", ["H0", "X"], ["HN", "Y"], body=body, num_scan_inputs=1)],
                         "custom_rnn", [info("H0", [1, 2]), info("X", ["steps", 1, 2])],
                         [info("HN", [1, 2]), info("Y", ["steps", 1, 2])])
    return h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 18)])


def reference(initial, sequence):
    carry = initial.copy()
    results = []
    for element in sequence:
        carry = np.tanh(element @ W + carry @ R + BIAS)
        results.append(carry)
    return [carry, np.asarray(results, np.float32).reshape(sequence.shape[0], 1, 2)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = make_model()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, args.output)
