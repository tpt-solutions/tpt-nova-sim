#!/usr/bin/env python3
"""Regenerate the ONNX test fixture used by tpt-nova-sim-agents (feature `onnx`).

Two models are written:

* linear_policy.onnx: action = obs @ W + b with W = -I and b = 0, so it steers an observation
  back to zero.
* mlp_policy.onnx: a two-layer network, Gemm -> Relu -> Gemm(transB=1) -> Tanh, with fixed
  weights, plus mlp_policy.json holding a reference input and the NumPy output.

Requires `pip install onnx numpy`.
"""

import json
import pathlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

DATA = pathlib.Path(__file__).resolve().parent.parent / "crates/tpt-nova-sim-agents/tests/data"
OUT = DATA / "linear_policy.onnx"


def make_mlp() -> None:
    rng = np.random.default_rng(7)
    w1 = rng.normal(size=(3, 8)).astype(np.float32)
    b1 = rng.normal(size=8).astype(np.float32)
    w2_t = rng.normal(size=(2, 8)).astype(np.float32)  # stored transposed; Gemm uses transB=1
    b2 = rng.normal(size=2).astype(np.float32)
    x = np.array([[0.5, -1.0, 2.0]], dtype=np.float32)
    h = np.maximum(x @ w1 + b1, 0.0)
    y = np.tanh(h @ w2_t.T + b2)

    inits = [
        numpy_helper.from_array(w1, name="W1"),
        numpy_helper.from_array(b1, name="b1"),
        numpy_helper.from_array(w2_t, name="W2"),
        numpy_helper.from_array(b2, name="b2"),
    ]
    nodes = [
        helper.make_node("Gemm", ["obs", "W1", "b1"], ["h0"]),
        helper.make_node("Relu", ["h0"], ["h1"]),
        helper.make_node("Gemm", ["h1", "W2", "b2"], ["h2"], transB=1),
        helper.make_node("Tanh", ["h2"], ["action"]),
    ]
    graph = helper.make_graph(
        nodes,
        "mlp_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 2])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, DATA / "mlp_policy.onnx")
    reference = {"input": x[0].tolist(), "output": y[0].tolist()}
    (DATA / "mlp_policy.json").write_text(json.dumps(reference, indent=2) + "\n")
    print(f"wrote {DATA / 'mlp_policy.onnx'} and mlp_policy.json")


def main() -> None:
    make_mlp()
    w = numpy_helper.from_array(-np.eye(2, dtype=np.float32), name="W")
    b = numpy_helper.from_array(np.zeros(2, dtype=np.float32), name="b")
    node = helper.make_node("Gemm", ["obs", "W", "b"], ["action"])
    graph = helper.make_graph(
        [node],
        "linear_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 2])],
        initializer=[w, b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
