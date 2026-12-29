#!/usr/bin/env python3
"""Offline ONNX -> ZML1 converter + numerical parity verifier.

Requires `onnx`, `numpy`, and `onnxruntime` ONLY at offline conversion time.
Runtime evaluation via `zml1.py` uses 100% stock Python 3.12+ stdlib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import time
from typing import Any

from zml1 import ZmlModel


def convert_onnx_to_zml(
    onnx_path: pathlib.Path,
    out_path: pathlib.Path,
    *,
    verify_samples: int = 40,
    seed: int = 20261207,
) -> dict[str, Any]:
    import numpy as np
    import onnx
    from onnx import numpy_helper
    import onnxruntime as ort

    model = onnx.load(str(onnx_path))
    in_info = model.graph.input[0]
    in_name = in_info.name
    in_dim = int(in_info.type.tensor_type.shape.dim[-1].dim_value)
    out_names = [o.name for o in model.graph.output]

    tensors_meta = []
    tensors_blob = bytearray()
    seen_tensors: set[str] = set()

    def _add_tensor(name: str, arr: np.ndarray) -> None:
        if name in seen_tensors:
            return
        seen_tensors.add(name)
        if np.issubdtype(arr.dtype, np.integer):
            c = np.ascontiguousarray(arr, dtype="<i8")
            dtype = "i64"
        else:
            c = np.ascontiguousarray(arr, dtype="<f4")
            dtype = "f32"
        tensors_meta.append(
            {"name": name, "shape": [int(d) for d in c.shape], "count": int(c.size), "dtype": dtype}
        )
        tensors_blob.extend(c.tobytes())

    for init in model.graph.initializer:
        _add_tensor(init.name, numpy_helper.to_array(init))

    nodes_meta = []
    for n in model.graph.node:
        attrs: dict[str, Any] = {}
        for a in n.attribute:
            if a.name == "value" and n.op_type == "Constant":
                _add_tensor(n.output[0], numpy_helper.to_array(a.t))
            elif a.type == onnx.AttributeProto.FLOAT:
                attrs[a.name] = float(a.f)
            elif a.type == onnx.AttributeProto.INT:
                attrs[a.name] = int(a.i)
            elif a.type == onnx.AttributeProto.INTS:
                attrs[a.name] = [int(v) for v in a.ints]
        if n.op_type != "Constant":
            nodes_meta.append(
                {"op": n.op_type, "inputs": list(n.input), "outputs": list(n.output), "attrs": attrs}
            )

    meta = {
        "source_onnx": onnx_path.name,
        "source_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "input_name": in_name,
        "input_dim": in_dim,
        "output_names": out_names,
        "tensors": tensors_meta,
        "nodes": nodes_meta,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    out_path.write_bytes(
        struct.pack("<4sII", b"ZML1", 1, len(meta_bytes)) + meta_bytes + bytes(tensors_blob)
    )

    zml = ZmlModel(out_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    max_diff = 0.0
    mismatches = 0
    zml_ms: list[float] = []
    ort_ms: list[float] = []
    for _ in range(verify_samples):
        x = rng.normal(0.0, 0.5, size=(1, in_dim)).astype(np.float32)
        t0 = time.perf_counter()
        ort_outs = sess.run(out_names, {in_name: x})
        ort_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        zml_outs = zml.run(x[0].tolist())
        zml_ms.append((time.perf_counter() - t1) * 1000.0)
        for name, o_arr in zip(out_names, ort_outs):
            o_flat = o_arr.reshape(-1)
            z_flat = np.array(zml_outs[name], dtype=np.float32).reshape(-1)
            diff = float(np.max(np.abs(o_flat - z_flat)))
            if diff > max_diff:
                max_diff = diff
            if o_flat.size > 1 and int(np.argmax(o_flat)) != int(np.argmax(z_flat)):
                mismatches += 1
    zml_ms.sort()
    ort_ms.sort()
    assert mismatches == 0 and max_diff < 1e-4, f"Parity failed: diff={max_diff}, mis={mismatches}"
    return {
        "model": onnx_path.name,
        "zml_kb": round(out_path.stat().st_size / 1024.0, 1),
        "zml_sha256": zml.sha256[:16],
        "samples": verify_samples,
        "max_abs_diff": round(max_diff, 7),
        "argmax_mismatches": mismatches,
        "zml_p50_ms": round(zml_ms[len(zml_ms) // 2], 4),
        "zml_p95_ms": round(zml_ms[int(0.95 * (len(zml_ms) - 1))], 4),
        "ort_p50_ms": round(ort_ms[len(ort_ms) // 2], 4),
        "ort_p95_ms": round(ort_ms[int(0.95 * (len(ort_ms) - 1))], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert an ONNX MLP/DAG model to ZML1 format.")
    parser.add_argument("onnx_path", type=pathlib.Path, help="Input .onnx file")
    parser.add_argument("out_path", type=pathlib.Path, help="Output .zml file")
    parser.add_argument("--samples", type=int, default=40, help="Random parity samples (default: 40)")
    args = parser.parse_args()
    res = convert_onnx_to_zml(args.onnx_path, args.out_path, verify_samples=args.samples)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
