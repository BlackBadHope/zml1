> **Canonical Source of Truth:** `zml1` is also bundled in **[`BlackBadHope/integrity-harness`](https://github.com/BlackBadHope/integrity-harness)** (pure Python stdlib, `dependencies = []`).  
> This standalone repository is kept for users who only want the 172-line single-file runtime.

# zml1

**172 lines of pure Python 3.12+ stdlib** executing small static ONNX MLP/DAG graphs (`math.sumprod` + `math.erf`) with **zero runtime dependencies** — no `onnxruntime`, no `numpy`, no `torch`, and `0 MiB` VRAM.

I extracted this from my local IDE hook & guardrail stack after getting tired of paying ~220 ms `onnxruntime` + `numpy` import cold-start (and wheel/ABI churn across Windows and CPU-only Linux) just to score a tiny 10 KB classifier on every tool call.

## 5-Line Usage

```python
from zml1 import ZmlModel

model = ZmlModel("classifier.zml")
outputs = model.run([0.1, -0.2, 0.3, 0.4])
probs = outputs["probs"]
```

Convert an existing `.onnx` model offline (only conversion needs `onnx`, `numpy`, and `onnxruntime`):

```bash
python export_onnx.py model.onnx model.zml --samples 40
```

## Verify Locally in 2 Seconds (Zero Third-Party Imports)

```bash
# Proves zero site-packages / third-party imports at runtime:
python -S tests/test_zml1.py

# Optional: if numpy, onnx, and onnxruntime are installed, also runs live ORT parity + cold-start diff:
python tests/test_zml1.py
```

## Measured Benchmarks (Synthetic `32 → 64 → 4` MLP: `Gemm → LayerNorm → Erf → Gemm → Softmax`)

Measured live via `tests/test_zml1.py` on Windows x64, Python 3.12, `onnxruntime 1.32.0` (`10.7 KB` `.zml`, 5 cold-start subprocess medians, 40 parity samples):

| Runtime | Runtime Deps | Cold Import + Load + 1st Run (ms) | Steady-State p50 (µs) | Steady-State p95 (µs) | Max Abs Diff vs ORT | Argmax Mismatches |
|---|---|---:|---:|---:|---:|---:|
| **`zml1` (`python -S`)** | **0 (stdlib only)** | **57.65 ms** (`3.85×` faster) | 50.7 µs | 65.7 µs | **`3e-7`** | **0 / 40** |
| `onnxruntime 1.32.0` (CPU) | C++ wheel + `numpy` | 221.85 ms | **13.2 µs** | **34.7 µs** | `0.0` (baseline) | `0 / 40` |

## Supported ONNX Operators (14 Total)

`Gemm`, `LayerNormalization`, `Erf`, `Add`, `Sub`, `Mul`, `Div`, `Sigmoid`, `Softmax`, `Clip`, `Slice`, `Concat`, `Squeeze`, `Constant`.

Unsupported operators raise `NotImplementedError` immediately at runtime (fail-closed).

## Honest Limitations & Non-Goals

- **Not faster than BLAS / ONNX Runtime in steady state:** Once loaded in a long-lived server or on larger matrices / batch sizes, C++ SIMD wins easily. `zml1` exists strictly for **sub-millisecond tiny classifiers (`batch=1`) inside short-lived CLI/IDE hooks** where cold-start, zero-wheel deployment, and 3-minute full-source auditability matter more than peak GFLOPS.
- **CPU only, single-threaded, `batch=1`, Python float64 evaluation over `f32`/`i64` tensors.** No CUDA, no AVX intrinsics, no INT8/FP16 kernels.
- **No convolutions, attention, dynamic shapes, control-flow ops (`If`/`Loop`), or autograd.**
- **Fixed 14-op subset:** intentionally kept tiny so the entire runtime fits in one readable 172-line file (`zml1.py`).

## License

MIT — see [LICENSE](LICENSE).
