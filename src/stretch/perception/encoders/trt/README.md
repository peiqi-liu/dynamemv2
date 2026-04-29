# MaskSiglip Speedup

## Dependencies

```bash
pip install onnxscript        # required for torch.onnx.export (new API)
pip install onnxruntime-gpu   # required for ONNX verification in export_onnx.py
pip install tensorrt          # required for build_engine.py and infer_trt.py
```

TensorRT may also be installed via the NVIDIA TensorRT SDK instead of pip depending on your CUDA version.

---

Benchmarked on RTX 4070 (36 SMs), batch=1, output=(480, 640).
Benchmark script: `benchmark.py` (versions 1–3) and `infer_trt.py` (version 4).

---

## Results

### siglip-base-patch16-224

```bash
python3 benchmark.py --version base --iters 50 --engine siglip_mask.engine
```

| # | Version | ms/iter | Peak mem | Speedup vs v1 |
|---|---------|---------|----------|---------------|
| 1 | Original PyTorch fp32 | 1127 ms | 800 MB | 1.0x |
| 2 | Optimized PyTorch fp32 (skip head + gpu interp) | 386 ms | 2591 MB | 2.92x |
| 3 | Optimized PyTorch fp16 | 202 ms | 1328 MB | 5.58x |
| 4 | TensorRT fp16 | 192 ms | 877 MB | 5.86x |

TRT output verification (`infer_trt.py`): max diff 0.007202, mean diff 0.000284 ✅

Note: v3 → v4 is only **1.05x** on RTX 4070 (36 SMs). TRT benefit is expected to be larger on RTX 3080/3090 (68/82 SMs).

### siglip-so400m-patch14-384

```bash
python3 benchmark.py --version so400m --iters 50 --engine siglip_mask_so400m.engine
```

| # | Version | ms/iter | Peak mem | Speedup vs v1 |
|---|---------|---------|----------|---------------|
| 1 | Original PyTorch fp32 | 1611 ms | 3526 MB | 1.0x |
| 2 | Optimized PyTorch fp32 (skip head + gpu interp) | 618 ms | 6078 MB | 2.61x |
| 3 | Optimized PyTorch fp16 | 324 ms | 3082 MB | 4.97x |
| 4 | TensorRT fp16 | 299 ms | 2399 MB | 5.39x |

Note: v3 → v4 is **1.09x** on RTX 4070 (36 SMs).

---

## Version Details

### v1 — Original PyTorch fp32
- Baseline, no changes
- `benchmark.py`: `MaskSiglipEncoderOld.extract_per_pixel_features`

### v2 — Optimized PyTorch fp32
Original file backed up to `siglip_encoder.py.bak` before any changes.
Three changes vs v1, all in `siglip_encoder.py`:

**a) Skip pooling head inside vision_model** (`extract_mask_siglip_features`, line ~174)

`vision_model.forward()` internally runs the full pooling head but the result was discarded. Changed to call encoder submodules directly, bypassing the head entirely.
```python
# before
output = self.model.vision_model(x["pixel_values"], output_hidden_states=True)
feat = output.last_hidden_state

# after
hidden = vm.embeddings(pixel_values)
hidden = vm.encoder(hidden).last_hidden_state
feat = vm.post_layernorm(hidden)
```

**b) GPU interpolate** (`extract_mask_siglip_features`, line ~213)

Interpolating [N, 768, 27, 27] → [N, 768, 480, 640] on CPU was the main bottleneck. Removed the early `.detach().cpu()` so all ops stay on GPU until the very end.
```python
# before
feat = feat.detach().cpu()
...
feat = F.interpolate(feat, image_shape, ...)   # CPU

# after
feat = F.interpolate(feat, image_shape, ...)   # GPU
...
return feat.permute(0, 2, 3, 1).cpu()          # transfer once at the end
```

**c) Remove redundant patch_embedding call** (`extract_mask_siglip_features`, line ~207)

A full Conv2d was run just to read the patch grid size (H, W). Replaced with a config lookup.
```python
# before
N, L, H, W = self.model.vision_model.embeddings.patch_embedding(x["pixel_values"]).shape

# after
H = W = vm.config.image_size // vm.config.patch_size
```

- `benchmark.py`: `MaskSiglipEncoderNew.extract_per_pixel_features`

### v3 — Optimized PyTorch fp16
- Added `use_fp16: bool = True` to `MaskSiglipEncoder.__init__` (`siglip_encoder.py`, line ~148)
- Calls `self.model.half()` on init; casts `pixel_values` to fp16 before forward
- `benchmark.py`: `MaskSiglipEncoderNew` with `enc_fp16.model.half()`

### v4 — TensorRT fp16

> **Default: `siglip-so400m-patch14-384`**. For `siglip-base-patch16-224`, replace `--version so400m` with `--version base` and use `siglip_mask.onnx` / `siglip_mask.engine` as filenames.

**a) Wrap pipeline into nn.Module** (`trt/siglip_trt_module.py`)

`MaskSiglipEncoder` is a plain Python class, not `nn.Module`, so it cannot be exported directly.
`SiglipMaskModule` re-implements the full forward as a single `nn.Module`:
`pixel_values [1, 3, 384, 384] fp16 → features [1, 480, 640, 1152] fp16`

**b) Export to ONNX** (`trt/export_onnx.py`)

Exports `SiglipMaskModule` to ONNX opset 18 via `torch.onnx.export`.

```bash
python export_onnx.py --version so400m --H 480 --W 640 --output siglip_mask_so400m.onnx
```

**c) Compile ONNX to TRT engine** (`trt/build_engine.py`)

Parses the ONNX model and builds a TRT engine with fp16 enabled.
Compilation takes ~3 minutes on 4070. Engine is saved to disk and reused.

**Note: TRT engines are GPU-specific.** An engine compiled on 4070 cannot run on 3080/3090.
The engine must be recompiled on each target machine (ONNX export can be reused across machines).

```bash
python build_engine.py --onnx siglip_mask_so400m.onnx --engine siglip_mask_so400m.engine
# or via CLI
trtexec --onnx=siglip_mask_so400m.onnx --fp16 --saveEngine=siglip_mask_so400m.engine
```

**d) Verify TRT output correctness (Optional)** (`trt/infer_trt.py`)

Loads TRT engine and checks output matches PyTorch fp16 within fp16 tolerance.
Run this after building the engine to confirm correctness before deployment.

```bash
python infer_trt.py --version so400m --H 480 --W 640 --engine siglip_mask_so400m.engine
```

**e) Integrate TRT into MaskSiglipEncoder** (`siglip_encoder.py`, line ~143)

Added `engine_path` parameter. If provided, `extract_mask_siglip_features` runs the TRT engine instead of PyTorch. Falls back to PyTorch fp16 if no engine path given.

The encoder is instantiated in `robot_agent_dynamem.py:226` via `create_obstacle_map()`.
`parameters` is loaded from a YAML config file via `get_parameters(parameter_file)` in the app scripts (e.g. `stretch/app/mapping.py:97`).

To enable TRT, add your `trt_engine_path` to the YAML config:
```yaml
# src/stretch/config/default_planner.yaml
trt_engine_path: src/stretch/perception/encoders/trt/siglip_mask_so400m.engine
```

The engine path is then picked up automatically:
```python
# robot_agent_dynamem.py:226
self.encoder = MaskSiglipEncoder(
    version="so400m",
    feature_matching_threshold=0.14,
    device=self.device,
    engine_path=parameters.get("trt_engine_path", None),  # None = fallback to PyTorch fp16
)
```

