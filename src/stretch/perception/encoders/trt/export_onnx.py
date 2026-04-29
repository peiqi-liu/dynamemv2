"""
Export MaskSiglip pipeline to ONNX and verify output matches PyTorch.

Usage:
    python export_onnx.py [--version base|so400m] [--H 480] [--W 640] [--output siglip_mask.onnx]
"""
import argparse

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from siglip_trt_module import SiglipMaskModule

parser = argparse.ArgumentParser()
parser.add_argument("--version", default="base", choices=["base", "so400m"])
parser.add_argument("--H", type=int, default=480, help="output image height")
parser.add_argument("--W", type=int, default=640, help="output image width")
parser.add_argument("--output", default="siglip_mask.onnx")
args = parser.parse_args()

DEVICE = "cuda"
IMAGE_SHAPE = (args.H, args.W)

if args.version == "base":
    MODEL_NAME = "google/siglip-base-patch16-224"
else:
    MODEL_NAME = "google/siglip-so400m-patch14-384"

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
print(f"Loading {MODEL_NAME} ...")
processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).half().eval()

module = SiglipMaskModule(model, IMAGE_SHAPE).to(DEVICE).half().eval()

# ---------------------------------------------------------------------------
# Dummy input
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
np_image = rng.integers(0, 256, size=(IMAGE_SHAPE[0], IMAGE_SHAPE[1], 3), dtype=np.uint8)
inp = processor(images=np_image, padding="max_length", return_tensors="pt")
pixel_values = inp["pixel_values"].to(DEVICE).half()  # [1, 3, 224, 224]

# ---------------------------------------------------------------------------
# PyTorch reference output
# ---------------------------------------------------------------------------
with torch.no_grad():
    ref_out = module(pixel_values)
print(f"PyTorch output shape: {ref_out.shape}  dtype: {ref_out.dtype}")

# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------
print(f"\nExporting to {args.output} ...")
torch.onnx.export(
    module,
    pixel_values,
    args.output,
    input_names=["pixel_values"],
    output_names=["features"],
    opset_version=18,
    do_constant_folding=True,
)
print("Export done.")

# ---------------------------------------------------------------------------
# Verify with onnxruntime
# ---------------------------------------------------------------------------
try:
    import onnxruntime as ort

    print("\nVerifying with onnxruntime ...")
    sess = ort.InferenceSession(
        args.output,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    ort_out = sess.run(
        ["features"],
        {"pixel_values": pixel_values.cpu().numpy()},  # keep fp16
    )[0]
    ref_fp32 = ref_out.cpu().float()
    ort_out = torch.from_numpy(ort_out).float()
    max_diff = (ref_fp32 - ort_out).abs().max().item()
    mean_diff = (ref_fp32 - ort_out).abs().mean().item()
    print(f"  max diff:  {max_diff:.6f}")
    print(f"  mean diff: {mean_diff:.6f}")
    if max_diff < 1e-2:
        print("  PASS: outputs match within fp16 tolerance")
    else:
        print("  WARN: outputs differ more than expected")
except ImportError:
    print("onnxruntime not installed, skipping verification.")
    print("Install with: pip install onnxruntime-gpu")
