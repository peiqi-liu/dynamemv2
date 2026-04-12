"""
Run TRT engine inference, verify output matches PyTorch, and benchmark speed.

Usage:
    python infer_trt.py [--version base|so400m] [--H 480] [--W 640]
                        [--engine siglip_mask.engine] [--iters 50] [--warmup 5]
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

from siglip_trt_module import SiglipMaskModule

parser = argparse.ArgumentParser()
parser.add_argument("--version", default="base", choices=["base", "so400m"])
parser.add_argument("--H", type=int, default=480)
parser.add_argument("--W", type=int, default=640)
parser.add_argument("--engine", default="siglip_mask.engine")
args = parser.parse_args()

DEVICE = "cuda"
IMAGE_SHAPE = (args.H, args.W)

if args.version == "base":
    MODEL_NAME = "google/siglip-base-patch16-224"
else:
    MODEL_NAME = "google/siglip-so400m-patch14-384"

# ---------------------------------------------------------------------------
# Load PyTorch model
# ---------------------------------------------------------------------------
print(f"Loading {MODEL_NAME} ...")
processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).half().eval()
pt_module = SiglipMaskModule(model, IMAGE_SHAPE).to(DEVICE).half().eval()

# ---------------------------------------------------------------------------
# Load TRT engine
# ---------------------------------------------------------------------------
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(TRT_LOGGER)

print(f"Loading TRT engine from {args.engine} ...")
with open(args.engine, "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
context = engine.create_execution_context()

# ---------------------------------------------------------------------------
# Dummy input
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
np_image = rng.integers(0, 256, size=(IMAGE_SHAPE[0], IMAGE_SHAPE[1], 3), dtype=np.uint8)
inp = processor(images=np_image, padding="max_length", return_tensors="pt")
pixel_values = inp["pixel_values"].to(DEVICE).half()

# ---------------------------------------------------------------------------
# Allocate TRT I/O buffers
# ---------------------------------------------------------------------------
input_shape  = tuple(pixel_values.shape)          # [1, 3, H_model, W_model]
output_shape = (1, IMAGE_SHAPE[0], IMAGE_SHAPE[1], pt_module.head_ln.normalized_shape[0])

d_input  = torch.empty(input_shape,  dtype=torch.float16, device=DEVICE)
d_output = torch.empty(output_shape, dtype=torch.float16, device=DEVICE)
d_input.copy_(pixel_values)

# ---------------------------------------------------------------------------
# PyTorch reference output
# ---------------------------------------------------------------------------
with torch.no_grad():
    pt_out = pt_module(pixel_values)
print(f"PyTorch output shape: {pt_out.shape}")

# ---------------------------------------------------------------------------
# TRT inference helper
# ---------------------------------------------------------------------------
def run_trt():
    context.execute_v2([d_input.data_ptr(), d_output.data_ptr()])
    torch.cuda.synchronize()
    return d_output

# Warmup TRT
for _ in range(3):
    run_trt()

trt_out = run_trt()

# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------
max_diff  = (pt_out.float() - trt_out.float()).abs().max().item()
mean_diff = (pt_out.float() - trt_out.float()).abs().mean().item()
print(f"\nVerification:")
print(f"  max diff:  {max_diff:.6f}")
print(f"  mean diff: {mean_diff:.6f}")
if max_diff < 5e-2:
    print("  PASS")
else:
    print("  WARN: larger diff than expected")
