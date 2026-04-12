"""
Compile ONNX model to TensorRT engine.

Usage:
    python build_engine.py [--onnx siglip_mask.onnx] [--engine siglip_mask.engine] [--fp16]

Alternatively, use trtexec directly:
    trtexec --onnx=siglip_mask.onnx --fp16 --saveEngine=siglip_mask.engine
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--onnx", default="siglip_mask.onnx")
parser.add_argument("--engine", default="siglip_mask.engine")
parser.add_argument("--fp16", action="store_true", default=True)
args = parser.parse_args()

try:
    import tensorrt as trt
except ImportError:
    print("TensorRT not installed.")
    print("Install: pip install tensorrt  or  use trtexec CLI instead:")
    print(f"  trtexec --onnx={args.onnx} --fp16 --saveEngine={args.engine}")
    exit(1)

TRT_LOGGER = trt.Logger(trt.Logger.INFO)

print(f"Building TRT engine from {args.onnx} ...")
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser_onnx = trt.OnnxParser(network, TRT_LOGGER)

with open(args.onnx, "rb") as f:
    if not parser_onnx.parse(f.read()):
        for i in range(parser_onnx.num_errors):
            print(f"  ONNX parse error: {parser_onnx.get_error(i)}")
        exit(1)

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4 GB

if args.fp16 and builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
    print("  FP16 enabled")

engine_bytes = builder.build_serialized_network(network, config)
if engine_bytes is None:
    print("Failed to build engine.")
    exit(1)

with open(args.engine, "wb") as f:
    f.write(engine_bytes)

print(f"Engine saved to {args.engine}")
