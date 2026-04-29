"""
Benchmark: old vs optimized vs fp16 vs TensorRT MaskSiglipEncoder
Usage: python benchmark.py [--version base|so400m] [--H 480] [--W 640]
                           [--batch 1] [--iters 50] [--engine siglip_mask.engine]
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

torch.set_float32_matmul_precision('high')

parser = argparse.ArgumentParser()
parser.add_argument("--version", default="base", choices=["base", "so400m"])
parser.add_argument("--H", type=int, default=480)
parser.add_argument("--W", type=int, default=640)
parser.add_argument("--batch", type=int, default=1)
parser.add_argument("--iters", type=int, default=50)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--engine", default=None, help="path to TRT engine file (optional)")
args = parser.parse_args()

import abc
from transformers import AutoModel, AutoProcessor, AutoTokenizer
from siglip_trt_module import SiglipMaskModule

class _BaseEncoder(abc.ABC):
    @abc.abstractmethod
    def encode_image(self, image): raise NotImplementedError
    @abc.abstractmethod
    def encode_text(self, text): raise NotImplementedError
    @abc.abstractmethod
    def compute_score(self, image, text): raise NotImplementedError

class SiglipEncoder(_BaseEncoder):
    def __init__(self, normalize=True, device=None, version=None,
                 feature_matching_threshold=0.05, **kwargs):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.normalize = normalize
        self.feature_matching_threshold = feature_matching_threshold
        if version is None:
            version = "base"
        if version == "base":
            model_name = "google/siglip-base-patch16-224"
        elif version == "so400m":
            model_name = "google/siglip-so400m-patch14-384"
        else:
            raise ValueError(f"Invalid version {version}")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)

    def encode_image(self, image):
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()
        image = image.astype(np.uint8)
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        if self.normalize:
            feats /= feats.norm(dim=-1, keepdim=True)
        return feats.float()

    def encode_text(self, text):
        inputs = self.tokenizer([text], padding="max_length", return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = self.model.get_text_features(**inputs)
        if self.normalize:
            feats /= feats.norm(dim=-1, keepdim=True)
        return feats.float()

    def compute_score(self, image, text):
        return torch.cosine_similarity(image, text, dim=-1)


# ---------------------------------------------------------------------------
# v1: OLD implementation
# ---------------------------------------------------------------------------
class MaskSiglipEncoderOld(SiglipEncoder):
    def __init__(self, device=None, version=None, feature_matching_threshold=0.12):
        super().__init__(normalize=True, device=device, version=version,
                         feature_matching_threshold=feature_matching_threshold)

    def forward_one_block_(self, resblocks, x):
        x = F.linear(x, resblocks.in_proj_weight, resblocks.in_proj_bias)
        N, L, C = x.shape
        x = x.view(N, L, 3, C // 3).permute(2, 0, 1, 3).reshape(3 * N, L, C // 3)
        x = F.linear(x, resblocks.out_proj.weight, resblocks.out_proj.bias)
        q, k, v = x.tensor_split(3, dim=0)
        return v

    def extract_per_pixel_features(self, x, image_shape):
        with torch.no_grad():
            output = self.model.vision_model(x["pixel_values"], output_hidden_states=True)
            feat = output.last_hidden_state
            feat = self.forward_one_block_(self.model.vision_model.head.attention, feat)
            feat = self.model.vision_model.head.layernorm(feat)
            feat = feat + self.model.vision_model.head.mlp(feat)
            feat = feat.detach().cpu()
            N, L, H, W = self.model.vision_model.embeddings.patch_embedding(
                x["pixel_values"]
            ).shape
            feat = feat.reshape(N, H, W, L).permute(0, 3, 1, 2)
        features = []
        for f, size in zip(feat, image_shape):
            f = F.interpolate(f.unsqueeze(0), size, mode="bilinear", align_corners=True)[0]
            f = F.normalize(f, dim=0).permute(1, 2, 0)
            features.append(f.detach().cpu())
        return features


# ---------------------------------------------------------------------------
# v2/v3: NEW implementation (fp32 and fp16)
# ---------------------------------------------------------------------------
class MaskSiglipEncoderNew(SiglipEncoder):
    def __init__(self, device=None, version=None, feature_matching_threshold=0.12):
        super().__init__(normalize=True, device=device, version=version,
                         feature_matching_threshold=feature_matching_threshold)
        self._patch_H = self.model.vision_model.config.image_size // self.model.vision_model.config.patch_size
        self._patch_W = self._patch_H

    def forward_one_block_(self, resblocks, x):
        x = F.linear(x, resblocks.in_proj_weight, resblocks.in_proj_bias)
        N, L, C = x.shape
        x = x.view(N, L, 3, C // 3).permute(2, 0, 1, 3).reshape(3 * N, L, C // 3)
        x = F.linear(x, resblocks.out_proj.weight, resblocks.out_proj.bias)
        _, _, v = x.tensor_split(3, dim=0)
        return v

    def extract_per_pixel_features(self, x, image_shape):
        vm = self.model.vision_model
        with torch.no_grad():
            hidden = vm.embeddings(x["pixel_values"])
            hidden = vm.encoder(hidden).last_hidden_state
            feat = vm.post_layernorm(hidden)
            feat = self.forward_one_block_(vm.head.attention, feat)
            residual = feat
            feat = vm.head.layernorm(feat)
            feat = residual + vm.head.mlp(feat)
            N = feat.shape[0]
            L = feat.shape[-1]
            H, W = self._patch_H, self._patch_W
            feat = feat.reshape(N, H, W, L).permute(0, 3, 1, 2)
            feat = F.normalize(feat, dim=1)
            feat = F.interpolate(feat, image_shape[0], mode="bilinear", align_corners=True)
            feat = F.normalize(feat, dim=1)
        return feat.permute(0, 2, 3, 1).cpu()


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
DEVICE = "cuda"
IMAGE_SHAPE = (args.H, args.W)
BATCH = args.batch
ITERS = args.iters
WARMUP = args.warmup

rng = np.random.default_rng(42)
np_images = [
    rng.integers(0, 256, size=(IMAGE_SHAPE[0], IMAGE_SHAPE[1], 3), dtype=np.uint8)
    for _ in range(BATCH)
]
image_shapes = [IMAGE_SHAPE] * BATCH

def make_input(encoder, images):
    inp = encoder.processor(images=images, padding="max_length", return_tensors="pt")
    return {k: v.to(DEVICE) for k, v in inp.items()}

def free_encoder(enc):
    del enc.model
    del enc
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------
def bench(fn, warmup, iters, label):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    mem_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
    ms_per = elapsed / iters * 1000
    print(f"  {label:40s}  {ms_per:7.2f} ms/iter   peak mem {mem_mb:.0f} MB")
    return ms_per

# ---------------------------------------------------------------------------
# Benchmark — load each model separately to avoid OOM
# ---------------------------------------------------------------------------
print(f"\n[Benchmark]  version={args.version}  batch={BATCH}  output={IMAGE_SHAPE}  iters={ITERS}")

print("Loading v1 ...")
enc_old = MaskSiglipEncoderOld(device=DEVICE, version=args.version)
enc_old.model.eval()
x_old = make_input(enc_old, np_images)
ms_old = bench(
    lambda: enc_old.extract_per_pixel_features(x_old, image_shapes),
    WARMUP, ITERS, "v1: old (fp32, cpu interp)"
)
free_encoder(enc_old)

print("Loading v2 ...")
enc_new = MaskSiglipEncoderNew(device=DEVICE, version=args.version)
enc_new.model.eval()
x_new = make_input(enc_new, np_images)
ms_new = bench(
    lambda: enc_new.extract_per_pixel_features(x_new, image_shapes),
    WARMUP, ITERS, "v2: optimized (fp32, gpu interp, skip head)"
)
free_encoder(enc_new)

print("Loading v3 ...")
enc_fp16 = MaskSiglipEncoderNew(device=DEVICE, version=args.version)
enc_fp16.model.eval()
enc_fp16.model = enc_fp16.model.half()
x_fp16 = {k: v.half() if v.dtype == torch.float32 else v for k, v in make_input(enc_fp16, np_images).items()}
ms_fp16 = bench(
    lambda: enc_fp16.extract_per_pixel_features(x_fp16, image_shapes),
    WARMUP, ITERS, "v3: optimized fp16"
)

results = {"v1": ms_old, "v2": ms_new, "v3": ms_fp16}

# ---------------------------------------------------------------------------
# v4: TRT setup (optional)
# ---------------------------------------------------------------------------
if args.engine is not None:
    import tensorrt as trt
    print(f"Loading TRT engine from {args.engine} ...")
    trt_logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(trt_logger)
    with open(args.engine, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    trt_context = engine.create_execution_context()

    _pt_module = SiglipMaskModule(enc_fp16.model, IMAGE_SHAPE).to(DEVICE).half().eval()
    out_shape = (BATCH, IMAGE_SHAPE[0], IMAGE_SHAPE[1], _pt_module.head_ln.normalized_shape[0])
    trt_input_buf  = x_fp16["pixel_values"].clone()
    trt_output_buf = torch.empty(out_shape, dtype=torch.float16, device=DEVICE)
    print("TRT engine loaded.")

    def run_trt():
        trt_input_buf.copy_(x_fp16["pixel_values"])
        trt_context.execute_v2([trt_input_buf.data_ptr(), trt_output_buf.data_ptr()])
        return trt_output_buf.cpu()

    ms_trt = bench(run_trt, WARMUP, ITERS, "v4: TensorRT fp16 (+cpu transfer)")
    results["v4"] = ms_trt

free_encoder(enc_fp16)

print(f"\n{'='*65}")
print(f"  v1 → v2:  {ms_old/ms_new:.2f}x  ({ms_old:.2f} ms → {ms_new:.2f} ms)")
print(f"  v1 → v3:  {ms_old/ms_fp16:.2f}x  ({ms_old:.2f} ms → {ms_fp16:.2f} ms)")
if "v4" in results:
    print(f"  v1 → v4:  {ms_old/results['v4']:.2f}x  ({ms_old:.2f} ms → {results['v4']:.2f} ms)")
    print(f"  v3 → v4:  {ms_fp16/results['v4']:.2f}x  ({ms_fp16:.2f} ms → {results['v4']:.2f} ms)")
print(f"{'='*65}\n")
