"""
SiglipMaskModule: wraps the full MaskSiglip pipeline into a single nn.Module
for ONNX/TensorRT export.

Input:  pixel_values  [1, 3, image_size, image_size]  fp16
Output: features      [1, out_H, out_W, feat_dim]     fp16
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SiglipMaskModule(nn.Module):
    def __init__(self, model, image_shape):
        """
        Args:
            model: AutoModel loaded from HuggingFace (SiglipModel)
            image_shape: (out_H, out_W) — fixed output resolution
        """
        super().__init__()
        vm = model.vision_model
        self.embeddings     = vm.embeddings
        self.encoder        = vm.encoder
        self.post_layernorm = vm.post_layernorm
        self.head_attn      = vm.head.attention
        self.head_ln        = vm.head.layernorm
        self.head_mlp       = vm.head.mlp

        patch_size       = vm.config.patch_size
        image_size       = vm.config.image_size
        self.patch_H     = image_size // patch_size
        self.patch_W     = image_size // patch_size
        self.image_shape = image_shape  # (out_H, out_W)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # 1. encoder (skip pooling head)
        hidden = self.embeddings(pixel_values)
        hidden = self.encoder(hidden).last_hidden_state
        feat   = self.post_layernorm(hidden)          # [N, num_patches, C]

        # 2. V-projection using head attention weights (skip Q/K/softmax)
        x = F.linear(feat, self.head_attn.in_proj_weight, self.head_attn.in_proj_bias)
        N, L, C = x.shape
        x = x.view(N, L, 3, C // 3).permute(2, 0, 1, 3).reshape(3 * N, L, C // 3)
        x = F.linear(x, self.head_attn.out_proj.weight, self.head_attn.out_proj.bias)
        _, _, feat = x.tensor_split(3, dim=0)         # [N, num_patches, feat_dim]

        # 3. residual + layernorm + mlp
        residual = feat
        feat = self.head_ln(feat)
        feat = residual + self.head_mlp(feat)

        # 4. reshape to spatial grid → normalize → interpolate → normalize
        feat_dim = feat.shape[-1]
        feat = feat.reshape(N, self.patch_H, self.patch_W, feat_dim).permute(0, 3, 1, 2)
        feat = F.normalize(feat, dim=1)
        feat = F.interpolate(feat, self.image_shape, mode="bilinear", align_corners=True)
        feat = F.normalize(feat, dim=1)

        return feat.permute(0, 2, 3, 1)               # [N, out_H, out_W, C]
