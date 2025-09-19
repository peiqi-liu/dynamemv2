# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the root directory
# of this source tree.
#
# Some code may be adapted from other open-source works with their respective licenses. Original
# license information maybe found below, if so.

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from typing import Optional, Union

import numpy as np
import open_clip
import torch
import timm

from PIL import Image

from .base_encoder import BaseImageTextEncoder


class TulipEncoder(BaseImageTextEncoder):
    """Simple wrapper for encoding different things as text."""

    def __init__(
        self,
        version="so400m",
        device: Optional[str] = None,
        model_weights_dir: Optional[str] = None,
        feature_matching_threshold: float = 0.21,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if model_weights_dir is None:
            model_weights_dir = "."

        if model_weights_dir[-1] != "/":
            model_weights_dir += "/"

        if version == "so400m":
            model_name = "TULIP-so400m-14-384"
            model_path = model_weights_dir + "tulip-so400m-14-384.ckpt"
        elif version == "g":
            model_name = "TULIP-G-16-384"
            model_path = model_weights_dir + "tulip-G-16-384.ckpt"
        else:
            raise ValueError(f"Invalid version: {version}")

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=model_path)
        self.model.eval()
        self.model = self.model.to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.feature_matching_threshold = feature_matching_threshold

    def encode_image(self, image: Union[torch.tensor, np.ndarray]) -> torch.Tensor:
        """Encode this input image to a CLIP vector"""
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy() * 255
        image = image.astype(np.uint8)
        pil_image = Image.fromarray(image)
        processed_image = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(processed_image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features.float()

    def encode_text(self, text: str) -> torch.Tensor:
        """Return clip vector for text"""
        text = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features.float()

    def compute_score(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Compute similarity score between image and text"""
        return (100.0 * image @ text.T).squeeze()


import torch.nn.functional as F
from torchvision import transforms


class MaskTulipEncoder(TulipEncoder):
    def __init__(
        self,
        version="so400m",
        device: Optional[str] = None,
        feature_matching_threshold: float = 0.21,
    ) -> None:
        super().__init__(
            device=device,
            version=version,
            feature_matching_threshold=feature_matching_threshold,
        )
        self.clip_model, self.clip_preprocess = self.model, self.preprocess

    def forward_last_attn(self, x, attn_pool):
        B, N, C = x.shape

        if attn_pool.pos_embed is not None:
            # FIXME interpolate
            x = x + attn_pool.pos_embed.unsqueeze(0).to(x.dtype)

        kv = attn_pool.kv(x).reshape(B, N, 2, attn_pool.num_heads, attn_pool.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        x = v
        x = x.transpose(1, 2).reshape(B, -1, C)
        x = attn_pool.proj(x)
        x = attn_pool.proj_drop(x)

        x = x + attn_pool.mlp(attn_pool.norm(x))
        return x

    def extract_mask_siglip_features(self, x, image_shape):
        N, L, H, W = self.clip_model.visual.trunk.patch_embed.proj(x).shape
        with torch.no_grad():
            x = self.clip_model.visual.trunk.forward_features(x)
            x = self.forward_last_attn(x, self.clip_model.visual.trunk.attn_pool)
            feat = x.reshape(N, H, W, L).permute(0, 3, 1, 2)
        feat = F.interpolate(feat, image_shape, mode="bilinear", align_corners=True)
        feat = F.normalize(feat, dim=1)
        return feat.permute(0, 2, 3, 1)

    def run_mask_siglip(self, image, image_shape):
        """
        Run mask siglip
        Input:
            image: RGB image, shape [3, H, W]
        """
        return_image = image
        if image_shape is not None:
            if isinstance(return_image, Image.Image):
                return_image = np.array(image)
            if isinstance(return_image, np.ndarray):
                return_image = torch.from_numpy(return_image)
            if return_image.ndim == 3:
                return_image = return_image.unsqueeze(0)
            return_image = F.interpolate(
                return_image, size=image_shape, mode="bilinear", align_corners=False
            ).squeeze()
        if not isinstance(image, Image.Image):
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy() * 255
            image = image.astype(np.uint8).transpose(1, 2, 0)
            image = Image.fromarray(image)
        input = (
            self.clip_preprocess(image)
            .unsqueeze(0)
            .to(self.device)
        )
        features = self.extract_mask_siglip_features(input, image_shape).cpu()

        return return_image, features


if __name__ == "__main__":
    encoder = MaskTulipEncoder()
    # image = Image.open("apple.jpg")
    # image = torch.from_numpy(np.array(image))
    # print(image.shape)
    # tulip_feature = encoder.encode_image(image)
    # # tulip_feature = encoder.encode_text("apple")
    # tulip_feature = tulip_feature.cpu().squeeze()
    # print(tulip_feature.shape)

    tulip_feature = encoder.encode_text("human hand").cpu().squeeze()

    image = Image.open("rgb.jpg")
    image = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    _, tulip_features = encoder.run_mask_siglip(image, (360, 270))
    tulip_features = tulip_features.cpu()
    print(tulip_features.shape)
    
    sim = (tulip_features @ tulip_feature).squeeze()
    sim = sim.cpu().numpy()

    print(tulip_features.norm(dim = -1), tulip_feature.norm(dim = -1))

    from matplotlib import pyplot as plt
    print(sim.min(), sim.max())
    plt.imshow(sim)
    plt.savefig("tulip_sim.png")
    plt.close()