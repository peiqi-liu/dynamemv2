# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the root directory
# of this source tree.
#
# Some code may be adapted from other open-source works with their respective licenses. Original
# license information maybe found below, if so.

from typing import Optional, Union
from PIL import Image

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel
from torch.nn import functional as F

from stretch.utils.logger import Logger

logger = Logger(__name__)

# pip install git+https://github.com/huggingface/transformers.git

MODEL_DINOV3_VITS = "dinov3_vits16"
MODEL_DINOV3_VITSP = "dinov3_vits16plus"
MODEL_DINOV3_VITB = "dinov3_vitb16"
MODEL_DINOV3_VITL = "dinov3_vitl16"
MODEL_DINOV3_VITHP = "dinov3_vith16plus"
MODEL_DINOV3_VIT7B = "dinov3_vit7b16"

MODEL_VERSIONS = {
    MODEL_DINOV3_VITS: "facebook/dinov3-vits16-pretrain-lvd1689m",
    MODEL_DINOV3_VITSP: "facebook/dinov3-vits16plus-pretrain-lvd1689m",
    MODEL_DINOV3_VITB: "facebook/dinov3-vitb16-pretrain-lvd1689m",
    MODEL_DINOV3_VITL: "facebook/dinov3-vitl16-pretrain-lvd1689m",
    MODEL_DINOV3_VITHP: "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    MODEL_DINOV3_VIT7B: "facebook/dinov3-vit7b16-pretrain-lvd1689m",
}

PATCH_SIZE = 16
IMAGE_SIZE = 768

# quantization filter for the given patch size
patch_quant_filter = torch.nn.Conv2d(1, 1, PATCH_SIZE, stride=PATCH_SIZE, bias=False)
patch_quant_filter.weight.data.fill_(1.0 / (PATCH_SIZE * PATCH_SIZE))

# image resize transform to dimensions divisible by patch size
def compute_size(
    mask_image: Image,
    image_size: int = IMAGE_SIZE,
    patch_size: int = PATCH_SIZE,
) -> torch.Tensor:
    w, h = mask_image.size
    h_patches = int(image_size / patch_size)
    w_patches = int((w * image_size) / (h * patch_size))
    return h_patches * patch_size, w_patches * patch_size

class Dinov3Encoder:
    """Image feature encoder using Dinov3 model.

    Referencing the repo: https://github.com/facebookresearch/dinov3/
    """

    def __init__(
        self,
        device: Optional[str] = None,
        version: Optional[str] = "dinov3_vits16",
        feature_matching_threshold: float = 0.05,
        **kwargs,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.version = version
        self.feature_matching_threshold = feature_matching_threshold
        pretrained_model_name = MODEL_VERSIONS[self.version]
        self.processor = AutoImageProcessor.from_pretrained(pretrained_model_name)
        self.model = AutoModel.from_pretrained(
            pretrained_model_name,
            device_map=self.device
        )

    def run_model(self, image: Union[torch.tensor, np.ndarray, Image.Image]):
        if not isinstance(image, Image.Image):
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            image = image.astype(np.uint8)
            image = Image.fromarray(image)
        input = self.processor(images=image, return_tensors="pt", do_resize=False)
        for i in input:
            input[i] = input[i].to(self.device)
        with torch.inference_mode():
            outputs = self.model(**input)
        return input,outputs

    def encode_image(
        self,
        image: Union[torch.tensor, np.ndarray, Image.Image],
    ) -> torch.Tensor:
        """Encode this input image to a feature vector"""
        _, outputs = self.run_model(image)
        return F.normalize(outputs.pooler_output, dim=-1).squeeze()
        
    def extract_per_pixel_features(self, image: Union[torch.tensor, np.ndarray, Image.Image], image_shape):
        if image_shape is None:
            if not isinstance(image, Image.Image):
                image_shape = image.shape[-2:]
            else:
                image_shape = image.size
        input, outputs = self.run_model(image)
        feats = outputs.last_hidden_state
        embedding_shape = self.model.embeddings.patch_embeddings(input["pixel_values"]).shape[2:]
        feats = feats[:, 5:].reshape(feats.shape[0], *embedding_shape, feats.shape[-1])
        if feats.ndim == 3:
            feats = feats.unsqueeze(0)
        feats = feats.permute(0, 3, 1, 2)
        feats = F.normalize(feats, dim=1)
        if image_shape is not None:
            feats = F.interpolate(feats, image_shape, mode="bilinear", align_corners=True)
        feats = F.normalize(feats, dim=1)
        feats = feats.permute(0, 2, 3, 1).squeeze()
        return feats


if __name__ == "__main__":
    import cv2
    image = np.array(cv2.imread("rgb.jpg"))
    print(image.shape)
    # image = Image.fromarray(image)
    encoder = Dinov3Encoder()
    feats = encoder.extract_per_pixel_features(image, (424, 240))

    image = np.array(cv2.imread("apple.jpg"))
    print(image.shape)
    feature = encoder.encode_image(image)
    print(feature.shape, feats.shape)
    sim = (feats @ feature).squeeze()
    sim = sim.cpu().numpy()

    from matplotlib import pyplot as plt
    print(sim.min(), sim.max())
    plt.imshow(sim > 0.14)
    plt.savefig("sim.png")
    plt.close()
    sim = sim.reshape(-1)
    plt.hist(sim, bins = 100)
    plt.savefig("sim_hist.png")