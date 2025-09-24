# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the root directory
# of this source tree.
#
# Some code may be adapted from other open-source works with their respective licenses. Original
# license information maybe found below, if so.

# (c) 2024 Hello Robot by Atharva Pusalkar
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional, Union

import numpy as np
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from PIL import Image


from stretch.utils.image import Camera, camera_xyz_to_global_xyz


class LLMDetPerception:
    def __init__(
        self,
        version="large",
        device: Optional[str] = None,
        confidence_threshold: Optional[float] = 0.65,
    ):
        """Load trained LLMDet model for inference.

        Arguments:
            version: llmdet version, currently supporting iSEE-Laboratory/llmdet_large and iSEE-Laboratory/llmdet_base and iSEE-Laboratory/llmdet_tiny
            device: which device you want to run the model,
        """
        self.confidence_threshold = confidence_threshold
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        assert version in ["large", "base", "tiny"], "No available model for this version!"
        configuration = "iSEE-Laboratory/llmdet_" + version

        self.processor = AutoProcessor.from_pretrained(configuration)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(configuration).to(
            self.device
        )

        print(f"Loaded lmmdet model from {configuration}")

    def predict(
        self,
        rgb: Union[np.ndarray, torch.Tensor],
        text: Union[str, List[str]],
        confidence_threshold: Optional[float] = None,
    ):
        # if not isinstance(rgb, torch.Tensor):
        #     rgb = torch.Tensor(rgb).to(torch.uint8)
        if isinstance(text, str):
            text = ["a " + text]
        else:
            text = ["a " + t for t in text]
        # if isinstance(rgb, torch.Tensor):
        #     rgb = rgb.squeeze()
        #     if rgb.shape[0] != 3:
        #         rgb = rgb.permute(2, 0, 1)
        if isinstance(rgb, torch.Tensor):
            rgb = Image.fromarray(rgb.numpy())
        elif isinstance(rgb, np.ndarray):
            rgb = Image.fromarray(rgb)

        rgb.save("test.png")
        
        inputs = self.processor(text=[text], images=rgb, return_tensors="pt")
        for input in inputs:
            inputs[input] = inputs[input].to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # target_sizes = torch.Tensor([rgb.size()[-2:]]).to(self.device)
        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold
        results = self.processor.image_processor.post_process_object_detection(
            outputs, threshold=confidence_threshold, target_sizes=[(rgb.height, rgb.width)]
        )[0]
        return results

    def detect_object(
        self,
        rgb: Union[np.ndarray, torch.Tensor, Image.Image],
        text: Union[str, List[str]],
        confidence_threshold: Optional[float] = None,
    ):
        """Try to find target objects given one or many text queries.
        Arguments:
            rgb: ideally of shape (C, H, W), the pixel value should be integer between [0, 255]
        """
        results = self.predict(rgb, text, confidence_threshold)

        return results["scores"], results["boxes"]

    def compute_obj_coord(
        self,
        text: str,
        rgb: Union[np.ndarray, torch.Tensor, Image.Image],
        depth: torch.Tensor,
        camera_K: torch.Tensor,
        camera_pose: torch.Tensor,
        confidence_threshold: Optional[float] = None,
        depth_threshold: float = 3.0,
    ):
        height, width = depth.squeeze().shape
        camera = Camera.from_K(np.array(camera_K), width=width, height=height)
        camera_xyz = camera.depth_to_xyz(np.array(depth))
        xyz = torch.Tensor(camera_xyz_to_global_xyz(camera_xyz, np.array(camera_pose)))

        scores, boxes = self.detect_object(
            rgb=rgb, text=text, confidence_threshold=confidence_threshold
        )
        for idx, (score, bbox) in enumerate(
            sorted(zip(scores, boxes), key=lambda x: x[0], reverse=True)
        ):

            tl_x, tl_y, br_x, br_y = bbox
            w, h = depth.shape
            tl_x, tl_y, br_x, br_y = (
                int(max(0, tl_x.item())),
                int(max(0, tl_y.item())),
                int(min(h, br_x.item())),
                int(min(w, br_y.item())),
            )

            if torch.min(depth[tl_y:br_y, tl_x:br_x].reshape(-1)) < depth_threshold:
                return torch.median(
                    xyz[tl_y:br_y, tl_x:br_x].reshape(-1, 3), dim=0
                ).values
        return None


if __name__ == "__main__":
    d = LLMDetPerception()
    import cv2
    from PIL import Image
    import numpy as np

    image = Image.open("brown tape.png")
    text_labels = ["a brown tape"]
    print(d.predict(image, text_labels))