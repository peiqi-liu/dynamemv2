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


from stretch.utils.image import Camera, camera_xyz_to_global_xyz


class GroundingDinoPerception:
    def __init__(
        self,
        version="base",
        device: Optional[str] = None,
        confidence_threshold: Optional[float] = 0.65,
    ):
        """Load trained GroundingDino model for inference.

        Arguments:
            version: groundingdino version, currently supporting IDEA-Research/grounding-dino-tiny and IDEA-Research/grounding-dino-base
            device: which device you want to run the model,
        """
        self.confidence_threshold = confidence_threshold
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        assert version in ["tiny", "base"], "No available model for this version!"
        configuration = "IDEA-Research/grounding-dino-" + version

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
        if not isinstance(rgb, torch.Tensor):
            rgb = torch.Tensor(rgb).to(torch.uint8)
        if isinstance(text, str):
            text = "a " + text + "."
        else:
            text = ""
            for t in text:
                text += "a " + t + "." 
        rgb = rgb.squeeze()
        if rgb.shape[0] != 3:
            rgb = rgb.permute(2, 0, 1)
        # Image.fromarray(torch.from_numpy(rgb).permute(1, 2, 0).cpu().numpy()).save("rgb_debug.png")
        inputs = self.processor(text=[text], images=rgb, return_tensors="pt")
        for input in inputs:
            inputs[input] = inputs[input].to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.Tensor([rgb.size()[-2:]]).to(self.device)
        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=confidence_threshold, text_threshold=0.3, target_sizes=target_sizes
        )[0]
        return results

    def detect_object(
        self,
        rgb: Union[np.ndarray, torch.Tensor],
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
        rgb: torch.Tensor,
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

# g = GroundingDinoPerception()
# from PIL import Image
# rgb = Image.open("brown tape.png")
# rgb = np.array(rgb)
# rgb = torch.Tensor(rgb).to(torch.uint8)
# print(rgb)
# if rgb.shape[0] != 3:
#     rgb = rgb.permute(2, 0, 1)
# inputs = g.processor(images=rgb, text="a brown tape.", return_tensors="pt").to(g.model.device)
# with torch.no_grad():
#     outputs = g.model(**inputs)
# target_sizes = torch.Tensor([rgb.size()[-2:]]).to(g.device)
# results = g.processor.post_process_grounded_object_detection(
#     outputs,
#     inputs.input_ids,
#     threshold=0.6,
#     text_threshold=0.3,
#     target_sizes=target_sizes
# )
# print(results)
