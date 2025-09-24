# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the root directory
# of this source tree.
#
# Some code may be adapted from other open-source works with their respective licenses. Original
# license information maybe found below, if so.

from collections import namedtuple
import logging
import os
import re
from typing import List, Optional, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import median_filter
from torch import Tensor

from stretch.llms import OpenaiClient
from stretch.llms.qwen_client import Qwen25VLClient
from stretch.llms.internvl_client import InternVLClient
from stretch.llms.gemini_client import GeminiClient
from stretch.llms.prompts import DYNAMEM_VISUAL_GROUNDING_PROMPT
from stretch.utils.image import Camera, camera_xyz_to_global_xyz
from stretch.utils.voxel import VoxelizedPointcloud

logger = logging.getLogger(__name__)

Frame = namedtuple(
    "Frame",
    [
        "camera_pose",
        "camera_K",
        "rgb",
        "depth",
    ],
)


class VisualGroundingAlgorithm:
    def __init__(
        self,
        semantic_memory_resolution: float = 0.05,
        max_depth: float = 2.5,
        min_depth: float = 0.1,
        encoder=None,
        point_update_threshold: float = 0.9,
        detection=None,
        image_shape=(480, 360),
        log="test",
        mllm=False,
        device: Optional[str] = None,
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.max_depth = max_depth
        self.min_depth = min_depth

        self.point_update_threshold = point_update_threshold
        self._history_soft: Optional[Tensor] = None
        self.semantic_memory = VoxelizedPointcloud(
            voxel_size=semantic_memory_resolution
        ).to(self.device)
        self.encoder = encoder
        self.image_shape = image_shape
        self.obs_count = 0
        self.detection_model = detection
        self.log = log
        self.mllm = mllm
        if self.mllm:
            # Used to do visual grounding task
            self.gpt_client = OpenaiClient(
                DYNAMEM_VISUAL_GROUNDING_PROMPT, model="gpt-5-chat-latest"
            )
            # self.gpt_client = Qwen25VLClient(
            #     DYNAMEM_VISUAL_GROUNDING_PROMPT, model_size="7B"
            # )
            # self.gpt_client = InternVLClient(
            #     DYNAMEM_VISUAL_GROUNDING_PROMPT, model_size="4B", quantization="int8"
            # )
            # self.gpt_client = GeminiClient(
            #     DYNAMEM_VISUAL_GROUNDING_PROMPT, model="gemini-2.5-pro"
            # )

        # Attributes for EQA, If you are not running EQA module, this will stay the same.
        self._question: Optional[str] = None
        self.relevant_objects: Optional[list] = None
        self.observations: Optional[list] = []

        self.history_outputs: List[str] = []

    def find_alignment_over_model(self, queries: str) -> Optional[Tensor]:
        clip_text_tokens = self.encoder.encode_text(queries).cpu()
        points, features, _, _ = self.semantic_memory.get_pointcloud()
        if points is None:
            return None
        features = F.normalize(features, p=2, dim=-1).cpu()
        point_alignments = clip_text_tokens.float() @ features.float().T

        return point_alignments

    def find_alignment_for_text(self, text: str) -> Optional[Tensor]:
        points, _, _, _ = self.semantic_memory.get_pointcloud()
        alignments = self.find_alignment_over_model(text).cpu()
        return points[alignments.argmax(dim=-1)].detach().cpu()

    def find_obs_id_for_text(self, text: str):
        obs_counts = self.semantic_memory._obs_counts
        alignments = self.find_alignment_over_model(text).cpu()
        return obs_counts[alignments.argmax(dim=-1)].detach().cpu()

    def verify_point(
        self,
        text: str,
        point: Union[torch.Tensor, np.ndarray],
        distance_threshold: float = 0.1,
        similarity_threshold: float = 0.14,
    ):
        """
        Running visual grounding is quite time consuming.
        Thus, sometimes if the point has very high cosine similarity with text query, we might opt not to run visual grounding again.
        This function evaluates the cosine similarity.
        """
        if isinstance(point, np.ndarray):
            point = torch.from_numpy(point)
        points, _, _, _ = self.semantic_memory.get_pointcloud()
        distances = torch.linalg.norm(point - points.detach().cpu(), dim=-1)
        if torch.min(distances) > distance_threshold:
            print("Points are so far from other points!")
            return False
        alignments = self.find_alignment_over_model(text).detach().cpu()[0]
        if (
            torch.max(alignments[distances <= distance_threshold])
            < similarity_threshold
        ):
            print("Points close the the point are not similar to the text!")
        return (
            torch.max(alignments[distances < distance_threshold])
            >= similarity_threshold
        )

    def process_rgbd_images(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        pose: np.ndarray,
    ):
        """
        Process rgbd images for Dynamem
        """
        # Log input data
        if not os.path.exists(self.log):
            os.mkdir(self.log)
        self.obs_count += 1

        cv2.imwrite(
            self.log + "/rgb" + str(self.obs_count) + ".jpg", rgb[:, :, [2, 1, 0]]
        )
        np.save(self.log + "/rgb" + str(self.obs_count) + ".npy", rgb)
        np.save(self.log + "/depth" + str(self.obs_count) + ".npy", depth)
        np.save(self.log + "/intrinsics" + str(self.obs_count) + ".npy", intrinsics)
        np.save(self.log + "/pose" + str(self.obs_count) + ".npy", pose)

        self.observations.append(
            Frame(
                pose,
                intrinsics,
                rgb,
                depth,
            )
        )

        # Process data: reshaping images, computing xyz coordinate, depth filtering
        rgb, depth = torch.Tensor(rgb), torch.Tensor(depth)
        rgb = rgb.permute(2, 0, 1).to(torch.uint8)

        if self.image_shape is not None:
            h, w = self.image_shape
            h_image, w_image = depth.shape
            depth = F.interpolate(
                depth.unsqueeze(0).unsqueeze(0),
                size=self.image_shape,
                mode="bilinear",
                align_corners=False,
            ).squeeze()
            intrinsics = np.copy(intrinsics)
            intrinsics[0, 0] *= w / w_image
            intrinsics[1, 1] *= h / h_image
            intrinsics[0, 2] *= w / w_image
            intrinsics[1, 2] *= h / h_image

        height, width = depth.squeeze().shape
        camera = Camera.from_K(np.array(intrinsics), width=width, height=height)
        camera_xyz = camera.depth_to_xyz(np.array(depth))
        world_xyz = torch.Tensor(camera_xyz_to_global_xyz(camera_xyz, np.array(pose)))

        median_depth = torch.from_numpy(median_filter(depth, size=5))
        median_filter_error = (depth - median_depth).abs()
        valid_depth = torch.logical_and(depth < self.max_depth, depth > self.min_depth)
        valid_depth = valid_depth & (median_filter_error < 0.01).bool()
        mask = ~valid_depth

        # Update semantic memory
        self.semantic_memory.clear_points(
            depth,
            torch.from_numpy(intrinsics),
            torch.from_numpy(pose),
            min_samples_clear=10,
        )

        with torch.no_grad():
            # Image.fromarray(rgb.permute(1, 2, 0).numpy()).save("test.jpg")
            rgb, features = self.encoder.run_mask_siglip(
                rgb, self.image_shape
            )  # type:ignore
            rgb, features = rgb.squeeze(), features.squeeze()

        valid_xyz = world_xyz[~mask]
        features = features[~mask]
        valid_rgb = rgb.permute(1, 2, 0)[~mask]
        if len(valid_xyz) != 0:
            self.add_to_semantic_memory(valid_xyz, features, valid_rgb)

    def add_to_semantic_memory(
        self,
        valid_xyz: Optional[torch.Tensor],
        feature: Optional[torch.Tensor],
        valid_rgb: Optional[torch.Tensor],
        weights: Optional[torch.Tensor] = None,
        threshold: float = 0.95,
    ):
        """
        Add pixel points into the semantic memory
        """
        # Adding all points to voxelizedPointCloud is useless and expensive, we should exclude threshold of all points
        selected_indices = torch.randperm(len(valid_xyz))[
            : int((1 - threshold) * len(valid_xyz))
        ]
        if len(selected_indices) == 0:
            return
        if valid_xyz is not None:
            valid_xyz = valid_xyz[selected_indices]
        if feature is not None:
            feature = feature[selected_indices]
        if valid_rgb is not None:
            valid_rgb = valid_rgb[selected_indices]
        if weights is not None:
            weights = weights[selected_indices]

        valid_xyz = valid_xyz.to(self.device)
        if feature is not None:
            feature = feature.to(self.device)
        if valid_rgb is not None:
            valid_rgb = valid_rgb.to(self.device)
        if weights is not None:
            weights = weights.to(self.device)
        self.semantic_memory.add(
            points=valid_xyz,
            features=feature,
            rgb=valid_rgb,
            weights=weights,
            obs_count=self.obs_count,
        )

    def localize_text(self, text, debug=True, return_debug=False):
        if self.mllm:
            try:
                return self.localize_with_mllm(text, debug=debug, return_debug=return_debug)
            except Exception as e:
                print(f"Error: {e}")
                import time
                time.sleep(15)
                if not debug:
                    return None
                elif not return_debug:
                    return None, "Error: " + str(e)
                else:
                    return None, "Error: " + str(e), None, None
        else:
            return self.localize_with_feature_similarity(
                text, debug=debug, return_debug=return_debug
            )

    def find_all_images(
        self,
        text: str,
        min_similarity_threshold: Optional[float] = None,
        min_point_num: int = 100,
        max_img_num: Optional[int] = 3,
    ):
        """
        Select all images with high pixel similarity with text (by identifying whether points in this image are relevant objects)

        Args:
            min_similarity_threshold: Make sure every point with similarity greater than this value would be considered as the relevant objects
            min_point_num: Make sure we select at least these many points as relevant images.
            max_img_num: The maximum number of images we want to identify as relevant objects.
        """
        points, _, _, _ = self.semantic_memory.get_pointcloud()
        points = points.cpu()
        alignments = self.find_alignment_over_model(text).cpu().squeeze()
        obs_counts = self.semantic_memory._obs_counts.cpu()

        turning_point = (
            min(
                min_similarity_threshold,
                alignments[torch.argsort(alignments)[-min_point_num]],
            )
            if min_similarity_threshold is not None
            else alignments[torch.argsort(alignments)[-min_point_num]]
        )
        mask = alignments >= turning_point
        obs_counts = obs_counts[mask]
        alignments = alignments[mask]
        points = points[mask]

        unique_obs_counts, inverse_indices = torch.unique(
            obs_counts, return_inverse=True
        )

        points_with_max_alignment = torch.zeros(
            (len(unique_obs_counts), points.size(1))
        )
        max_alignments = torch.zeros(len(unique_obs_counts))

        for i in range(len(unique_obs_counts)):
            # Get indices of elements belonging to the current cluster
            indices_in_cluster = (inverse_indices == i).nonzero(as_tuple=True)[0]
            if len(indices_in_cluster) <= 2:
                continue

            # Extract the alignments and points for the current cluster
            cluster_alignments = alignments[indices_in_cluster].squeeze()
            cluster_points = points[indices_in_cluster]

            # Find the point with the highest alignment in the cluster
            max_alignment_idx_in_cluster = cluster_alignments.argmax()
            point_with_max_alignment = cluster_points[max_alignment_idx_in_cluster]

            # Store the result
            points_with_max_alignment[i] = point_with_max_alignment
            max_alignments[i] = cluster_alignments.max()

        if max_img_num is not None:
            top_k = min(max_img_num, len(max_alignments))
        else:
            top_k = len(max_alignments)
        top_alignments, top_indices = torch.topk(
            max_alignments, k=top_k, dim=0, largest=True, sorted=True
        )
        top_points = points_with_max_alignment[top_indices]
        top_obs_counts = unique_obs_counts[top_indices]

        sorted_obs_counts, sorted_indices = torch.sort(top_obs_counts, descending=False)
        sorted_points = top_points[sorted_indices]
        top_alignments = top_alignments[sorted_indices]

        return sorted_obs_counts, sorted_points, top_alignments

    def llm_locator(self, image_ids: Union[torch.Tensor, np.ndarray, list], text: str):
        """
        Prompting the mLLM to select the images containing objects of interest.

        Input:
            image_ids: a series of images you want to send to mLLM
            text: text query

        Return
        """
        user_messages = []
        for obs_id in image_ids:
            obs_id = int(obs_id) - 1
            rgb = self.observations[obs_id].rgb
            if isinstance(rgb, torch.Tensor):
                rgb = rgb.numpy()
            rgb = np.copy(rgb)
            # rgb = np.copy(self.observations[obs_id].rgb.numpy())
            depth = self.observations[obs_id].depth
            rgb[depth > 2.5] = [0, 0, 0]
            image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
            user_messages.append(image)
        user_messages.append("The object you need to find is " + text)

        import time
        start_time = time.time()
        response = self.gpt_client(user_messages)
        end_time = time.time()
        print(f"Time taken: {end_time - start_time} seconds")
        return self.parse_localization_response(response)

    def parse_localization_response(self, response: str):
        """
        Parse the output of GPT4o to extract the selected image's id
        """
        try:
            # Use regex to locate the 'Images:' section, allowing for varying whitespace and line breaks
            images_section_match = re.search(
                r"Images:\s*([\s\S]+)", response, re.IGNORECASE
            )
            if not images_section_match:
                raise ValueError("The 'Images:' section is missing.")

            # Extract the content after 'Images:'
            images_content = images_section_match.group(1).strip()

            # Check if the content is 'None' (case-insensitive)
            if images_content.lower() == "none":
                return None

            # Use regex to find all numbers, regardless of separators like commas, periods, or spaces
            numbers = re.findall(r"\d+", images_content)

            if not numbers:
                raise ValueError("No numbers found in the 'Images:' section.")

            # Convert all found numbers to integers
            numbers = [int(num) for num in numbers]

            # Return all numbers as a list if multiple numbers are found
            if len(numbers) > 0:
                return numbers[-1]
            else:
                return None

        except Exception as e:
            # Handle any exceptions and optionally log the error message
            print(f"Error: {e}")
            return None

    def localize_with_mllm(self, text: str, debug=True, return_debug=False):
        points, _, _, _ = self.semantic_memory.get_pointcloud()
        alignments = self.find_alignment_over_model(text).cpu()
        point = points[alignments.argmax(dim=-1)].detach().cpu().squeeze()
        obs_counts = self.semantic_memory._obs_counts
        image_id = obs_counts[alignments.argmax(dim=-1)].detach().cpu()
        debug_text = ""
        target_point = None

        image_ids, points, alignments = self.find_all_images(
            # text, min_similarity_threshold=0.12, max_img_num=3
            text,
            max_img_num=3,
        )
        target_id = self.llm_locator(image_ids, text)

        if target_id is None:
            debug_text += (
                "#### - Cannot verify whether this instance is the target. **😞** \n"
            )
            image_id = None
            point = None
        else:
            target_id -= 1
            target_point = points[target_id]
            image_id = image_ids[target_id]
            point = points[target_id]
            debug_text += "#### - An image is identified \n"

        if image_id is not None:
            rgb = self.observations[image_id - 1].rgb
            pose = self.observations[image_id - 1].camera_pose
            depth = self.observations[image_id - 1].depth
            K = self.observations[image_id - 1].camera_K

            res = self.detection_model.compute_obj_coord(text, torch.from_numpy(rgb), torch.from_numpy(depth), K, pose)
            if res is not None:
                target_point = res
            else:
                target_point = point

        if not debug:
            return target_point
        elif not return_debug:
            return target_point, debug_text
        else:
            return target_point, debug_text, image_id, point

    def localize_with_feature_similarity(
        self, text, debug=True, return_debug=False, similarity_threshold=0.135
    ):
        points, _, _, _ = self.semantic_memory.get_pointcloud()
        alignments = self.find_alignment_over_model(text).cpu()
        point = points[alignments.argmax(dim=-1)].detach().cpu().squeeze()
        obs_counts = self.semantic_memory._obs_counts
        obs_id = obs_counts[alignments.argmax(dim=-1)].detach().cpu()
        debug_text = ""
        target_point = None

        if obs_id <= 0 or obs_id > len(self.observations):
            res = None
        else:
            rgb = self.observations[obs_id - 1].rgb
            # print(torch.from_numpy(rgb).to(torch.uint8).cpu().numpy().shape)

            # Image.fromarray(torch.from_numpy(rgb).to(torch.uint8).cpu().numpy()).save("test1.jpg")
            pose = self.observations[obs_id - 1].camera_pose
            depth = self.observations[obs_id - 1].depth
            K = self.observations[obs_id - 1].camera_K

            rgb = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(
                self.log + "/rgb" + text + "_" + str(obs_id.item() - 1) + ".png", rgb
            )

            import time
            start_time = time.time()
            res = self.detection_model.compute_obj_coord(text, torch.from_numpy(rgb)[:, :, [2, 1, 0]], torch.from_numpy(depth), K, pose)
            end_time = time.time()
            print(f"Time taken: {end_time - start_time} seconds")

        if res is not None:
            target_point = res
            debug_text += "#### - Object is detected in observations . **😃** Directly navigate to it.\n"
        else:
            cosine_similarity_check = alignments.max().item() > similarity_threshold
            if cosine_similarity_check:
                target_point = point

                debug_text += "#### - The point has high cosine similarity. **😃** Directly navigate to it.\n"
            else:
                debug_text += (
                    "#### - Cannot verify whether this instance is the target. **😞** \n"
                )
        print("--------------------------------")
        print(debug_text)
        if not debug:
            return target_point
        elif not return_debug:
            return target_point, debug_text
        else:
            return target_point, debug_text, obs_id, point
