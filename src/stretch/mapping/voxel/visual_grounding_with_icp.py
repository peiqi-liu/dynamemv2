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
from typing import List, Optional, Union, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import median_filter, maximum_filter
from torch import Tensor

from stretch.llms import OpenaiClient
from stretch.llms.prompts import DYNAMEM_VISUAL_GROUNDING_PROMPT
from stretch.utils.image import Camera
from stretch.utils.voxel import (
    VoxelizedPointcloud,
    estimate_semantic_icp_pose,
    scatter3d,
    transform_points,
)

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

DEFAULT_SEMANTIC_MEMORY_SIZE = [60, 60]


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
        obs_min_height: float = 0.1,
        obs_max_height: float = 1.8,
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.max_depth = max_depth
        self.min_depth = min_depth

        self.obs_min_height = obs_min_height
        self.obs_max_height = obs_max_height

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
        self.observations: Optional[list] = []
        self._map3d = None
        self._3d_last_updated = -1
        self._history_soft = None
        self.semantic_memory_size = DEFAULT_SEMANTIC_MEMORY_SIZE
        self.semantic_memory_resolution = semantic_memory_resolution
        self.semantic_memory_origin = Tensor(self.semantic_memory_size + [0]) // 2
        self.last_pose_estimate = np.eye(4, dtype=np.float32)
        self.last_relative_translation = np.zeros(3, dtype=np.float32)
        self.last_relative_rotation = np.eye(3, dtype=np.float32)
        self.last_relative_yaw = 0.0
        self.last_pose_estimate_info = None
        # True: feature-guided semantic ICP. False: vanilla geometric ICP.
        self.semantic_icp_use_feature_matching = False
        self.semantic_icp_feature_similarity_threshold = 0.26
        self.semantic_icp_feature_match_topk = 3
        self.semantic_icp_depth_consistency_max_error = 0.08
        self.semantic_icp_rgb_consistency_max_error = 0.18
        self.semantic_icp_max_iteration_rotation_change_deg = 5.0
        self.semantic_icp_local_map_radius = 2.0
        self.semantic_icp_local_map_min_points = 256
        self.semantic_icp_local_map_max_points = 8192
        self.semantic_icp_min_correspondences = 20
        self.semantic_icp_nearby_init_radius_scale = 2.5
        self.semantic_icp_nearby_init_min_correspondences = 10
        self.semantic_icp_nearby_init_max_blend = 0.45
        self.semantic_icp_correspondence_distance = max(
            0.15, semantic_memory_resolution * 3
        )
        # Preview mode: estimate semantic ICP pose and print it, but keep mapping on input pose.
        self.use_semantic_icp_pose_for_mapping = False

    def _get_pose_guess(self, pose: Optional[np.ndarray]) -> np.ndarray:
        if pose is not None:
            return np.array(pose, dtype=np.float32, copy=True)
        if len(self.observations) > 0:
            return np.array(self.observations[-1].camera_pose, dtype=np.float32, copy=True)
        return np.eye(4, dtype=np.float32)

    def _estimate_pose_from_semantic_memory(
        self,
        camera_xyz: torch.Tensor,
        features: Optional[torch.Tensor],
        source_rgb: Optional[torch.Tensor],
        pose_guess: np.ndarray,
    ) -> Tuple[np.ndarray, dict]:
        default_info = {
            "success": False,
            "num_correspondences": 0,
            "mean_distance": float("inf"),
            "mean_similarity": float("-inf"),
            "reason": "semantic_icp_not_run",
        }
        if self.semantic_icp_use_feature_matching and (
            features is None or self.semantic_memory.features is None
        ):
            default_info["reason"] = "missing_features"
            return pose_guess, default_info
        if (
            self.semantic_memory.points is None
            or len(self.semantic_memory.points) == 0
            or len(camera_xyz) == 0
        ):
            return pose_guess, default_info

        estimated_pose, pose_info = estimate_semantic_icp_pose(
            source_points=camera_xyz.to(self.device),
            target_points=self.semantic_memory.points,
            source_features=(
                features.to(self.device) if features is not None else None
            ),
            target_features=self.semantic_memory.features,
            source_rgb=source_rgb.to(self.device) if source_rgb is not None else None,
            target_rgb=self.semantic_memory.rgb,
            init_pose=torch.from_numpy(pose_guess).to(self.device),
            max_source_points=256,
            feature_match_topk=self.semantic_icp_feature_match_topk,
            feature_similarity_threshold=self.semantic_icp_feature_similarity_threshold,
            rgb_consistency_max_error=self.semantic_icp_rgb_consistency_max_error,
            depth_consistency_max_error=self.semantic_icp_depth_consistency_max_error,
            use_feature_matching=self.semantic_icp_use_feature_matching,
            max_iteration_rotation_change_deg=self.semantic_icp_max_iteration_rotation_change_deg,
            nearby_init_radius_scale=self.semantic_icp_nearby_init_radius_scale,
            nearby_init_min_correspondences=self.semantic_icp_nearby_init_min_correspondences,
            nearby_init_max_blend=self.semantic_icp_nearby_init_max_blend,
            local_crop_radius=self.semantic_icp_local_map_radius,
            local_crop_min_points=self.semantic_icp_local_map_min_points,
            local_crop_max_points=self.semantic_icp_local_map_max_points,
            correspondence_distance=self.semantic_icp_correspondence_distance,
            max_iterations=16,
            min_correspondences=self.semantic_icp_min_correspondences,
        )
        if estimated_pose is None:
            return pose_guess, pose_info
        if not pose_info.get("success", False):
            return pose_guess, pose_info
        return estimated_pose.detach().cpu().numpy(), pose_info

    def _print_semantic_icp_estimate(
        self,
        obs_id: int,
        pose_seed: np.ndarray,
        pose_estimate: np.ndarray,
        pose_info: dict,
        pose_gt: Optional[np.ndarray] = None,
    ):
        pose_seed = np.array(pose_seed, copy=False)
        pose_estimate = np.array(pose_estimate, copy=False)
        trans_delta = pose_estimate[:3, 3] - pose_seed[:3, 3]
        rot_delta = pose_estimate[:3, :3] @ pose_seed[:3, :3].T
        yaw_delta_deg = np.degrees(np.arctan2(rot_delta[1, 0], rot_delta[0, 0]))
        message = (
            "[semantic_icp]"
            f" obs={obs_id}"
            f" mode={pose_info.get('feature_mode', 'semantic')}"
            f" success={pose_info.get('success', False)}"
            f" corr={pose_info.get('num_correspondences', 0)}"
            f" reason={pose_info.get('reason', 'unknown')}"
            f" dxyz=({trans_delta[0]:+.3f}, {trans_delta[1]:+.3f}, {trans_delta[2]:+.3f})"
            f" dyaw_deg={yaw_delta_deg:+.2f}"
        )
        if pose_gt is not None:
            pose_gt = np.array(pose_gt, copy=False)
            t_err = np.linalg.norm(pose_estimate[:3, 3] - pose_gt[:3, 3])
            rot_err_mat = pose_estimate[:3, :3] @ pose_gt[:3, :3].T
            cos_angle = np.clip((np.trace(rot_err_mat) - 1.0) * 0.5, -1.0, 1.0)
            r_err_deg = np.degrees(np.arccos(cos_angle))
            message += f" | gt_t_err={t_err:.3f}m gt_r_err={r_err_deg:.2f}deg"
        print(message)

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

    def get_3d_map(
        self, debug: bool = False, return_history_id: bool = False, kernel: int = 7
    ) -> Tuple[Tensor, ...]:
        """
        Get 2d map with explored area and frontiers.
        return_history_id: if True, return when each voxel was recently updated
        """

        # Is this already cached? If so we don't need to go to all this work
        if (
            self._map3d is not None
            and self._history_soft is not None
            and self.obs_count == self._3d_last_updated
        ):
            return (*self._map3d, self._history_soft)

        # Convert metric measurements to discrete
        # Gets the xyz correctly - for now everything is assumed to be within the correct distance of origin
        xyz, _, counts, _ = self.semantic_memory.get_pointcloud()
        xyz, counts = xyz.to("cpu"), counts.to("cpu")
        # print(counts)
        # if xyz is not None:
        #     counts = torch.ones(xyz.shape[0])
        obs_ids = self.semantic_memory._obs_counts
        if xyz is None:
            xyz = torch.zeros((0, 3))
            counts = torch.zeros((0))
            obs_ids = torch.zeros((0))

        xyz = xyz.to("cpu")
        xyz = ((xyz / self.semantic_memory_resolution) + self.semantic_memory_origin + 0.5).long()
        xyz[xyz[:, -1] < 0, -1] = 0

        # Crop to robot height
        min_height = int(self.obs_min_height / self.semantic_memory_resolution)
        max_height = int(self.obs_max_height / self.semantic_memory_resolution)
        # print('min_height', min_height, 'max_height', max_height)
        grid_size = self.semantic_memory_size + [max_height]
        grid_size = torch.tensor(grid_size, device="cpu")

        # Mask out obstacles only above a certain height
        obs_mask = xyz[:, -1] < max_height
        xyz = xyz[obs_mask, :]
        counts = counts[obs_mask][:, None]
        # print(counts)
        obs_ids = obs_ids[obs_mask][:, None]
        obs_ids = obs_ids.to("cpu")

        voxels = scatter3d(xyz, counts, grid_size)
        history_ids = scatter3d(xyz, obs_ids, grid_size, "max")

        history_ids = history_ids[:, :, min_height:max_height]
        history_soft = torch.max(history_ids, dim=-1).values
        history_soft = torch.from_numpy(
            maximum_filter(history_soft.float().numpy(), size=kernel)
        )

        # # Update cache
        self._map3d = (voxels)
        self._3d_last_updated = self.obs_count
        self._history_soft = history_soft
        return voxels, history_soft

    def process_rgbd_images(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        pose: Optional[np.ndarray] = None,
    ):
        """
        Process rgbd images for Dynamem
        """
        rgb_np = np.array(rgb, copy=True)
        depth_np = np.array(depth, copy=True)
        intrinsics_np = np.array(intrinsics, copy=True)
        # Keep ICP initialization independent of external/GT pose.
        pose_guess = self._get_pose_guess(None)
        # pose[:3, 3] += np.random.randn(*pose[:3, 3].shape) * 0.3
        # pose[:3, :3] += np.random.randn(*pose[:3, :3].shape) * 0.1
        # pose_guess = self._get_pose_guess(pose)

        # Process data: reshaping images, computing xyz coordinate, depth filtering
        rgb, depth = torch.Tensor(rgb_np), torch.Tensor(depth_np)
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
            intrinsics = np.copy(intrinsics_np)
            intrinsics[0, 0] *= w / w_image
            intrinsics[1, 1] *= h / h_image
            intrinsics[0, 2] *= w / w_image
            intrinsics[1, 2] *= h / h_image
        else:
            intrinsics = np.copy(intrinsics_np)

        height, width = depth.squeeze().shape
        camera = Camera.from_K(np.array(intrinsics), width=width, height=height)
        camera_xyz = camera.depth_to_xyz(np.array(depth))
        camera_xyz = torch.from_numpy(camera_xyz).float()

        median_depth = torch.from_numpy(median_filter(depth, size=5))
        median_filter_error = (depth - median_depth).abs()
        valid_depth = torch.logical_and(depth < self.max_depth, depth > self.min_depth)
        valid_depth = valid_depth & (median_filter_error < 0.01).bool()
        mask = ~valid_depth

        with torch.no_grad():
            if self.encoder is not None:
                rgb, features = self.encoder.run_mask_siglip(
                    rgb, self.image_shape
                )  # type:ignore
                rgb, features = rgb.squeeze(), features.squeeze()
            else:
                features = None
                rgb = F.interpolate(
                    rgb.unsqueeze(0),
                    size=self.image_shape,
                    mode="bilinear",
                    align_corners=False,
                ).squeeze()

        valid_camera_xyz = camera_xyz[~mask]
        valid_rgb = rgb.permute(1, 2, 0)[~mask]
        if features is not None:
            features = features[~mask]
        pose_estimate, pose_info = self._estimate_pose_from_semantic_memory(
            valid_camera_xyz,
            features,
            valid_rgb,
            pose_guess,
        )
        obs_id = self.obs_count + 1
        self._print_semantic_icp_estimate(
            obs_id=obs_id,
            pose_seed=pose_guess,
            pose_estimate=pose_estimate,
            pose_info=pose_info,
            pose_gt=pose,
        )
        self.last_pose_estimate_info = pose_info

        if len(self.observations) == 0:
            self.last_relative_translation = np.zeros(3, dtype=np.float32)
            self.last_relative_rotation = np.eye(3, dtype=np.float32)
            self.last_relative_yaw = 0.0
        else:
            rotation_delta = pose_estimate[:3, :3] @ self.last_pose_estimate[:3, :3].T
            pose_delta = pose_estimate[:3, 3] - self.last_pose_estimate[:3, 3]
            self.last_relative_rotation = rotation_delta.astype(np.float32)
            self.last_relative_yaw = float(
                np.arctan2(rotation_delta[1, 0], rotation_delta[0, 0])
            )
            self.last_relative_translation = pose_delta.astype(np.float32)
        self.last_pose_estimate = pose_estimate.astype(np.float32)

        pose_for_mapping = (
            pose_estimate if self.use_semantic_icp_pose_for_mapping else pose
        )
        pose_tensor = torch.from_numpy(pose_for_mapping).to(self.device)
        valid_xyz = transform_points(valid_camera_xyz.to(self.device), pose_tensor)

        # Log input/output poses after the semantic alignment step.
        if not os.path.exists(self.log):
            os.mkdir(self.log)
        self.obs_count += 1

        cv2.imwrite(
            self.log + "/rgb" + str(self.obs_count) + ".jpg", rgb_np[:, :, [2, 1, 0]]
        )
        np.save(self.log + "/rgb" + str(self.obs_count) + ".npy", rgb_np)
        np.save(self.log + "/depth" + str(self.obs_count) + ".npy", depth_np)
        np.save(self.log + "/intrinsics" + str(self.obs_count) + ".npy", intrinsics_np)
        np.save(self.log + "/pose" + str(self.obs_count) + ".npy", pose_for_mapping)
        np.save(self.log + "/pose_semantic_icp" + str(self.obs_count) + ".npy", pose_estimate)
        np.save(self.log + "/pose_seed" + str(self.obs_count) + ".npy", pose_guess)

        self.observations.append(
            Frame(
                pose_for_mapping,
                intrinsics_np,
                rgb_np,
                depth_np,
            )
        )

        # For preview mode we keep map updates on the provided pose stream.
        if pose is not None:
            self.semantic_memory.clear_points(
                depth,
                torch.from_numpy(intrinsics),
                torch.from_numpy(pose_for_mapping),
                min_samples_clear=10,
            )

        if len(valid_xyz) != 0:
            self.add_to_semantic_memory(valid_xyz, features, valid_rgb)
        return pose_estimate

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

    def localize(self, text: str):
        points, _, _, _ = self.semantic_memory.get_pointcloud()
        alignments = self.find_alignment_over_model(text).cpu()
        point = points[alignments.argmax(dim=-1)].detach().cpu().squeeze()
        obs_counts = self.semantic_memory._obs_counts
        image_id = obs_counts[alignments.argmax(dim=-1)].detach().cpu()
        return image_id, point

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
