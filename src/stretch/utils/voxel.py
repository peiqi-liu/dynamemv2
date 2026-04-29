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

"""
    This file contains a torch implementation and helpers of a
    "voxelized pointcloud" that stores features, centroids, and counts in a sparse voxel grid
"""
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

import stretch.utils.logger as logger

USE_TORCH_GEOMETRIC = False
if USE_TORCH_GEOMETRIC:
    try:
        from torch_geometric.nn.pool.consecutive import consecutive_cluster
        from torch_geometric.nn.pool.voxel_grid import voxel_grid
        from torch_geometric.utils import scatter
    except:
        logger.warning("torch_geometric not found, falling back to custom implementation")
        USE_TORCH_GEOMETRIC = False
if not USE_TORCH_GEOMETRIC:
    from stretch.utils.torch_geometric import consecutive_cluster, voxel_grid
    from stretch.utils.torch_scatter import scatter

from typing import Literal

import torch
from sklearn.cluster import DBSCAN
from torch import Tensor


def xyz_to_flat_index(xyz, grid_size):
    """
    Convert N x 3 tensor of XYZ coordinates to flat indices.

    Args:
    xyz (torch.Tensor): N x 3 tensor of XYZ coordinates
    grid_size (torch.Tensor or list): Size of the grid in each dimension [X, Y, Z]

    Returns:
    torch.Tensor: N tensor of flat indices
    """
    if isinstance(grid_size, list):
        grid_size = torch.tensor(grid_size)

    return xyz[:, 0] + xyz[:, 1] * grid_size[0] + xyz[:, 2] * grid_size[0] * grid_size[1]


def flat_index_to_xyz(flat_index, grid_size):
    """
    Convert flat indices to N x 3 tensor of XYZ coordinates.

    Args:
    flat_index (torch.Tensor): N tensor of flat indices
    grid_size (torch.Tensor or list): Size of the grid in each dimension [X, Y, Z]

    Returns:
    torch.Tensor: N x 3 tensor of XYZ coordinates
    """
    if isinstance(grid_size, list):
        grid_size = torch.tensor(grid_size)

    z = flat_index // (grid_size[0] * grid_size[1])
    y = (flat_index % (grid_size[0] * grid_size[1])) // grid_size[0]
    x = flat_index % grid_size[0]

    return torch.stack([x, y, z], dim=1)


def merge_features(
    idx: Tensor,
    features: Tensor,
    method: Union[str, Literal["sum", "min", "max", "mean"]] = "sum",
    grid_dimensions: Optional[List[int]] = None,
) -> Tuple[Tensor, Tensor]:
    """
    Merge features based on the given indices using the specified method.

    This function takes a tensor of indices and a tensor of features, and merges
    the features for duplicate indices according to the specified method.

    Args:
        idx (Tensor): A 1D integer tensor containing indices, possibly with duplicates.
        features (Tensor): A 2D float tensor of shape (len(idx), feature_dim) containing
                           feature vectors corresponding to each index.
        method (Literal['sum', 'min', 'max', 'mean']): The method to use for merging
                                                       features. Default is 'sum'.

    Returns:
        Tuple[Tensor, Tensor]: A tuple containing:
            - A 2D tensor of shape (num_unique_idx, feature_dim) containing the
              merged features.
            - A 1D tensor of unique indices corresponding to the merged features.

    Raises:
        ValueError: If an invalid merge method is specified or if input tensors
                    have incorrect dimensions.

    Example:
        >>> idx = torch.tensor([0, 1, 0, 2, 1])
        >>> features = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]])
        >>> unique_idx, merged_features = merge_features(idx, features, method='sum')
        >>> print(merged_features)
        tensor([[ 6.0,  8.0],
                [12.0, 14.0],
                [ 7.0,  8.0]])
        >>> print(unique_idx)
        tensor([0, 1, 2])
    """
    if idx.dim() == 2 and idx.shape[-1] == 3:
        # Convert from voxel indices
        idx = xyz_to_flat_index(idx, grid_size=grid_dimensions)
    elif idx.dim() != 1:
        raise ValueError("idx must be a 1D tensor or a N x 3 tensor; was {}".format(idx.shape))
    if features.dim() != 2 or features.size(0) != idx.size(0):
        raise ValueError("features must be a 2D tensor with shape (len(idx), feature_dim)")

    unique_idx, inverse_idx = torch.unique(idx, return_inverse=True)
    num_unique = unique_idx.size(0)
    feature_dim = features.size(1)

    if method == "sum":
        merged = torch.zeros(num_unique, feature_dim, dtype=features.dtype, device=features.device)
        merged.index_add_(0, inverse_idx, features)
    elif method == "min":
        merged = torch.full(
            (num_unique, feature_dim), float("inf"), dtype=features.dtype, device=features.device
        )
        merged = torch.min(merged.index_copy(0, inverse_idx, features), merged)
    elif method == "max":
        merged = torch.full(
            (num_unique, feature_dim), -1, dtype=features.dtype, device=features.device
        )
        merged = torch.max(merged.index_copy(0, inverse_idx, features), merged)
    elif method == "mean":
        merged = torch.zeros(num_unique, feature_dim, dtype=features.dtype, device=features.device)
        merged.index_add_(0, inverse_idx, features)
        count = torch.zeros(num_unique, dtype=torch.int, device=features.device)
        count.index_add_(0, inverse_idx, torch.ones_like(inverse_idx))
        merged /= count.unsqueeze(1)
    else:
        raise ValueError("Invalid merge method. Choose from 'sum', 'min', 'max', or 'mean'.")

    if grid_dimensions is not None:
        unique_idx = flat_index_to_xyz(unique_idx, grid_size=grid_dimensions)

    return unique_idx, merged


def project_points(points_3d, K, pose):
    if not isinstance(K, torch.Tensor):
        K = torch.Tensor(K)
    K = K.to(points_3d)
    if not isinstance(pose, torch.Tensor):
        pose = torch.Tensor(pose)
    pose = pose.to(points_3d)
    # Convert points to homogeneous coordinates
    points_3d_homogeneous = torch.hstack(
        (points_3d, torch.ones((points_3d.shape[0], 1)).to(points_3d))
    )

    # Transform points into camera coordinate system
    points_camera_homogeneous = torch.matmul(torch.linalg.inv(pose), points_3d_homogeneous.T).T
    points_camera_homogeneous = points_camera_homogeneous[:, :3]

    # Project points into image plane
    points_2d_homogeneous = torch.matmul(K, points_camera_homogeneous.T).T
    points_2d = points_2d_homogeneous[:, :2] / points_2d_homogeneous[:, 2:]

    return points_2d


def get_depth_values(points_3d, pose):
    # Convert points to homogeneous coordinates
    if not isinstance(pose, torch.Tensor):
        pose = torch.Tensor(pose)
    pose = pose.to(points_3d)
    points_3d_homogeneous = torch.hstack(
        (points_3d, torch.ones((points_3d.shape[0], 1)).to(points_3d))
    )

    # Transform points into camera coordinate system
    points_camera_homogeneous = torch.matmul(torch.linalg.inv(pose), points_3d_homogeneous.T).T

    # Extract depth values (z-coordinates)
    depth_values = points_camera_homogeneous[:, 2]

    return depth_values


def transform_points(points: Tensor, pose: Tensor) -> Tensor:
    """Apply a homogeneous transform to a point cloud."""
    if not isinstance(pose, torch.Tensor):
        pose = torch.as_tensor(pose, dtype=points.dtype, device=points.device)
    else:
        pose = pose.to(device=points.device, dtype=points.dtype)
    rotation = pose[:3, :3]
    translation = pose[:3, 3]
    return points @ rotation.T + translation


def _as_pose_tensor(
    pose: Optional[Union[np.ndarray, Tensor]],
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if pose is None:
        return torch.eye(4, device=device, dtype=dtype)
    if not isinstance(pose, torch.Tensor):
        pose = torch.as_tensor(pose, device=device, dtype=dtype)
    else:
        pose = pose.to(device=device, dtype=dtype)
    return pose


def _subsample_registration_inputs(
    points: Tensor,
    features: Optional[Tensor],
    max_points: int,
) -> Tuple[Tensor, Optional[Tensor]]:
    if len(points) <= max_points:
        return points, features
    keep = torch.randperm(len(points), device=points.device)[:max_points]
    points = points[keep]
    if features is not None:
        features = features[keep]
    return points, features


def _normalize_rgb_for_matching(rgb: Optional[Tensor]) -> Optional[Tensor]:
    if rgb is None:
        return None
    rgb = rgb.to(dtype=torch.float32)
    if rgb.numel() > 0 and rgb.max() > 1.5:
        rgb = rgb / 255.0
    return rgb.clamp(0.0, 1.0)


def _chunked_feature_topk(
    source_features: Tensor,
    target_features: Tensor,
    topk: int,
    chunk_size: int = 2048,
) -> Tuple[Tensor, Tensor]:
    """Top-k cosine matches without materializing the full similarity matrix."""
    topk = min(topk, target_features.shape[0])
    best_scores = None
    best_indices = None
    start = 0
    for target_chunk in target_features.split(chunk_size, dim=0):
        scores = source_features @ target_chunk.T
        chunk_topk = min(topk, target_chunk.shape[0])
        chunk_scores, chunk_indices = scores.topk(chunk_topk, dim=1)
        chunk_indices = chunk_indices + start
        if best_scores is None:
            best_scores = chunk_scores
            best_indices = chunk_indices
        else:
            merged_scores = torch.cat((best_scores, chunk_scores), dim=1)
            merged_indices = torch.cat((best_indices, chunk_indices), dim=1)
            best_scores, keep = merged_scores.topk(topk, dim=1)
            best_indices = merged_indices.gather(1, keep)
        start += target_chunk.shape[0]
    return best_scores, best_indices


def _weighted_mean(vectors: Tensor, weights: Tensor) -> Tensor:
    weights = weights.clamp_min(1e-6)
    return (vectors * weights[:, None]).sum(dim=0) / weights.sum()


def _semantic_translation_seed(
    translations: Tensor,
    weights: Tensor,
    bin_size: float,
) -> Tuple[Tensor, Tensor]:
    """Cluster translation hypotheses by a coarse voxel bin and return the densest mode."""
    bins = torch.round(translations / bin_size).long()
    unique_bins, inverse = torch.unique(bins, dim=0, return_inverse=True)
    votes = torch.zeros(
        unique_bins.shape[0], device=translations.device, dtype=translations.dtype
    )
    votes.index_add_(0, inverse, weights)
    best_bin = votes.argmax()
    center = unique_bins[best_bin].to(translations.dtype) * bin_size
    inliers = torch.linalg.norm(translations - center, dim=-1) <= (1.5 * bin_size)
    if not torch.any(inliers):
        inliers = inverse == best_bin
    return _weighted_mean(translations[inliers], weights[inliers]), inliers


def _weighted_rigid_transform(
    source_points: Tensor,
    target_points: Tensor,
    weights: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Weighted Kabsch solver for the rigid transform source->target."""
    weights = weights.clamp_min(1e-6)
    weights = weights / weights.sum()
    source_mean = (source_points * weights[:, None]).sum(dim=0)
    target_mean = (target_points * weights[:, None]).sum(dim=0)

    source_centered = source_points - source_mean
    target_centered = target_points - target_mean
    cov = (source_centered * weights[:, None]).T @ target_centered
    U, _, Vt = torch.linalg.svd(cov)
    rotation = Vt.T @ U.T
    if torch.linalg.det(rotation) < 0:
        Vt[-1, :] *= -1
        rotation = Vt.T @ U.T
    translation = target_mean - rotation @ source_mean
    return rotation, translation


def _rotation_angle_radians(rotation: Tensor) -> Tensor:
    trace = torch.trace(rotation)
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.arccos(cosine)


def estimate_semantic_icp_pose(
    source_points: Tensor,
    target_points: Tensor,
    source_features: Optional[Tensor],
    target_features: Optional[Tensor],
    source_rgb: Optional[Tensor] = None,
    target_rgb: Optional[Tensor] = None,
    init_pose: Optional[Union[np.ndarray, Tensor]] = None,
    voxel_size: float = 0.05,
    max_source_points: int = 256,
    feature_match_topk: int = 8,
    feature_similarity_threshold: float = 0.14,
    rgb_consistency_max_error: float = 0.20,
    depth_consistency_max_error: float = 0.12,
    min_valid_depth: float = 0.05,
    correspondence_distance: float = 0.20,
    max_iterations: int = 8,
    min_correspondences: int = 16,
    chunk_size: int = 2048,
    use_feature_matching: bool = True,
    optimize_rotation: bool = True,
    max_iteration_rotation_change_deg: Optional[float] = None,
    nearby_init_radius_scale: float = 3.0,
    nearby_init_min_correspondences: int = 8,
    nearby_init_max_blend: float = 0.6,
    local_crop_radius: Optional[float] = None,
    local_crop_min_points: int = 128,
    local_crop_max_points: int = 8192,
) -> Tuple[Optional[Tensor], Dict[str, Union[bool, float, int, str]]]:
    """
    Estimate full SE(3) with ICP (joint rotation and translation).
    If use_feature_matching is True, correspondences are filtered by semantic features.
    If False, correspondences are purely geometric nearest neighbors (vanilla ICP).
    """
    info: Dict[str, Union[bool, float, int, str]] = {
        "success": False,
        "num_correspondences": 0,
        "mean_distance": float("inf"),
        "mean_similarity": float("-inf"),
        "reason": "uninitialized",
    }
    if (
        source_points is None
        or target_points is None
        or len(source_points) == 0
        or len(target_points) == 0
    ):
        info["reason"] = "empty_pointcloud"
        return None, info
    if use_feature_matching and (source_features is None or target_features is None):
        info["reason"] = "missing_features"
        return None, info

    device = target_points.device
    dtype = target_points.dtype
    source_points = source_points.to(device=device, dtype=dtype)
    target_points = target_points.to(device=device, dtype=dtype)
    if source_features is not None:
        source_features = source_features.to(device=device, dtype=dtype)
    if target_features is not None:
        target_features = target_features.to(device=device, dtype=dtype)
    init_pose_tensor = _as_pose_tensor(init_pose, device=device, dtype=dtype)
    if source_rgb is not None and len(source_rgb) != len(source_points):
        info["reason"] = "invalid_source_rgb_size"
        return None, info
    if target_rgb is not None and len(target_rgb) != len(target_points):
        info["reason"] = "invalid_target_rgb_size"
        return None, info
    if source_rgb is not None:
        source_rgb = _normalize_rgb_for_matching(source_rgb.to(device=device))
    if target_rgb is not None:
        target_rgb = _normalize_rgb_for_matching(target_rgb.to(device=device))

    source_mask = torch.isfinite(source_points).all(dim=-1)
    target_mask = torch.isfinite(target_points).all(dim=-1)
    if use_feature_matching:
        if source_features is None or target_features is None:
            info["reason"] = "missing_features"
            return None, info
        source_mask = source_mask & torch.isfinite(source_features).all(dim=-1)
        target_mask = target_mask & torch.isfinite(target_features).all(dim=-1)
    if source_rgb is not None:
        source_mask = source_mask & torch.isfinite(source_rgb).all(dim=-1)
    if target_rgb is not None:
        target_mask = target_mask & torch.isfinite(target_rgb).all(dim=-1)
    source_points = source_points[source_mask]
    target_points = target_points[target_mask]
    if use_feature_matching:
        source_features = source_features[source_mask]
        target_features = target_features[target_mask]
    if source_rgb is not None:
        source_rgb = source_rgb[source_mask]
    if target_rgb is not None:
        target_rgb = target_rgb[target_mask]

    if len(source_points) == 0 or len(target_points) == 0:
        info["reason"] = "invalid_points"
        return None, info

    local_crop_used = False
    local_crop_count = 0
    if (
        init_pose is not None
        and local_crop_radius is not None
        and local_crop_radius > 0.0
    ):
        local_dists = torch.linalg.norm(
            target_points - init_pose_tensor[:3, 3][None, :], dim=-1
        )
        local_mask = local_dists <= local_crop_radius
        local_crop_count = int(torch.count_nonzero(local_mask).item())
        if local_crop_count >= local_crop_min_points:
            local_indices = torch.nonzero(local_mask, as_tuple=False).squeeze(1)
            if local_crop_count > local_crop_max_points:
                local_dists_sel = local_dists[local_indices]
                keep_local = torch.argsort(local_dists_sel)[:local_crop_max_points]
                local_indices = local_indices[keep_local]
            target_points = target_points[local_indices]
            if use_feature_matching:
                target_features = target_features[local_indices]
            if target_rgb is not None:
                target_rgb = target_rgb[local_indices]
            local_crop_used = True

    if len(target_points) == 0:
        info["reason"] = "empty_target_after_crop"
        return None, info

    info["local_crop_used"] = local_crop_used
    info["local_crop_count"] = int(local_crop_count)

    if len(source_points) > max_source_points:
        keep = torch.randperm(len(source_points), device=source_points.device)[:max_source_points]
        source_points = source_points[keep]
        if use_feature_matching:
            source_features = source_features[keep]
        if source_rgb is not None:
            source_rgb = source_rgb[keep]
    if use_feature_matching:
        source_features = F.normalize(source_features, p=2, dim=-1)
        target_features = F.normalize(target_features, p=2, dim=-1)

    pose = init_pose_tensor.clone()
    init_rotation = pose[:3, :3].clone()
    init_translation = pose[:3, 3].clone()

    nearby_init_support = 0
    nearby_init_blend = 0.0
    seed_support = 0
    min_translation_delta = max(voxel_size * 0.05, 1e-4)
    min_rotation_delta = 1e-3
    max_iter_rot_rad = None
    if max_iteration_rotation_change_deg is not None:
        max_iter_rot_rad = np.deg2rad(max_iteration_rotation_change_deg)
    iteration_rotation_limited = 0

    if use_feature_matching:
        info["feature_mode"] = "semantic"
        match_scores, match_indices = _chunked_feature_topk(
            source_features, target_features, topk=feature_match_topk, chunk_size=chunk_size
        )
        candidate_targets = target_points[match_indices]
        rotated_source = source_points @ pose[:3, :3].T
        translation_hypotheses = candidate_targets - rotated_source[:, None, :]
        valid_hypotheses = match_scores >= feature_similarity_threshold
        if source_rgb is not None and target_rgb is not None:
            candidate_target_rgb = target_rgb[match_indices]
            rgb_error = torch.linalg.norm(
                source_rgb[:, None, :] - candidate_target_rgb,
                dim=-1,
            )
            valid_hypotheses = valid_hypotheses & (rgb_error <= rgb_consistency_max_error)
        if init_pose is not None:
            candidate_targets_in_init_camera = transform_points(
                candidate_targets.reshape(-1, 3),
                torch.linalg.inv(init_pose_tensor),
            ).reshape_as(candidate_targets)
            source_depth = source_points[:, None, 2]
            target_depth = candidate_targets_in_init_camera[..., 2]
            depth_error = (target_depth - source_depth).abs()
            valid_hypotheses = valid_hypotheses & (
                (source_depth > min_valid_depth)
                & (target_depth > min_valid_depth)
                & (depth_error <= depth_consistency_max_error)
            )
        if not torch.any(valid_hypotheses):
            info["reason"] = "all_hypotheses_rejected"
            return pose, info

        flat_translations = translation_hypotheses[valid_hypotheses]
        flat_scores = match_scores[valid_hypotheses].clamp_min(1e-3)
        seed_translation, seed_inliers = _semantic_translation_seed(
            flat_translations,
            flat_scores,
            bin_size=max(voxel_size, correspondence_distance * 0.5),
        )
        pose[:3, 3] = seed_translation
        seed_support = int(torch.count_nonzero(seed_inliers).item())
        if init_pose is not None:
            nearby_radius = max(
                correspondence_distance * nearby_init_radius_scale,
                voxel_size * 4.0,
            )
            nearby_init = (
                torch.linalg.norm(flat_translations - init_translation, dim=-1) <= nearby_radius
            )
            nearby_init_support = int(torch.count_nonzero(nearby_init).item())
            required_nearby = min(
                max(nearby_init_min_correspondences, max(4, min_correspondences // 2)),
                len(flat_translations),
            )
            if nearby_init_support >= required_nearby and nearby_init_support > 0:
                nearby_translation = _weighted_mean(
                    flat_translations[nearby_init], flat_scores[nearby_init]
                )
                support_ratio = nearby_init_support / max(1, len(flat_translations))
                nearby_init_blend = min(nearby_init_max_blend, support_ratio)
                pose[:3, 3] = (
                    (1.0 - nearby_init_blend) * seed_translation
                    + nearby_init_blend * nearby_translation
                )

        row_ids = torch.arange(source_points.shape[0], device=device)
        for iteration in range(max_iterations):
            transformed_source = transform_points(source_points, pose)
            dists = torch.linalg.norm(candidate_targets - transformed_source[:, None, :], dim=-1)
            valid_matches = torch.ones_like(match_scores, dtype=torch.bool)
            if source_rgb is not None and target_rgb is not None:
                valid_matches = valid_matches & (rgb_error <= rgb_consistency_max_error)
            candidate_targets_in_camera = transform_points(
                candidate_targets.reshape(-1, 3),
                torch.linalg.inv(pose),
            ).reshape_as(candidate_targets)
            source_depth = source_points[:, None, 2]
            target_depth = candidate_targets_in_camera[..., 2]
            depth_error = (target_depth - source_depth).abs()
            valid_matches = valid_matches & (
                (source_depth > min_valid_depth)
                & (target_depth > min_valid_depth)
                & (depth_error <= depth_consistency_max_error)
            )
            valid_matches = valid_matches & (match_scores >= feature_similarity_threshold)
            scores = dists / max(correspondence_distance, 1e-6) - match_scores
            scores = scores.masked_fill(~valid_matches, float("inf"))
            best_idx = scores.argmin(dim=1)
            best_targets = candidate_targets[row_ids, best_idx]
            best_dists = dists[row_ids, best_idx]
            best_sims = match_scores[row_ids, best_idx]
            row_has_valid = valid_matches.any(dim=1)

            current_distance = correspondence_distance * (
                1.5 - 0.5 * iteration / max(1, max_iterations - 1)
            )
            inliers = (
                row_has_valid
                & (best_sims >= feature_similarity_threshold)
                & (best_dists <= current_distance)
                & torch.isfinite(best_dists)
            )
            if torch.count_nonzero(inliers) < min_correspondences:
                break

            src_corr = source_points[inliers]
            tgt_corr = best_targets[inliers]
            weights = best_sims[inliers].clamp_min(1e-3)
            residuals = best_dists[inliers]
            trim_threshold = max(
                correspondence_distance,
                torch.quantile(residuals, 0.75).item() if len(residuals) > 1 else 0.0,
            )
            trimmed = residuals <= trim_threshold
            if torch.count_nonzero(trimmed) >= min_correspondences:
                src_corr = src_corr[trimmed]
                tgt_corr = tgt_corr[trimmed]
                weights = weights[trimmed]

            if optimize_rotation:
                proposed_rotation, proposed_translation = _weighted_rigid_transform(
                    source_points=src_corr,
                    target_points=tgt_corr,
                    weights=weights,
                )
                proposed_delta_rotation = _rotation_angle_radians(
                    proposed_rotation @ pose[:3, :3].T
                )
                # if (
                #     max_iter_rot_rad is not None
                #     and proposed_delta_rotation.item() > max_iter_rot_rad
                # ):
                #     iteration_rotation_limited += 1
                #     new_rotation = pose[:3, :3]
                #     rotated_src = src_corr @ new_rotation.T
                #     offsets = tgt_corr - rotated_src
                #     new_translation = _weighted_mean(offsets, weights)
                #     delta_rotation = torch.zeros((), device=pose.device, dtype=pose.dtype)
                # else:
                #     new_rotation = proposed_rotation
                #     new_translation = proposed_translation
                #     delta_rotation = proposed_delta_rotation
                new_rotation = proposed_rotation
                new_translation = proposed_translation
                delta_rotation = proposed_delta_rotation
            else:
                new_rotation = pose[:3, :3]
                rotated_src = src_corr @ new_rotation.T
                offsets = tgt_corr - rotated_src
                new_translation = _weighted_mean(offsets, weights)
                delta_rotation = torch.zeros((), device=pose.device, dtype=pose.dtype)
            delta_translation = torch.linalg.norm(new_translation - pose[:3, 3])
            pose[:3, :3] = new_rotation
            pose[:3, 3] = new_translation
            if (
                delta_rotation <= min_rotation_delta
                and delta_translation <= min_translation_delta
            ):
                break

        transformed_source = transform_points(source_points, pose)
        dists = torch.linalg.norm(candidate_targets - transformed_source[:, None, :], dim=-1)
        valid_matches = torch.ones_like(match_scores, dtype=torch.bool)
        if source_rgb is not None and target_rgb is not None:
            valid_matches = valid_matches & (rgb_error <= rgb_consistency_max_error)
        candidate_targets_in_camera = transform_points(
            candidate_targets.reshape(-1, 3),
            torch.linalg.inv(pose),
        ).reshape_as(candidate_targets)
        source_depth = source_points[:, None, 2]
        target_depth = candidate_targets_in_camera[..., 2]
        depth_error = (target_depth - source_depth).abs()
        valid_matches = valid_matches & (
            (source_depth > min_valid_depth)
            & (target_depth > min_valid_depth)
            & (depth_error <= depth_consistency_max_error)
        )
        valid_matches = valid_matches & (match_scores >= feature_similarity_threshold)
        scores = dists / max(correspondence_distance, 1e-6) - match_scores
        scores = scores.masked_fill(~valid_matches, float("inf"))
        best_idx = scores.argmin(dim=1)
        best_dists = dists[row_ids, best_idx]
        best_sims = match_scores[row_ids, best_idx]
        row_has_valid = valid_matches.any(dim=1)
        final_inliers = (
            (best_sims >= feature_similarity_threshold)
            & (best_dists <= correspondence_distance)
            & row_has_valid
            & torch.isfinite(best_dists)
        )
    else:
        info["feature_mode"] = "geometric"
        for iteration in range(max_iterations):
            transformed_source = transform_points(source_points, pose)
            dists = torch.cdist(transformed_source, target_points)
            best_dists, best_idx = dists.min(dim=1)
            best_targets = target_points[best_idx]
            best_sims = torch.ones_like(best_dists)
            row_has_valid = torch.isfinite(best_dists)

            if source_rgb is not None and target_rgb is not None:
                matched_target_rgb = target_rgb[best_idx]
                rgb_error = torch.linalg.norm(source_rgb - matched_target_rgb, dim=-1)
                row_has_valid = row_has_valid & (rgb_error <= rgb_consistency_max_error)

            best_targets_in_camera = transform_points(best_targets, torch.linalg.inv(pose))
            source_depth = source_points[:, 2]
            target_depth = best_targets_in_camera[:, 2]
            depth_error = (target_depth - source_depth).abs()
            row_has_valid = row_has_valid & (
                (source_depth > min_valid_depth)
                & (target_depth > min_valid_depth)
                & (depth_error <= depth_consistency_max_error)
            )

            current_distance = correspondence_distance * (
                1.5 - 0.5 * iteration / max(1, max_iterations - 1)
            )
            inliers = row_has_valid & (best_dists <= current_distance) & torch.isfinite(best_dists)
            if torch.count_nonzero(inliers) < min_correspondences:
                break

            src_corr = source_points[inliers]
            tgt_corr = best_targets[inliers]
            residuals = best_dists[inliers]
            weights = (
                1.0 - residuals / max(correspondence_distance, 1e-6)
            ).clamp_min(1e-3)
            trim_threshold = max(
                correspondence_distance,
                torch.quantile(residuals, 0.75).item() if len(residuals) > 1 else 0.0,
            )
            trimmed = residuals <= trim_threshold
            if torch.count_nonzero(trimmed) >= min_correspondences:
                src_corr = src_corr[trimmed]
                tgt_corr = tgt_corr[trimmed]
                weights = weights[trimmed]

            if optimize_rotation:
                proposed_rotation, proposed_translation = _weighted_rigid_transform(
                    source_points=src_corr,
                    target_points=tgt_corr,
                    weights=weights,
                )
                proposed_delta_rotation = _rotation_angle_radians(
                    proposed_rotation @ pose[:3, :3].T
                )
                # if (
                #     max_iter_rot_rad is not None
                #     and proposed_delta_rotation.item() > max_iter_rot_rad
                # ):
                #     iteration_rotation_limited += 1
                #     new_rotation = pose[:3, :3]
                #     rotated_src = src_corr @ new_rotation.T
                #     offsets = tgt_corr - rotated_src
                #     new_translation = _weighted_mean(offsets, weights)
                #     delta_rotation = torch.zeros((), device=pose.device, dtype=pose.dtype)
                # else:
                #     new_rotation = proposed_rotation
                #     new_translation = proposed_translation
                #     delta_rotation = proposed_delta_rotation
                new_rotation = proposed_rotation
                new_translation = proposed_translation
                delta_rotation = proposed_delta_rotation
            else:
                new_rotation = pose[:3, :3]
                rotated_src = src_corr @ new_rotation.T
                offsets = tgt_corr - rotated_src
                new_translation = _weighted_mean(offsets, weights)
                delta_rotation = torch.zeros((), device=pose.device, dtype=pose.dtype)
            delta_translation = torch.linalg.norm(new_translation - pose[:3, 3])
            pose[:3, :3] = new_rotation
            pose[:3, 3] = new_translation
            if (
                delta_rotation <= min_rotation_delta
                and delta_translation <= min_translation_delta
            ):
                break

        transformed_source = transform_points(source_points, pose)
        dists = torch.cdist(transformed_source, target_points)
        best_dists, best_idx = dists.min(dim=1)
        best_targets = target_points[best_idx]
        best_sims = torch.ones_like(best_dists)
        row_has_valid = torch.isfinite(best_dists)

        if source_rgb is not None and target_rgb is not None:
            matched_target_rgb = target_rgb[best_idx]
            rgb_error = torch.linalg.norm(source_rgb - matched_target_rgb, dim=-1)
            row_has_valid = row_has_valid & (rgb_error <= rgb_consistency_max_error)

        best_targets_in_camera = transform_points(best_targets, torch.linalg.inv(pose))
        source_depth = source_points[:, 2]
        target_depth = best_targets_in_camera[:, 2]
        depth_error = (target_depth - source_depth).abs()
        row_has_valid = row_has_valid & (
            (source_depth > min_valid_depth)
            & (target_depth > min_valid_depth)
            & (depth_error <= depth_consistency_max_error)
        )
        final_inliers = (
            (best_dists <= correspondence_distance)
            & row_has_valid
            & torch.isfinite(best_dists)
        )

    info["num_correspondences"] = int(torch.count_nonzero(final_inliers).item())
    if torch.any(final_inliers):
        info["mean_distance"] = float(best_dists[final_inliers].mean().item())
        info["mean_similarity"] = float(best_sims[final_inliers].mean().item())
    else:
        info["mean_distance"] = float(best_dists.min().item())
        info["mean_similarity"] = float(best_sims.max().item())
    info["success"] = bool(info["num_correspondences"] >= min_correspondences)
    info["reason"] = "ok" if info["success"] else "insufficient_correspondences"
    info["rotation_limited_iterations"] = int(iteration_rotation_limited)
    info["seed_support"] = int(seed_support)
    info["nearby_init_support"] = int(nearby_init_support)
    info["nearby_init_blend"] = float(nearby_init_blend)
    info["rotation_delta_rad"] = float(
        _rotation_angle_radians(pose[:3, :3] @ init_rotation.T).item()
    )
    info["rotation_delta_deg"] = float(np.degrees(info["rotation_delta_rad"]))
    info["translation_delta"] = float(
        torch.linalg.norm(pose[:3, 3] - init_translation).item()
    )
    return pose, info

class VoxelizedPointcloud:
    _INTERNAL_TENSORS = [
        "_points",
        "_features",
        "_weights",
        "_rgb",
        "dim_mins",
        "dim_maxs",
        "_mins",
        "_maxs",
    ]

    _INIT_ARGS = ["voxel_size", "dim_mins", "dim_maxs", "feature_pool_method"]

    def __init__(
        self,
        voxel_size: float = 0.05,
        dim_mins: Optional[Tensor] = None,
        dim_maxs: Optional[Tensor] = None,
        feature_pool_method: str = "mean",
    ):
        """

        Args:
            voxel_size (Tensor): float, voxel size in each dim
            dim_mins (Tensor): 3, tensor of minimum coords possible in voxel grid
            dim_maxs (Tensor): 3, tensor of maximum coords possible in voxel grid
            feature_pool_method (str, optional): How to pool features within a voxel. One of 'mean', 'max', 'sum'. Defaults to 'mean'.
        """

        assert (dim_mins is None) == (dim_maxs is None)
        self.dim_mins = dim_mins
        self.dim_maxs = dim_maxs
        self.voxel_size = voxel_size
        self.feature_pool_method = feature_pool_method
        assert self.feature_pool_method in [
            "mean",
            "max",
            "sum",
        ], f"Unknown feature pool method {feature_pool_method}"

        self.reset()

    def reset(self):
        """Resets internal tensors"""
        self._points, self._features, self._weights, self._rgb = None, None, None, None
        self._obs_counts = None
        self._mins = self.dim_mins
        self._maxs = self.dim_maxs
        self.obs_count = 1

    def remove(
        self,
        bounds: Optional[np.ndarray] = None,
        point: Optional[np.ndarray] = None,
        radius: Optional[float] = None,
        min_height: Optional[float] = None,
        min_bound_z: Optional[float] = 0.0,
    ):
        """Deletes points within a certain radius of a point, or optionally within certain bounds."""

        if min_height is None:
            min_height = -np.inf

        if point is not None and radius is not None:
            # We will do a radius removal
            assert bounds is None, "Cannot do both radius and bounds removal"
            assert len(point) == 3 or len(point) == 2, "Point must be 2 or 3D"

            if len(point) == 2:
                dists = torch.norm(self._points[:, :2] - torch.tensor(point[:2]), dim=1)
            else:
                dists = torch.norm(self._points - torch.tensor(point), dim=1)
            radius_mask = dists > radius
            height_ok = self._points[:, 2] < min_height
            mask = radius_mask | height_ok
            self._points = self._points[mask]
            if self._features is not None:
                self._features = self._features[mask]
            if self._weights is not None:
                self._weights = self._weights[mask]
            self._rgb = self._rgb[mask]

        elif bounds is not None:
            # update bounds with min z threshold
            bounds[2, 0] = max(min_bound_z, bounds[2, 0])
            if not isinstance(bounds, torch.Tensor):
                _bounds = torch.tensor(bounds)
            else:
                _bounds = bounds
            assert len(_bounds.flatten()) == 6, "Bounds must be 6D"
            mask = torch.all(self._points > _bounds[:, 0], dim=1) & torch.all(
                self._points < _bounds[:, 1], dim=1
            )
            self._points = self._points[~mask]
            if self._features is not None:
                self._features = self._features[~mask]
            if self._weights is not None:
                self._weights = self._weights[~mask]
            self._rgb = self._rgb[~mask]
        else:
            raise ValueError("Must specify either bounds or both point and radius to remove points")

    def clear_points(self, depth, intrinsics, pose, depth_is_valid=None, min_samples_clear=None):
        if self._points is not None:
            xys = project_points(self._points.detach().cpu(), intrinsics, pose).int()
            xys = xys[:, [1, 0]]
            proj_depth = get_depth_values(self._points.detach().cpu(), pose)
            H, W = depth.shape

            # Some points are projected to (i, j) on image plane and i, j might be smaller than 0 or greater than image size
            # which will lead to Index Error.
            valid_xys = xys.clone()
            valid_xys[(xys[:, 0] < 0) | (xys[:, 0] >= H) | (xys[:, 1] < 0) | (xys[:, 1] >= W)] = 0
            indices = (
                (xys[:, 0] < 0)
                | (xys[:, 0] >= H)
                | (xys[:, 1] < 0)
                | (xys[:, 1] >= W)
                # the points are projected to the image frame but is blocked by some obstacles
                | (depth[valid_xys[:, 0], valid_xys[:, 1]] < (proj_depth - 0.1))
                # the points are projected to the image frame but they are behind camera
                | (depth[valid_xys[:, 0], valid_xys[:, 1]] < 0.01)
                | (proj_depth < 0.01)
                # depth is too large
                | (proj_depth > 2.5)
            )

            indices = indices.to(self._points.device)
            self._points = self._points[indices]
            if self._features is not None:
                self._features = self._features[indices]
            if self._weights is not None:
                self._weights = self._weights[indices]
            if self._rgb is not None:
                self._rgb = self._rgb[indices]
            if self._obs_counts is not None:
                self._obs_counts = self._obs_counts[indices]

            if (
                self._points is not None
                and len(self._points) > 0
                and min_samples_clear is not None
                and min_samples_clear > 0
            ):
                dbscan = DBSCAN(eps=self.voxel_size * 4, min_samples=min_samples_clear)
                cluster_vertices = torch.cat(
                    (
                        self._points.detach().cpu(),
                        self._obs_counts.detach().cpu().reshape(-1, 1) * 1000,
                    ),
                    -1,
                ).numpy()
                clusters = dbscan.fit(cluster_vertices)
                labels = clusters.labels_
                indices = labels != -1
                self._points = self._points[indices]
                if self._features is not None:
                    self._features = self._features[indices]
                if self._weights is not None:
                    self._weights = self._weights[indices]
                if self._rgb is not None:
                    self._rgb = self._rgb[indices]
                if self._obs_counts is not None:
                    self._obs_counts = self._obs_counts[indices]

    def add(
        self,
        points: Tensor,
        features: Optional[Tensor],
        rgb: Optional[Tensor],
        weights: Optional[Tensor] = None,
        min_weight_per_voxel: float = 10.0,
        obs_count: Optional[int] = None,
    ):
        """Add a feature pointcloud to the voxel grid.

        Args:
            points (Tensor): N x 3 points to add to the voxel grid
            features (Tensor): N x D features associated with each point.
                Reduction method can be set with feature_reduciton_method in init
            rgb (Tensor): N x 3 colors s associated with each point.
            weights (Optional[Tensor], optional): Weights for each point.
                Can be detection confidence, distance to camera, etc.
                Defaults to None.
        """
        if weights is None:
            weights = torch.ones_like(points[..., 0])

        if obs_count is None:
            obs_counts = torch.ones_like(weights) * self.obs_count
        else:
            obs_counts = torch.ones_like(weights) * obs_count
        self.obs_count += 1

        # Update voxel grid bounds
        # This isn't strictly necessary since the functions below can infer the bounds
        # But we might want to do this anyway to enforce that bounds are a multiple of self.voxel_size
        # And to enforce that the added points are within user-defined boundaries, if those were specified.
        pos_mins, _ = points.min(dim=0)
        pos_maxs, _ = points.max(dim=0)
        if self.dim_mins is not None:
            assert torch.all(
                self.dim_mins <= pos_mins
            ), "Got points outside of user-defined 3D bounds"
        if self.dim_maxs is not None:
            assert torch.all(
                pos_maxs <= self.dim_maxs
            ), "Got points outside of user-defined 3D bounds"

        if self._mins is None:
            self._mins, self._maxs = pos_mins, pos_maxs
            # recompute_voxels = True
        else:
            assert self._maxs is not None, "How did self._mins get set without self._maxs?"
            # recompute_voxels = torch.any(pos_mins < self._mins) or torch.any(self._maxs < pos_maxs)
            self._mins = torch.min(self._mins, pos_mins)
            self._maxs = torch.max(self._maxs, pos_maxs)

        if self._points is None:
            assert self._features is None, "How did self._points get unset while _features is set?"
            # assert self._rgbs is None, "How did self._points get unset while _rgbs is set?"
            assert self._weights is None, "How did self._points get unset while _weights is set?"
            all_points, all_features, all_weights, all_rgb = (
                points,
                features,
                weights,
                rgb,
            )
            all_obs_counts = obs_counts
        else:
            assert (self._features is None) == (features is None)
            all_points = torch.cat([self._points, points], dim=0)
            all_weights = torch.cat([self._weights, weights], dim=0)
            all_features = (
                torch.cat([self._features, features], dim=0) if (features is not None) else None
            )
            all_rgb = torch.cat([self._rgb, rgb], dim=0) if (rgb is not None) else None

            all_obs_counts = torch.cat([self._obs_counts, obs_counts], dim=0)
        # Future optimization:
        # If there are no new voxels, then we could save a bit of compute time
        # by only recomputing the voxel/cluster for the new points
        # e.g. if recompute_voxels:
        #   raise NotImplementedError
        cluster_voxel_idx, cluster_consecutive_idx, _ = voxelize(
            all_points, voxel_size=self.voxel_size, start=self._mins, end=self._maxs
        )
        (
            self._points,
            self._features,
            self._weights,
            self._rgb,
            self._obs_counts,
        ) = reduce_pointcloud(
            cluster_consecutive_idx,
            pos=all_points,
            features=all_features,
            weights=all_weights,
            rgbs=all_rgb,
            obs_counts=all_obs_counts,
            feature_reduce=self.feature_pool_method,
            min_weight_per_voxel=min_weight_per_voxel,
        )
        self._obs_counts = self._obs_counts.int()
        return

    def get_idxs(self, points: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns voxel index (long tensor) for each point in points

        Args:
            points (Tensor): N x 3

        Returns:
            cluster_voxel_idx (Tensor): The voxel grid index (long tensor) for each point in points
            cluster_consecutive_idx (Tensor): Voxel grid reindexed to be consecutive (packed)
        """
        (
            cluster_voxel_idx,
            cluster_consecutive_idx,
            _,
        ) = voxelize(points, self.voxel_size, start=self._mins, end=self._maxs)
        return cluster_voxel_idx, cluster_consecutive_idx

    def get_voxel_idx(self, points: Tensor) -> Tensor:
        """Returns voxel index (long tensor) for each point in points

        Args:
            points (Tensor): N x 3

        Returns:
            Tensor: voxel index (long tensor) for each point in points
        """
        (
            cluster_voxel_idx,
            _,
        ) = self.get_idxs(points)
        return cluster_voxel_idx

    def get_consecutive_cluster_idx(self, points: Tensor) -> Tensor:
        """Returns voxel index (long tensor) for each point in points

        Args:
            points (Tensor): N x 3

        Returns:
            Tensor: voxel index (long tensor) for each point in points
        """
        (
            _,
            cluster_consecutive_idx,
        ) = self.get_idxs(points)
        return cluster_consecutive_idx

    def get_pointcloud(self) -> Tuple[Tensor, ...]:
        """Returns pointcloud (1 point per occupied voxel)

        Returns:
            points (Tensor): N x 3
            features (Tensor): N x D
            weights (Tensor): N
        """
        return self._points, self._features, self._weights, self._rgb

    def estimate_pose_from_semantic_icp(
        self,
        source_points: Tensor,
        source_features: Optional[Tensor],
        init_pose: Optional[Union[np.ndarray, Tensor]] = None,
        **kwargs,
    ) -> Tuple[Optional[Tensor], Dict[str, Union[bool, float, int, str]]]:
        """Estimate a full SE(3) pose against the voxelized semantic map."""
        if self._points is None or len(self._points) == 0:
            return None, {
                "success": False,
                "num_correspondences": 0,
                "mean_distance": float("inf"),
                "mean_similarity": float("-inf"),
                "reason": "empty_map",
            }

        pose, info = estimate_semantic_icp_pose(
            source_points=source_points,
            target_points=self._points,
            source_features=source_features,
            target_features=self._features,
            init_pose=init_pose,
            voxel_size=self.voxel_size,
            **kwargs,
        )
        if pose is None:
            return None, info
        return pose, info

    @property
    def points(self) -> Tensor:
        return self._points

    @property
    def features(self) -> Tensor:
        return self._features

    @property
    def weights(self) -> Tensor:
        return self._weights

    @property
    def rgb(self) -> Tensor:
        return self._rgb

    @property
    def num_points(self) -> int:
        return len(self._points)

    def clone(self):
        """
        Deep copy of object. All internal tensors are cloned individually.

        Returns:
            new VoxelizedPointcloud object.
        """
        other = self.__class__(**{k: getattr(self, k) for k in self._INIT_ARGS})
        for k in self._INTERNAL_TENSORS:
            v = getattr(self, k)
            if torch.is_tensor(v):
                setattr(other, k, v.clone())
        return other

    def to(self, device: Union[str, torch.device]):
        """

        Args:
          device: Device (as str or torch.device) for the new tensor.

        Returns:
          self
        """
        other = self.clone()
        for k in self._INTERNAL_TENSORS:
            v = getattr(self, k)
            if torch.is_tensor(v):
                setattr(other, k, v.to(device))
        return other

    def cpu(self):
        return self.to("cpu")

    def cuda(self):
        return self.to("cuda")

    def detach(self):
        """
        Detach object. All internal tensors are detached individually.

        Returns:
            new VoxelizedPointcloud object.
        """
        other = self.__class__({k: getattr(self, k) for k in self._INIT_ARGS})
        for k in self._INTERNAL_TENSORS:
            v = getattr(self, k)
            if torch.is_tensor(v):
                setattr(other, k, v.detach())
        return other


def voxelize(
    pos: Tensor,
    voxel_size: float,
    batch: Optional[Tensor] = None,
    start: Optional[Union[float, Tensor]] = None,
    end: Optional[Union[float, Tensor]] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Returns voxel indices and packed (consecutive) indices for points

    Args:
        pos (Tensor): [N, 3] locations
        voxel_size (float): Size (resolution) of each voxel in the grid
        batch (Optional[Tensor], optional): Batch index of each point in pos. Defaults to None.
        start (Optional[Union[float, Tensor]], optional): Mins along each coordinate for the voxel grid.
            Defaults to None, in which case the starts are inferred from min values in pos.
        end (Optional[Union[float, Tensor]], optional):  Maxes along each coordinate for the voxel grid.
            Defaults to None, in which case the starts are inferred from max values in pos.
    Returns:
        voxel_idx (LongTensor): Idx of each point's voxel coordinate. E.g. [0, 0, 4, 3, 3, 4]
        cluster_consecutive_idx (LongTensor): Packed idx -- contiguous in cluster ID. E.g. [0, 0, 2, 1, 1, 2]
        batch_sample: See https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/nn/pool/max_pool.html
    """
    voxel_cluster = voxel_grid(pos=pos, batch=batch, size=voxel_size, start=start, end=end)
    cluster_consecutive_idx, perm = consecutive_cluster(voxel_cluster)
    batch_sample = batch[perm] if batch is not None else None
    cluster_idx = voxel_cluster
    return cluster_idx, cluster_consecutive_idx, batch_sample


def scatter_weighted_mean(
    features: Tensor,
    weights: Tensor,
    cluster: Tensor,
    weights_cluster: Tensor,
    dim: int,
) -> Tensor:
    """_summary_

    Args:
        features (Tensor): [N, D] features at each point
        weights (Optional[Tensor], optional): [N,] weights of each point. Defaults to None.
        cluster (LongTensor): [N] IDs of each point (clusters.max() should be <= N, or you'll OOM)
        weights_cluster (Tensor): [N,] aggregated weights of each cluster, used to normalize
        dim (int): Dimension along which to do the reduction -- should be 0

    Returns:
        Tensor: Agggregated features, weighted by weights and normalized by weights_cluster
    """
    assert dim == 0, "Dim != 0 not yet implemented"
    feature_cluster = scatter(features * weights[:, None], cluster, dim=dim, reduce="sum")
    feature_cluster = feature_cluster / weights_cluster[:, None]
    return feature_cluster


def reduce_pointcloud(
    voxel_cluster: Tensor,
    pos: Tensor,
    features: Tensor,
    weights: Optional[Tensor] = None,
    rgbs: Optional[Tensor] = None,
    obs_counts: Optional[Tensor] = None,
    feature_reduce: str = "mean",
    min_weight_per_voxel: float = 10.0,
) -> Tuple[Tensor, ...]:
    """Pools values within each voxel

    Args:
        voxel_cluster (LongTensor): [N] IDs of each point
        pos (Tensor): [N, 3] position of each point
        features (Tensor): [N, D] features at each point
        weights (Optional[Tensor], optional): [N,] weights of each point. Defaults to None.
        rgbs (Optional[Tensor], optional): [N, 3] colors of each point. Defaults to None.
        feature_reduce (str, optional): Feature reduction method. Defaults to 'mean'.

    Raises:
        NotImplementedError: if unknown reduction method

    Returns:
        pos_cluster (Tensor): weighted average position within each voxel
        feature_cluster (Tensor): aggregated feature of each voxel
        weights_cluster (Tensor): aggregated weights of each voxel
        rgb_cluster (Tensor): colors of each voxel
    """
    if weights is None:
        weights = torch.ones_like(pos[..., 0])
    weights_cluster = scatter(weights, voxel_cluster, dim=0, reduce="sum")

    pos_cluster = scatter_weighted_mean(pos, weights, voxel_cluster, weights_cluster, dim=0)

    valid_idx = weights_cluster >= min_weight_per_voxel

    if rgbs is not None:
        rgb_cluster = scatter_weighted_mean(rgbs, weights, voxel_cluster, weights_cluster, dim=0)
        # rgb_cluster = rgb_cluster[valid_idx]
    else:
        rgb_cluster = None

    if obs_counts is not None:
        obs_count_cluster = scatter(obs_counts, voxel_cluster, dim=0, reduce="max")
    else:
        obs_count_cluster = None

    if features is None:
        return (
            pos_cluster,
            None,
            weights_cluster,
            rgb_cluster,
            obs_count_cluster,
        )

    if feature_reduce == "mean":
        feature_cluster = scatter_weighted_mean(
            features, weights, voxel_cluster, weights_cluster, dim=0
        )
    elif feature_reduce == "max":
        feature_cluster = scatter(features, voxel_cluster, dim=0, reduce="max")
    elif feature_reduce == "sum":
        feature_cluster = scatter(features * weights[:, None], voxel_cluster, dim=0, reduce="sum")
    else:
        raise NotImplementedError(f"Unknown feature reduction method {feature_reduce}")

    return (
        pos_cluster,
        feature_cluster,
        weights_cluster,
        rgb_cluster,
        obs_count_cluster,
    )


def scatter3d(
    voxel_indices: Tensor,
    weights: Tensor,
    grid_dimensions: List[int],
    method: Optional[str] = None,
    verbose: bool = False,
) -> Tensor:
    """Scatter weights into a 3d voxel grid of the appropriate size.

    Args:
        voxel_indices (LongTensor): [N, 3] indices to scatter values to.
        weights (FloatTensor): [N] values of equal size to scatter through voxel map.
        grid_dimenstions (List[int]): sizes of the resulting voxel map, should be 3d.
        verbose (bool): Print warnings if any. Defaults to False.

    Returns:
        voxels (FloatTensor): [grid_dimensions] voxel map containing combined weights."""

    assert voxel_indices.shape[0] == weights.shape[0], "weights and indices must match"
    assert len(grid_dimensions) == 3, "this is designed to work only in 3d"
    assert voxel_indices.shape[-1] == 3, "3d points expected for indices"

    if len(voxel_indices) == 0:
        return torch.zeros(*grid_dimensions, device=weights.device)

    N, F = weights.shape
    X, Y, Z = grid_dimensions

    # Compute voxel indices for each point
    # voxel_indices = (points / voxel_size).long().clamp(min=0, max=torch.tensor(grid_size) - 1)
    voxel_indices = voxel_indices.clamp(
        min=torch.zeros(3), max=torch.tensor(grid_dimensions) - 1
    ).long()

    # Reduce according to min/max/mean or none
    if method is not None and method != "any":
        if verbose:
            logger.warning(f"Scattering {N} points into {X}x{Y}x{Z} grid, method={method}")
        merge_features(voxel_indices, weights, grid_dimensions=grid_dimensions, method=method)

    # Create empty voxel grid
    voxel_grid = torch.zeros(*grid_dimensions, F, device=weights.device)

    # Scatter features into voxel grid
    voxel_grid[voxel_indices[:, 0], voxel_indices[:, 1], voxel_indices[:, 2]] = weights.float()
    voxel_grid.squeeze_(-1)
    return voxel_grid


def drop_smallest_weight_points(
    points: Tensor,
    voxel_size: float = 0.01,
    drop_prop: float = 0.1,
    min_points_after_drop: int = 3,
):
    voxel_pcd = VoxelizedPointcloud(
        voxel_size=voxel_size,
        dim_mins=None,
        dim_maxs=None,
        feature_pool_method="mean",
    )
    voxel_pcd.add(
        points=points,
        features=None,  # instance.point_cloud_features,
        rgb=None,  # instance.point_cloud_rgb,
    )
    orig_points = points
    points = voxel_pcd._points
    weights = voxel_pcd._weights
    assert len(points) > 0, points.shape
    weights_sorted, sort_idxs = torch.sort(weights, dim=0)
    points_sorted = points[sort_idxs]
    weights_cumsum = torch.cumsum(weights_sorted, dim=0)
    above_cutoff = weights_cumsum >= (drop_prop * weights_cumsum[-1])
    cutoff_idx = int(above_cutoff.max(dim=0).indices)
    if len(points_sorted[cutoff_idx:]) < min_points_after_drop:
        return orig_points
    # print(f"Reduced {len(orig_points)} -> {len(points)} -> {above_cutoff.sum()}")
    return points_sorted[cutoff_idx:]
