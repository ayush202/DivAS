import json
import orjson
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import ast
import threading
import torch
import math
import dearpygui.dearpygui as dpg
from collections import defaultdict, deque

from PIL import Image
from scipy.signal import find_peaks
from scipy import stats
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches
import argparse
import time

from enum import Enum

class RenderMode(Enum):
    RGB = 0
    DEPTH = 1
    DENSITY = 2
    SEGMENT = 3
    BINARY_MASK = 4
    OVERLAY_MASK = 5

def normalize_map(map):
    map_min = map.min()
    map_max = map.max()

    normalized = (map - map_min) / (map_max - map_min + 1e-8)

    return normalized

def normalize_map_gs(map, lower_percentile=2, upper_percentile=98):
    """
    Robust normalization that ignores floaters and skybox splats.
    """
    # Calculate robust bounds
    vmin = np.percentile(map, lower_percentile)
    vmax = np.percentile(map, upper_percentile)
    
    # Clip the map to these tight bounds
    map_clipped = np.clip(map, vmin, vmax)
    
    # Normalize based on the robust bounds
    normalized = (map_clipped - vmin) / (vmax - vmin + 1e-8)
    
    return normalized

def display_grayscale_image(grayscale_array, invert=False):
    # Normalize grayscale values to 0-1 range
    height, width = grayscale_array.shape
    normalized = normalize_map(grayscale_array)

    if invert:
        normalized = 1.0 - normalized
    
    # Convert to RGBA format (R=G=B=grayscale_value, A=1.0)
    rgba_data = np.zeros((height, width, 4), dtype=np.float32)
    rgba_data[:, :, 0] = normalized  # Red channel
    rgba_data[:, :, 1] = normalized  # Green channel  
    rgba_data[:, :, 2] = normalized  # Blue channel
    rgba_data[:, :, 3] = 1.0         # Alpha channel (fully opaque)
    
    return rgba_data

def save_rgba_image(rgba_data, filepath):
    # Ensure data is in [0, 255] uint8
    rgba_uint8 = (rgba_data * 255).clip(0, 255).astype(np.uint8)

    # Create a PIL image and save as PNG
    img = Image.fromarray(rgba_uint8, mode="RGBA")
    img.save(filepath)

def sigmoid(x):
    #return 1 / (1 + np.exp(-x))
    return np.where(x >= 0,
            1 / (1 + np.exp(-x)),
            np.exp(x) / (1 + np.exp(x)))

def set_zoom_scale(backbone, data_type):
    if backbone == '2dgs':
        return -1.3
    elif backbone == 'nerf':
        if data_type == 'llff':
            return 0.67
        else:
            return 0.47

def click_anchored_bbox_depth_weight(sam_mask, depth_median, click_depth, mask_threshold=0.5, lower_percentile=2, upper_percentile=98):
    """
    Normalize depth relative to the user's click point, within the SAM mask's                                                    
    bounding box. No new hyperparameters _ reuses existing percentile params.                                                    
                                                                                                                                
    - Pixels closer than click _ weight 1.0 (clipped)                                                                            
    - Pixels at click depth _ weight 1.0                                                                                         
    - Pixels further _ linearly penalized toward bbox far edge                                                                   
    - Background at bbox far edge _ weight ~0.0                                                                                  
                                                                                                                                
    Args:                                                                                                                        
        sam_mask:       SAM confidence mask [H, W]                                                                               
        raw_depth:      UN-normalized raw depth [H, W] (from data_list[5])                                                       
        click_depth:    Raw depth at user's click point (scalar)                                                                 
        mask_threshold: Threshold for SAM binary mask                                                                            
        lower/upper_percentile: Existing percentile params from normalize_map_gs
    """
    binary_mask = sam_mask >= mask_threshold                                                                                     
    if binary_mask.sum() == 0:   
        print(f"Early return1 from click_anchored_bbox_depth_weight")                                                                                                
        return sam_mask

    # 1. Get tight bounding box of SAM mask
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # 2. Compute far depth bound from bbox (using existing percentile param)
    bbox_depths = depth_median[rmin:rmax+1, cmin:cmax+1]
    D_far = np.percentile(depth_median, upper_percentile)

    # 3. Normalize: click_depth _ 0, D_far _ 1, closer-than-click _ clipped to 0
    denom = D_far - click_depth
    if denom < 1e-6:
        # Click is at the far edge _ no depth discrimination possible
        print(f"Early return2 from click_anchored_bbox_depth_weight")
        return sam_mask

    normalized = np.clip(np.abs(depth_median - click_depth) / denom, 0.0, 1.0)

    # 4. Same (1-depth) formula, but now properly anchored
    return normalized, sam_mask * (1.0 - normalized)

def multi_click_anchored_bbox_depth_weight(sam_mask, depth_median, click_depths, device='cpu', mask_threshold=0.5, lower_percentile=2, upper_percentile=98):
    """
    Depth-weighted SAM using either single anchor (main views) or multi-point depth range(centroid views)

    Args:
        sam_mask: [H, W] SAM confidence mask
        depth_median: [H, W] median depth map
        click_depths: scalar (single click) OR array-like of depths at prompt points
        mask_threshold: SAM binary mask threshold
        lower/upper_percentile: percentile params for D_far 
    """
    return_numpy = isinstance(sam_mask, np.ndarray)

    sam_mask     = torch.as_tensor(sam_mask, dtype=torch.float32, device=device)
    depth_median = torch.as_tensor(depth_median, dtype=torch.float32, device=device)
    click_depths = torch.as_tensor(click_depths, dtype=torch.float32, device=device)
    
    binary_mask = sam_mask >= mask_threshold
    if binary_mask.sum() == 0:
        print("Early return1 from click_anchored_bbox_depth_weight")  
        if return_numpy:                                                           
            return depth_median.cpu().numpy(), sam_mask.cpu().numpy()  # Return tuple consistent with normal path
        else:
            return depth_median, sam_mask
    
    # 1. Far depth bound
    D_far = torch.quantile(depth_median.flatten(), upper_percentile / 100.0)

    if click_depths.numel() == 1:
        click_depth = click_depths[0]
        denom = (D_far - click_depth)
        if denom < 1e-6:
            print("Early return2 from click_anchored_bbox_depth_weight")
            if return_numpy:                                                           
                return depth_median.cpu().numpy(), sam_mask.cpu().numpy()  # Return tuple consistent with normal path
            else:
                return depth_median, sam_mask
            
        normalized = torch.clamp((depth_median - click_depth).abs() / denom, 0.0, 1.0)
    else:
        # Multi-click depth-band branch
        d_min = click_depths.min()
        d_max = click_depths.max()
        denom_far = (D_far - d_max)
        if denom_far < 1e-6:
            denom_far = 1.0 # avoid div-by-zero when object extends to far edge
        dist_below = torch.clamp(d_min - depth_median, min=0.0)
        dist_above = torch.clamp(depth_median - d_max, min=0.0)
        normalized = torch.clamp((dist_below + dist_above) / denom_far, 0.0, 1.0)
    
    weighted = sam_mask * (1.0 - normalized)

    if return_numpy:
        return normalized.cpu().numpy(), weighted.cpu().numpy()
    return normalized, weighted

class TimingLogger:
    """Per-component cumulative timer. Emits grep/CSV-friendly log lines."""

    # Components that measure instrumentation, not the method. Excluded from
      # every derived timing (human, click-to-feedback, pipeline, end-to-end).
    INSTRUMENTATION = ('ckptDump',)

    def __init__(self, scene_name="unknown", log_path=None, runTag=None):
        self.scene = scene_name
        self.log_path = log_path
        self.totals = {}      # component -> ms cumulative
        self.counts = {}      # component -> #events
        self._view_idx = -1   # bumped on each finalize bundle

        # Run identity, so one log file can hold many runs without ambiguity.
        self.runId = runTag or time.strftime('%Y%m%d-%H%M%S')
        self.objectId = 0

        # Wall-clock marks for the human / feedback split.
        self.tPresented = None
        self.tCommitted = None
        self.viewAtCommit = -1
        self.previewAccumMs = 0.0
        self.overheadAccumMs = 0.0
        self.clickTotals = {'posUser': 0, 'negUser': 0, 'posProj': 0, 'negProj': 0}
        self.viewCounts = {}

        self._emit(f"[RUN-BEGIN] runId={self.runId} scene={self.scene} "
                    f"ts={time.strftime('%Y-%m-%dT%H:%M:%S')} pid={os.getpid()}",
                    banner=True)

    def _emit(self, line, banner=False):
        """Single write path. Always appends, never truncates."""
        print(line, flush=True)
        if self.log_path:
            with open(self.log_path, 'a') as f:
                if banner:
                    f.write("\n" + "=" * 78 + "\n")
                f.write(line + "\n")

    
    def begin_view(self):
        self._view_idx += 1                                                                                                      
        return self._view_idx                 
                                                                                                                                
    def record(self, component, dt_ms, viewIdx=None):                                                                                          
        self.totals[component] = self.totals.get(component, 0.0) + dt_ms                                                         
        self.counts[component] = self.counts.get(component, 0) + 1
        if component == 'sam_preview':
            self.previewAccumMs += dt_ms
        v = self._view_idx if viewIdx is None else viewIdx

        self._emit(f"[TIMING] runId={self.runId} scene={self.scene} "
                     f"objectId={self.objectId} view={v} "
                     f"component={component} dt_ms={dt_ms:.3f}")

    def addOverhead(self, dtMs, component='ckptDump'):
        """
        Log instrumentation cost and hold it aside so the enclosing
        human / click-to-feedback span can subtract it.
        """
        self.overheadAccumMs += dtMs
        self.record(component, dtMs)

    def setViewCounts(self, **counts):
        """Scene-level view-budget counts, emitted with the summary."""
        self.viewCounts.update(counts)

    def markViewPresented(self):
        """Call when a view with the current 3D mask overlaid is on screen."""
        now = time.time()
        if self.tCommitted is not None:
            spanMs = (now - self.tCommitted) * 1000.0 - self.overheadAccumMs
            self.record('clickToFeedback', max(spanMs, 0.0),
                          viewIdx=self.viewAtCommit)
            self.tCommitted = None
        self.tPresented = now
        self.previewAccumMs = 0.0
        self.overheadAccumMs = 0.0

    def markViewCommitted(self, posUser=0, negUser=0, posProj=0, negProj=0,
                          tCommit=None):
          """Call the moment the user commits a view, before any SAM or fusion work."""
          now = tCommit if tCommit is not None else time.time()
          if self.tPresented is not None:
              humanMs = ((now - self.tPresented) * 1000.0 - self.previewAccumMs - self.overheadAccumMs)
              self.record('humanInteraction', max(humanMs, 0.0))
          self.tCommitted = now
          self.viewAtCommit = self._view_idx
          self.overheadAccumMs = 0.0

          for k, v in (('posUser', posUser), ('negUser', negUser),
                       ('posProj', posProj), ('negProj', negProj)):
              self.clickTotals[k] += v
          self._emit(f"[CLICKS] runId={self.runId} scene={self.scene} "
                     f"objectId={self.objectId} view={self._view_idx} "
                     f"posUser={posUser} negUser={negUser} "
                     f"posProj={posProj} negProj={negProj} "
                     f"cumPosUser={self.clickTotals['posUser']} "
                     f"cumNegUser={self.clickTotals['negUser']} "
                     f"cumPosProj={self.clickTotals['posProj']} "
                     f"cumNegProj={self.clickTotals['negProj']}")                       

    def summary(self):                                          
        n_views = self._view_idx + 1
        parts = [f"runId={self.runId}", f"scene={self.scene}", f"n_views={n_views}"]
        
        for k in sorted(self.viewCounts):                      
            parts.append(f"{k}={self.viewCounts[k]}")

        for k in sorted(self.totals):                           
            parts.append(f"sum_{k}_ms={self.totals[k]:.3f}")
            parts.append(f"mean_{k}_ms={self.totals[k]/max(1,self.counts[k]):.3f}")
            parts.append(f"count_{k}={self.counts[k]}")
        propagation = sum(self.totals.get(c, 0.0)
                        for c in ('render', 'depth_weight', 'fusion_bundle'))
        parts.append(f"sum_propagation_ms={propagation:.3f}")
        parts.append(f"sum_pipeline_ms="
                       f"{propagation + self.totals.get('voxel_to_surfel', 0.0):.3f}")

        instrumentationMs = sum(self.totals.get(c, 0.0)
                                  for c in self.INSTRUMENTATION)
        parts.append(f"sum_instrumentation_ms={instrumentationMs:.3f}")

        for k in ('posUser', 'negUser', 'posProj', 'negProj'):
              parts.append(f"total_{k}={self.clickTotals[k]}")
        line = "[TIMING-SUMMARY] " + " ".join(parts)            
        self._emit(line)
        self._emit(f"[RUN-END] runId={self.runId} scene={self.scene} "
                   f"ts={time.strftime('%Y-%m-%dT%H:%M:%S')}")
                              
        return line

class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, 
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def write_json(filepath, data):

    serialized_data = {}
    counter = 0
    for key, val in data.items():
        if counter == 8:
            break
        counter += 1
        str_key = str(key)
        serialized_data[str_key] = [
            val[0].tolist(),
            list(val[1]),
            val[2].tolist(),
            val[3].tolist(),
            val[4].tolist(),
            val[5].tolist(), #raw depth map
        ]


    with open(filepath, "w") as outfile:
        json.dump(serialized_data, outfile, cls=NumpyEncoder)

def write_npz_gs(filepath, data1, data2, dict1_prefix="segment_", dict2_prefix="centroid_", poses_full=None):
    """
    Saves segment_data_for_sam (data1) and centroid_base_view_data (data2) for GS backbone.

    GS key format: (quat_tuple, distance, center_tuple)
        where quat_tuple = (x, y, z, w) and center_tuple = (cx, cy, cz)

    data1[key] = [rgb_blended, {'pos': set(), 'neg': set()}, image_data,
                    norm_depth_map, norm_density_map, raw_depth_map]
    
    data2[key] = [rgb_blended, pts_set, image_data,
                    norm_depth_map, norm_density_map, raw_depth_map]

    poses_full: optional dict mapping key -> 4x4 w2c (np.ndarray, float32).
        When provided, full-precision per-view camera poses are persisted
        under entries 'pose_<str_key>_w2c'. Used to make the    
        cumulative_threshold ablation hermetic by replaying the *exact*
        w2c that produced the saved baseline depth.
    """
    save_dict = {}

    for key, val in data1.items():
        str_key = str(key)
        prefixed_key = f"{dict1_prefix}{str_key}"

        save_dict[f'{prefixed_key}_part0'] = val[0]  # rgb_blended image
        save_dict[f'{prefixed_key}_part2'] = val[2]  # image_data (RGBA)
        save_dict[f'{prefixed_key}_part3'] = val[3]  # norm_depth_map
        save_dict[f'{prefixed_key}_part4'] = val[4]  # norm_density_map
        save_dict[f'{prefixed_key}_part5'] = val[5]  # raw_depth_map

        # val[1] is {'pos': set(), 'neg': set()}
        labeled_pts = val[1]
        positive_pts = list(labeled_pts.get('pos', set()))
        negative_pts = list(labeled_pts.get('neg', set()))
        projected_pts = list(labeled_pts.get('proj', set()))
        projected_neg_pts = list(labeled_pts.get('proj_neg', set()))

        save_dict[f'{prefixed_key}_part1_type'] = np.array(['labeled_pts_dict'], dtype=object)
        save_dict[f'{prefixed_key}_part1_pos'] = np.array(positive_pts, dtype=object)
        save_dict[f'{prefixed_key}_part1_neg'] = np.array(negative_pts, dtype=object)
        save_dict[f'{prefixed_key}_part1_proj'] = np.array(projected_pts, dtype=object)
        save_dict[f'{prefixed_key}_part1_proj_neg'] = np.array(projected_neg_pts, dtype=object)

    for key, val in data2.items():
        str_key = str(key)
        prefixed_key = f"{dict2_prefix}{str_key}"

        save_dict[f'{prefixed_key}_part0'] = val[0]
        save_dict[f'{prefixed_key}_part1'] = val[1]  # plain set()
        save_dict[f'{prefixed_key}_part2'] = val[2]
        save_dict[f'{prefixed_key}_part3'] = val[3]
        save_dict[f'{prefixed_key}_part4'] = val[4]
        save_dict[f'{prefixed_key}_part5'] = val[5]
    
    if poses_full is not None:
        for key, w2c in poses_full.items():
            str_key = str(key)
            save_dict[f'pose_{str_key}_w2c'] = np.asarray(w2c, dtype=np.float32)

    np.savez(filepath, **save_dict)

#Plotting stuff

def save_plot(plt, name, distance):
    plt.savefig(f"./images/{name}_{round(distance,2)}.png")

def resize_img(img, width, height):

    pil_img = Image.fromarray(img)
    resized_img = pil_img.resize((width, height), Image.LANCZOS)
    img_array = np.array(resized_img)
    return img_array

def plot_to_dpg_texture(fig, width, height, texture_data):
    """Convert a matplotlib figure to a texture that can be displayed in DearPyGUI"""
    # Draw the figure to get the buffer
    fig.canvas.draw()
    
    # Get dimensions
    width1, height1 = fig.canvas.get_width_height()
    
    # Get the RGB buffer from the figure
    img_array = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    #print(f'img_array1 {img_array.shape}')
    img_array = img_array.reshape(height1, width1, 4)

    #print(f'img_array2 {img_array.shape}')
    # Flatten the array and normalize to 0-1 for DearPyGUI
    texture_data = resize_img(img_array, width, height)#img_array.flatten() / 255.0
    
    texture_data = texture_data.astype(np.float32) / 255.0

# Helper functions for scene normalization and adaptation

def compute_scene_info(depth_map, density_transformed, filepath):
    """
    Compute essential scene characteristics for normalization
    """
    scene_info = {
        # Depth statistics
        'depth_min': depth_map.min(),
        'depth_max': depth_map.max(),
        'depth_mean': depth_map.mean(),
        'depth_median': np.median(depth_map),
        'depth_percentiles': np.percentile(depth_map, [25, 40, 50, 60, 75]),
        
        # Density statistics
        'density_min': density_transformed.min(),
        'density_max': density_transformed.max(),
        'density_mean': density_transformed.mean(),
        
        # Scene dimensions (estimate from depth map)
        'scene_diagonal': estimate_scene_diagonal(filepath),
        
        # Density peaks (for bimodal function)
        'density_peaks': find_density_peaks(density_transformed)
    }
    return scene_info

def normalize_depth_to_scene(depth_map, scene_info):
    """
    Normalize depth values relative to scene dimensions
    """
    # Option 1: Min-max normalization within scene
    # normalized_depth = (depth_map - scene_info['depth_min']) / (scene_info['depth_max'] - scene_info['depth_min'])
    
    # Option 2: Normalize to scene diagonal (more robust across scenes)
    d_max = scene_info['depth_max']
    return depth_map / d_max

def determine_adaptive_threshold(depth_normalized, scene_info):
    """
    Determine adaptive depth threshold based on scene characteristics
    """
    # Option 1: Fixed threshold from original analysis (0.4)
    # return 0.4
    
    # Option 2: Use median or specific percentile
    # percentile_idx = 1 if scene_info['depth_percentiles'][1] > 0.2 else 2
    # return scene_info['depth_percentiles'][percentile_idx]
    
    # For the Trex scene, 0.4 is already optimal, so we'll keep it
    return 0.4

def normalize_camera_distance(camera_distance, scene_info):
    """
    Normalize camera distance relative to scene dimensions
    """
    # Scale camera distance by scene diagonal
    scene_characteristic_length = scene_info['scene_diagonal']
    return camera_distance / scene_characteristic_length

def estimate_scene_diagonal(filepath, diagonal):
    """
    Estimate scene diagonal from depth map
    """
    # This is a simplified estimation - in practice, you'd calculate
    # the actual diagonal of the scene's bounding box
    #depth_range = depth_map.max() - depth_map.min()
    # Assume a scene width and height proportional to depth range
    #return np.sqrt(3) * depth_range
    
    # Extract camera positions from transform matrices
    with open(filepath, 'r') as openfile:
        # Reading from json file
        transforms_json = json.load(openfile)

    camera_positions = []
    for frame in transforms_json["frames"]:
        # Extract position from last column of transform matrix
        position = [
            frame["transform_matrix"][0][3],
            frame["transform_matrix"][1][3],
            frame["transform_matrix"][2][3]
        ]
        camera_positions.append(position)
    
    # Convert to numpy array
    positions = np.array(camera_positions)
    
    # Calculate min and max coordinates
    min_coords = np.min(positions, axis=0)
    max_coords = np.max(positions, axis=0)
    
    # Calculate scene dimensions
    dimensions = max_coords - min_coords
    
    # Calculate diagonal length using Euclidean distance
    diagonal_length = np.sqrt(np.sum(dimensions**2))
    
    # Apply aabb_scale to get the final diagonal
    aabb_scale = transforms_json["aabb_scale"]
    scaled_diagonal = diagonal_length * (aabb_scale / 16)  # Typically normalized to 16
    diagonal.append(scaled_diagonal)
    print(f'diagonal {diagonal[0]}')
    
    return scaled_diagonal

def determine_adaptive_score_threshold(score, scene_info):
    """
    Determine optimal threshold for converting scores to binary mask
    """
    # Dynamic thresholding based on score distribution
    # return np.percentile(score, 60)  # Threshold at 60th percentile
    
    # For consistency with original implementation, use 0.5
    return 0.5

def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser()

        parser.add_argument('path', type=str)
        parser.add_argument('-O', action='store_true', help="equals --fp16 --cuda_ray --preload")
        parser.add_argument('--test', action='store_true', help="test mode")
        parser.add_argument('--workspace', type=str, default='workspace')
        parser.add_argument('--backbone', type=str, default='nerf', choices=['nerf', '2dgs'], help="Backend renderer to use")
        parser.add_argument('--seed', type=int, default=0)

        ### training options
        parser.add_argument('--iters', type=int, default=60000, help="training iters")
        parser.add_argument('--lr', type=float, default=1e-2, help="initial learning rate")
        parser.add_argument('--ckpt', type=str, default='latest')
        parser.add_argument('--num_rays', type=int, default=4096, help="num rays sampled per image for each training step")
        parser.add_argument('--cuda_ray', action='store_true', help="use CUDA raymarching instead of pytorch")
        parser.add_argument('--max_steps', type=int, default=1024, help="max num steps sampled per ray (only valid when using --cuda_ray)")
        parser.add_argument('--num_steps', type=int, default=512, help="num steps sampled per ray (only valid when NOT using --cuda_ray)")
        parser.add_argument('--upsample_steps', type=int, default=0, help="num steps up-sampled per ray (only valid when NOT using --cuda_ray)")
        parser.add_argument('--update_extra_interval', type=int, default=16, help="iter interval to update extra status (only valid when using --cuda_ray)")
        parser.add_argument('--max_ray_batch', type=int, default=4096, help="batch size of rays at inference to avoid OOM (only valid when NOT using --cuda_ray)")
        parser.add_argument('--patch_size', type=int, default=1, help="[experimental] render patches in training, so as to apply LPIPS loss. 1 means disabled, use [64, 32, 16] to enable")
        parser.add_argument("--freeze_nerf", action='store_true', help='freeze nerf components')
        parser.add_argument('--test_view_path', type=str, default=None, help="Path to a JSON file listing views to be excluded from training (used for validation set).")
        parser.add_argument('--contract', action='store_true', help='Enable scene contraction for unbounded scenes')
        parser.add_argument('--num_steps_list', type=int, nargs='*', default=[
                        128, 64, 32], help="num steps sampled per ray for each proposal level")
        parser.add_argument('--background', type=str, default='last_sample', choices=[
                        'white', 'random', 'last_sample'], help="training background mode")
        parser.add_argument("--log_gradients", action='store_true', help='Gradient logging')
        parser.add_argument("--exp_desc",type=str,default="Training NeRF with fp16 precision, considering InstaNGP C++ configs")

        ### network backbone options
        parser.add_argument('--fp16', action='store_true', help="use amp mixed precision training")
        parser.add_argument('--ff', action='store_true', help="use fully-fused MLP")
        parser.add_argument('--tcnn', action='store_true', help="use TCNN backend")

        ### dataset options
        parser.add_argument('--color_space', type=str, default='srgb', help="Color space, supports (linear, srgb)")
        parser.add_argument('--preload', action='store_true', help="preload all data into GPU, accelerate training but use more GPU memory")
        # (the default value is for the fox dataset)
        parser.add_argument('--bound', type=int, default=2, help="assume the scene is bounded in box[-bound, bound]^3, if > 1, will invoke adaptive ray marching.")
        parser.add_argument('--scale', type=float, default=0.33, help="scale camera location into box[-bound, bound]^3")
        parser.add_argument('--offset', type=float, nargs='*', default=[0, 0, 0], help="offset of camera location")
        parser.add_argument('--dt_gamma', type=float, default=1/128, help="dt_gamma (>=0) for adaptive ray marching. set to 0 to disable, >0 to accelerate rendering (but usually with worse quality)")
        parser.add_argument('--min_near', type=float, default=0.2, help="minimum near distance for camera")
        parser.add_argument('--downscale', type=int, default=1,help="downscale training images")
        parser.add_argument("--data_type", type=str, default='llff', choices=['mip', 'llff', '3dfront'])
        parser.add_argument('--enable_cam_center', action='store_true',
                        help="use camera center instead of sparse point center (colmap dataset only)")
        parser.add_argument('--density_thresh', type=float, default=10, help="threshold for density grid to be occupied")
        parser.add_argument('--bg_radius', type=float, default=-1, help="if positive, use a background model at sphere(bg_radius)")

        ### GUI options
        parser.add_argument('--gui', action='store_true', help="start a GUI")
        parser.add_argument('--W', type=int, default=1920, help="GUI width")
        parser.add_argument('--H', type=int, default=1080, help="GUI height")
        parser.add_argument('--radius', type=float, default=5, help="default GUI camera radius from center")
        parser.add_argument('--fovy', type=float, default=50, help="default GUI camera fovy")
        parser.add_argument('--max_spp', type=int, default=64, help="GUI rendering max sample per pixel")
        parser.add_argument('--enable_centroid', action='store_true', help="Generate Zoomed views from user prompts as centroids")
        parser.add_argument('--enable_fibonacci_sphere', action='store_true', help="Generate views based on pts on fibonacci sphere for Mip-dataset")
        #parser.add_argument('--dataset_type', type=str, default='llff', help="dataset type, supports (llff, mip)")

        ##Segmentation options
        parser.add_argument('--cumulative_weight',type=float,default=0.75, help="Accumulate weight_sum of ray during inference")
        parser.add_argument('--base_tolerance_multiplier',type=float,default=4.0, help="Accumulate base voxels, 4.0:LLFF, 0.5:MIP")
        parser.add_argument('--min_masks_for_update', type=int, default=2, help="(NeRF) minimum accumulated masks befoere calling the segmentation kernel "
                            f" GS always calls kernel after every centroid view beyond the first")

        ### experimental
        parser.add_argument('--error_map', action='store_true', help="use error map to sample rays")
        parser.add_argument('--clip_text', type=str, default='', help="text input for CLIP guidance")
        parser.add_argument('--rand_pose', type=int, default=-1, help="<0 uses no rand pose, =0 only uses rand pose, >0 sample one rand pose every $ known poses")

        return parser

class BrushStrokeManager:                                                                  
    """                                                                                    
    Tracks a single left-click prompt. Dragging the mouse does not
    create extra prompts, only the press position is used.
    """

    def __init__(self, brush_size=5):                                                      
        self.brush_size = brush_size
        self.is_drawing = False
        self.startPos = None
                                                                                            
    def start_stroke(self, x, y):
        """Remember where the button went down"""
        self.is_drawing = True
        self.startPos = (x, y)
        return True
                                                                                            
    def end_stroke(self):
        """                                                                                
        Returns (True, [startPos]) for any press/release pair,
        whether or not the mouse moved in between.
        """
        if not self.is_drawing:
            return (False, [])
        self.is_drawing = False
        return (True, [self.startPos])
                                                                                            
    def reset(self):
        self.is_drawing = False
        self.startPos = None