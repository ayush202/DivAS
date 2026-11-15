# render_adapter.py
import torch
import numpy as np
import os
import json
import sys

from scipy.spatial.distance import pdist, squareform

from files.code_files.helper import RenderMode
from files.utils import project_to_3D, project_to_2D, calc_dissimilarity, get_look_at_point
from files.provider import nerf_matrix_to_ngp, NeRFDataset, rotmat

import time
import raymarching

# ------------------------------------------------------------------------------------------------------------------------------------                                                             
# Coordinate conversion: COLMAP (Y-down) ↔ Z-up                
# ------------------------------------------------------------------------------------------------------------------------------------                                                             
# COLMAP world: X=right, Y=down,  Z=forward                    
# Z-up   world: X=right, Y=forward, Z=up                       
#               
#   x_zup =  x_colmap         
#   y_zup =  z_colmap
#   z_zup = -y_colmap 

_R_COLMAP_TO_ZUP = np.array([[1,  0, 0],                       
                        [0,  0, 1],
                        [0, -1, 0]], dtype=np.float64)   

_T_COLMAP_TO_ZUP = np.eye(4, dtype=np.float64)
_T_COLMAP_TO_ZUP[:3, :3] = _R_COLMAP_TO_ZUP                    

_R_ZUP_TO_COLMAP = _R_COLMAP_TO_ZUP.T          # orthogonal → inverse = transpose                                                

_T_ZUP_TO_COLMAP = np.eye(4, dtype=np.float64)                 
_T_ZUP_TO_COLMAP[:3, :3] = _R_ZUP_TO_COLMAP

def compute_up_alignment_colmap(c2w_poses_colmap):
    """
    Compute scene's physical up direction and alignment rotation from training COLMAP C2W poses. Analogous to center_poses() in provider.py

    In COLMAP C2W, column 1 = camera Y (down) in world.
    Scene up = -mean(col1)

    Returns:
        scene_up: (3, ) float32 - scene up in original COLMAP frame
        R_align: (3, 3) float64 - rotation: original -> aligned (scene up = [0, -1, 0])
        T_align: (4, 4) float64 - homogeneous version
    """
    avg_cam_down = c2w_poses_colmap[:, :3, 1].mean(axis=0).astype(np.float64)
    avg_cam_down /= (np.linalg.norm(avg_cam_down) + 1e-10)

    scene_up = (-avg_cam_down).astype(np.float32)

    target_up = np.array([0.0, -1.0, 0.0])  # COLMAP "up" = -Y
    R_align = rotmat(-avg_cam_down, target_up)

    T_align = np.eye(4, dtype=np.float64)
    T_align[:3, :3] = R_align
    return scene_up, R_align, T_align
 
def generate_fibonacci_anchor_views_gs(c2w_poses_colmap, look_at_colmap, 
                                       num_views=12, pitch_margin=5.0,
                                       min_pitch_range=40.0, visualize=True):
    
    """                       
    Fibonacci anchor-view pipeline for GS (COLMAP-convention poses).

    Converts to Z-up internally so all existing fibonacci helpers                                                                
    (analyze_dataset_spherical_coverage, generate_fibonacci_sphere_adaptive,                                                     
    fibonacci_sphere_to_c2w) work unchanged.                  
                
    Args:
        c2w_poses_colmap : np.array [N, 4, 4]  – training C2W in COLMAP coords
        look_at_colmap   : np.array [3]         – scene center in COLMAP coords                                                  
        num_views        : int
        pitch_margin     : float (degrees)                     
        min_pitch_range  : float (degrees)                     
        visualize        : bool

    Returns:
        trajectory       : list[dict]  – yaw/pitch/look_at/scale  (Z-up, for scoring)
        poses_zup        : np.array [num_views, 4, 4]  – C2W in Z-up                                                             
        w2c_colmap       : np.array [num_views, 4, 4]  – W2C in COLMAP (for rendering)                                           
        coverage         : dict                                
    """
    # ---- 1. Convert to Z-up ----------------------------------------------------------------------------
    poses_zup = (_T_COLMAP_TO_ZUP @ c2w_poses_colmap.astype(np.float64)).astype(np.float32)
    look_at_zup = (_R_COLMAP_TO_ZUP @ look_at_colmap.astype(np.float64)).astype(np.float32)

    # ---- 2. Analyse spherical coverage (Z-up) ----------------------------------------
    coverage = analyze_dataset_spherical_coverage(poses_zup, look_at_zup, percentile=5)

    # ---- 3. Adaptive pitch range ----------------------------------------------------------------─
    pitch_min = max(coverage['pitch_min'] - pitch_margin, -89)   # clamp: no cameras below horizon
    pitch_max = min(coverage['pitch_max'] + pitch_margin,  89)
    print(f"[INFO] GS Fibonacci pitch range: [{pitch_min:.1f}°, {pitch_max:.1f}°]")

    pitch_span = pitch_max - pitch_min
    if pitch_span < min_pitch_range:
        print(f"[INFO] Expanding narrow pitch range ({pitch_span:.1f}°) to {min_pitch_range:.1f}°")
        mid = (pitch_min + pitch_max) / 2
        pitch_min = max(mid - min_pitch_range / 2, -89)
        pitch_max = min(mid + min_pitch_range / 2, 89)

    print(f"[INFO] GS Fibonacci pitch range: [{pitch_min:.1f}°, {pitch_max:.1f}°]")

    # ---- 4. Fibonacci directions (Z-up) ---------------------------------------------------- 
    directions = generate_fibonacci_sphere_adaptive(
        num_views=num_views,
        pitch_min=pitch_min,
        pitch_max=pitch_max,
        yaw_full_360=coverage['has_full_360']
    )
    #scale = coverage['median_distance']
    # ---- scale: data-driven, per fibonacci direction ----------------─
    fib_yaws = np.array([d[0] for d in directions], dtype=np.float32)
    fib_pitches = np.array([d[1] for d in directions], dtype=np.float32)

    radii_knn = adaptive_radii_for_directions(fib_yaws, fib_pitches,cam_dirs=coverage['cam_dirs'], cam_distances=coverage['cam_distances'],
                                          k=10, percentile=40, floor_ratio=0.5, ceil_ratio=1.0)
    
    radii_cap = shell_cap_radii(fib_yaws, fib_pitches, coverage['cam_dirs'], coverage['cam_distances'])

    radii = np.minimum(radii_knn, radii_cap).astype(np.float32)

    # ---- 5. Build trajectory, Z-up C2W and COLMAP W2C --------------------─ 
    trajectory = []
    out_poses_zup = []
    out_w2c_colmap = []

    for i, ((yaw, pitch), scale) in enumerate(zip(directions, radii)):
        trajectory.append({
            'yaw':yaw,
            'pitch':pitch,
            'look_at':look_at_zup.copy(),
            'scale':scale
        })

        c2w_zup = fibonacci_sphere_to_c2w(yaw, pitch, float(scale), look_at_zup)
        out_poses_zup.append(c2w_zup)

        # Convert Z-up C2W → COLMAP C2W → COLMAP W2C
        c2w_col = (_T_ZUP_TO_COLMAP @ c2w_zup.astype(np.float64)).astype(np.float32)
        # After world-axis remapping, camera Y (col1) points up in COLMAP (-Y) but needs to                                              
        # point down (+Y). Camera X (col0) is also inverted for the same geometric reason.                                               
        # Negating both preserves det=+1 and gives the physically correct COLMAP frame.
        c2w_col[:3,0] *= -1
        c2w_col[:3, 1] *= -1
        w2c_col = np.linalg.inv(c2w_col).astype(np.float32)
        out_w2c_colmap.append(w2c_col)

        if visualize and i < 15:
            print(f"  View {i:2d}: yaw={yaw:7.1f}°  pitch={pitch:6.1f}°  dist={scale:.3f}")
        
    print(f"\n{'='*70}")      
    print(f"GS FIBONACCI ANCHOR VIEWS GENERATED")              
    print(f"  Views: {num_views}  |  Pitch: [{pitch_min:.1f}°, {pitch_max:.1f}°]")        
    print(f"[Fibonacci] per-view radii  min={radii.min():.2f} "    
    f"median={np.median(radii):.2f} max={radii.max():.2f}  " 
    f"(global median={coverage['median_distance']:.2f})")                                       
    print(f"{'='*70}\n")

    return (trajectory,
            np.array(out_poses_zup),
            np.array(out_w2c_colmap),
            coverage)


def compute_view_informativeness(trajectory, coverage , look_at):
    """
    Score each Fibonacci view by its information content.
    Higher score = more unique/informative viewpoint.
    
    Args:
        trajectory: list of dicts from generate_fibonacci_anchor_views()
        coverage: dataset coverage dict
        look_at: scene center
    
    Returns:
        scores: np.array of informativeness scores [0, 1]
        ranked_indices: indices sorted by score (descending)
    """
    num_views = len(trajectory)

    #Compute pairwise angular distances
    directions = []
    for view in trajectory:
        yaw_rad = np.radians(view['yaw'])
        pitch_rad = np.radians(view['pitch'])

        #unit direction vector
        x = np.cos(pitch_rad) * np.sin(yaw_rad)
        y = np.cos(pitch_rad) * np.cos(yaw_rad)
        z = np.sin(pitch_rad)
        directions.append([x, y, z])

    directions = np.array(directions)
    #Pairwise cosine distances (1 - dot product)
    pairwise_dist = squareform(pdist(directions, metric='cosine'))

    #Diversity score: average distance to other views
    diversity_scores = pairwise_dist.mean(axis=1)

    #Coverae score: favor views near cardinal directions
    # (top, bottom, front, back, left, right)
    cardinal_dirs = np.array([
        [0, 1, 0],   # front (yaw= 0, pitch=0)
        [0, -1, 0],  # back
        [1, 0, 0],   # right
        [-1, 0, 0],  # left
        [0, 0, 1],   # top
        [0, 0, -1]   # bottom (if pitch allows)
    ])

    coverage_scores = np.zeros(num_views)

    for i, direction in enumerate(directions):
        # Distance to nearest cardinal direction
        distances_to_cardinal = np.linalg.norm(cardinal_dirs - direction, axis=1)
        coverage_scores[i] = 1.0 / (distances_to_cardinal.min() + 0.1)
    
    #Pitch extrema bonus: fvor views at pitch extremes
    #(top-down and bottom-up views are most informative)
    pitches = np.array([view['pitch'] for view in trajectory])
    pitch_extrema_scores = np.abs(pitches) / 90.0 # Normalize to [0, 1]

    #Combine score (weighted sum)
    scores = (
        0.4 * diversity_scores / diversity_scores.max() +
        0.3 * coverage_scores / coverage_scores.max() +
        0.3 * pitch_extrema_scores
    )

    # Rank views by score
    ranked_indices = np.argsort(scores)[::-1] #Descending order

    return scores, ranked_indices

def select_top_k_views(trajectory, k=5, coverage = None, look_at=None):
    """
    Select top k most informative views from Fibonacci sphere.

    Args:
        trajectory: list of candidate views
        k: number of views to select (3-5 recommended)
        coverage: dataset coverage dict (optional)
        look_at: scene center (optional)
    
    Returns:
        selected_views: list of k most informative view dicts
        selected_indices: indices in original trajectory

    """

    scores, ranked_indices = compute_view_informativeness(trajectory, coverage, look_at)

    #Select top k
    selected_indices = ranked_indices[:k]
    selected_views = [trajectory[i] for i in selected_indices]

    #Print recommendation
    print(f"\n{'='*70}")
    print(f"RECOMMENDED ANCHOR VIEWS (Top {k} of {len(trajectory)})")
    print(f"{'='*70}")

    for rank, idx in enumerate(selected_indices):
        view = trajectory[idx]
        print(f" {rank+1}. View {idx:2d}: yaw={view['yaw']:7.1f}°  pitch={view['pitch']:6.1f}° "
              f" score={scores[idx]:.3f}")
    
    print(f"\n  → User should annotate these {k} views")
    print(f"  → Expected clicks: {k} views × 3 centroids = {k*3} total")
    print(f"{'='*70}\n")

    return selected_views, selected_indices



def analyze_dataset_spherical_coverage(poses, look_at, percentile=5):
    """
    Analyze dataset to find actual spherical coverage (yaw/pitch)

    Args:
        poses: np.array [N, 4, 4] - camera-to-world matrices
        look_at: np.array [3] - scene center
        percentile: float - percentile for outlier rejection (5-10)
    
    Returns:
        coverage: dict with pitch/yaw bounds and statistics

    """
    cam_positions = poses[:, :3, 3]

    pitches = []
    yaws = []
    distances = []

    for cam_pos in cam_positions:
        #Vector from look_at camera
        vec = cam_pos - look_at
        distance = np.linalg.norm(vec)

        if distance < 1e-6:
            continue

        distances.append(distance)
        vec_norm = vec / distance

        #Pitch: elevation angle from XY plane
        # pitch ∈ [-90°, 90°] where 0° = horizontal
        pitch = np.degrees(np.arcsin(np.clip(vec_norm[2], -1, 1)))
        pitches.append(pitch) 

        #yaw: azimuth angle in XY plane
        # Using your convention: arctan2(x, y) → [-180°, 180°]
        yaw = np.degrees(np.arctan2(vec_norm[0], vec_norm[1]))
        yaws.append(yaw)

    pitches = np.array(pitches)
    yaws = np.array(yaws)
    distances = np.array(distances)

    #Robust bounds uisng percentils
    pitch_min = np.percentile(pitches, percentile)
    pitch_max = np.percentile(pitches, 100 - percentile)

    #For yaw, handle wrap around at ±180° boundary
    yaw_range = yaws.max() - yaws.min() 
    
    if yaw_range > 180:
        #Likely spans the ±180° boundary
        yaws_shifted = yaws.copy()
        yaws_shifted[yaws < 0] += 360
        yaw_min_shifted = yaws_shifted.min()
        yaw_max_shifted = yaws_shifted.max()
        yaw_range = yaw_max_shifted - yaw_min_shifted

        #Convert back to [-180, 180]
        yaw_min = (yaw_min_shifted - 180) if yaw_min_shifted > 180 else yaw_min_shifted
        yaw_max = (yaw_max_shifted - 180) if yaw_max_shifted > 180 else yaw_max_shifted

    else:
        yaw_min = yaws.min()
        yaw_max = yaws.max()
    
    cam_dirs = np.stack([
        np.cos(np.radians(pitches)) * np.sin(np.radians(yaws)),  #x
        np.cos(np.radians(pitches)) * np.cos(np.radians(yaws)),  #y
        np.sin(np.radians(pitches)),                             # [N, 3], akready unit
    ], axis=1)
    
    has_full_360 = yaw_range > 320 #Consider >320 as full coverage

    coverage = {
        'pitch_min': pitch_min,
        'pitch_max': pitch_max,
        'pitch_range': pitch_max - pitch_min,
        'yaw_min': yaw_min,
        'yaw_max': yaw_max,
        'yaw_range': yaw_range,
        'has_full_360': has_full_360,
        'median_distance': np.median(distances),
        'cam_dirs':     cam_dirs.astype(np.float32),   # [N, 3]  unit vectors in Z-up
        'cam_distances':  distances.astype(np.float32), # [N]
        'num_views': len(poses)
    }

    print(f"\n{'='*70}")
    print(f"DATASET COVERAGE ANALYSIS")
    print(f"{'='*70}")
    print(f"  Pitch: [{pitch_min:6.1f}°, {pitch_max:6.1f}°] (range: {pitch_max - pitch_min:5.1f}°)")
    print(f"  Yaw:   [{yaw_min:6.1f}°, {yaw_max:6.1f}°] (range: {yaw_range:5.1f}°)")
    print(f"  Full 360° coverage: {has_full_360}")
    print(f"  Median camera distance: {np.median(distances):.3f}")
    print(f"  Number of dataset views: {len(poses)}")
    print(f"{'='*70}\n")

    return coverage

def generate_fibonacci_sphere_adaptive(num_views, pitch_min=-90, pitch_max= 90, yaw_full_360 = True):
    """
    Generate Fibonacci sphere points with adaptive pitch constraints.
    Provides mathematically optimal distribution of view directions.
    
    Args:
        num_views: int - number of viewpoints to generate
        pitch_min: float - minimum pitch in degrees [-90, 90]
        pitch_max: float - maximum pitch in degrees [-90, 90]
        yaw_full_360: bool - whether yaw should cover full 360°
    
    Returns:
        directions: list of (yaw, pitch) tuples in degrees
    """

    golden_ratio = (1 + np.sqrt(5)) / 2
    directions = []

    #Convert pitch limits to theta (polar angle from +Z axis)
    #theta = 0 degree at +Z (pitch=90), theta=90 at XY plane (pitch=0)
    theta_min = np.radians(90 -pitch_max) 
    theta_max = np.radians(90 - pitch_min)

    for i in range(num_views):
        #Fibonacci sphere formula
        # i / num_views masps to normalized position on sphere

        t = ( i + 0.5) / num_views

        #Azimuth (yaw)
        phi = 2 * np.pi * i / golden_ratio
        yaw = np.degrees(phi)

        # Ensure yaw ∈ [-180, 180]
        while yaw > 180:
            yaw -= 360
        while yaw < -180:
            yaw += 360
        
        #Polar angle (related to pitch)
        # Standard Fibonacci: theta = arccos(1 - 2*t)
        # But we need to constrain to [theta_min, theta_max]
        theta = theta_min + t * (theta_max - theta_min)

        #Convert theta to pitch
        # theta=0 → pitch=90, theta=90° → pitch=0, theta=180° → pitch=-90
        pitch = 90 - np.degrees(theta)

        directions.append((yaw, pitch))

    return directions

def fibonacci_sphere_to_c2w(yaw, pitch, distance, look_at):
    """
    Convert Fibonacci sphere point to camera-to-world matrix

    Args:
        yaw: float - azimuth in degrees [-180, 180]
        pitch: float - elevation in degrees [-90, 90]
        distance: float - distance from look_at
        look_at: np.array([3]) - point camera looks at
    
    Returns:
        c2w: np.array([4, 4]) - camera-to-world matrix
    """
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)

    #Spherical to Cartesian
    # x = r * cos(pitch) * sin(yaw)
    # y = r * cos(pitch) * cos(yaw)
    # z = r * sin(pitch)
    cam_x = distance * np.cos(pitch_rad) * np.sin(yaw_rad)
    cam_y = distance * np.cos(pitch_rad) * np.cos(yaw_rad)
    cam_z = distance * np.sin(pitch_rad)

    cam_pos = look_at + np.array([cam_x, cam_y, cam_z])

    #Camera frame
    forward = look_at - cam_pos
    forward = forward / np.linalg.norm(forward)

    #World up (Z-axis)
    world_up = np.array([0, 0, 1])

    #Right vector
    right = np.cross(world_up, forward)
    right_norm = np.linalg.norm(right)

    if right_norm < 1e-6:
        #handle singularity at poles
        if abs(pitch) > 85:
            #nearly vertical view
            right = np.array([1, 0, 0] if yaw < 0 else np.array([-1, 0, 0]))
        else:
            right = np.array([1, 0, 0])
        
        right = np.cross(right, forward)
        right = right / np.linalg.norm(right)
    
    else:
        right = right / right_norm

    #Up vector
    up = np.cross(forward, right)

    #Construct matrix
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3,1] = up
    c2w[:3,2] = forward
    c2w[:3,3] = cam_pos

    return c2w

def adaptive_radii_for_directions(fib_yaws, fib_pitches, cam_dirs, cam_distances,
                                  k=10, percentile=40, floor_ratio=0.5, ceil_ratio=1.5):
    """                       
    For each fibonacci direction, return a data-driven radius based on the K nearest                                             
    training cameras by angular distance.                      

    Args:                     
        fib_yaws, fib_pitches : np.array [M]  (degrees, Z-up convention)                                                         
        cam_dirs              : np.array [N, 3] unit vectors (Z-up)                                                              
        cam_distances         : np.array [N] distances of train cams from look_at                                                
        k                     : neighbours to pool. 8-15 is a good range.                                                        
        percentile            : 50 = median, <50 = more conservative (stay inside scene)                                         
        floor_ratio/ceil_ratio: clamp each radius to [floor*med, ceil*med] to kill outliers                                      

    Returns:                  
        radii : np.array [M]  one radius per fibonacci view    
    """
    fy = np.radians(fib_yaws)
    fp = np.radians(fib_pitches)
    fib_dirs = np.stack([
        np.cos(fp) * np.sin(fy),
        np.cos(fp) * np.cos(fy),
        np.sin(fp)
    ], axis=1).astype(np.float32)           # [M, 3]

    #Cosine similarity against all train cams in a single matmul
    cos_sim = fib_dirs @ cam_dirs.T       # [M, N] both unit
    cos_sim = np.clip(cos_sim, -1.0, 1.0)

    k_eff = min(k, cam_dirs.shape[0])
    #argpartition is O(N); we only need the top-k, order within the top-k doesn't matter
    topk_idx = np.argpartition(-cos_sim, k_eff - 1, axis=1)[:, :k_eff]   #[M, k]

    neigh_dists = cam_distances[topk_idx]    #[ M, k]
    radii = np.percentile(neigh_dists, percentile, axis=1)     
    
    med = float(np.median(cam_distances))
    radii = np.clip(radii, floor_ratio * med, ceil_ratio * med)
    return radii.astype(np.float32)

def shell_cap_radii(fib_yaws, fib_pitches, cam_dirs, cam_distances, percentile=85, safety=0.9):
    """                                 
    Cap each fibonacci radius by the training ring's actual reach in that direction.
    """
    fy, fp = np.radians(fib_yaws), np.radians(fib_pitches);
    fib_dirs = np.stack([np.cos(fp)* np.sin(fy),
                         np.cos(fp)* np.cos(fy),
                         np.sin(fp)], axis=1).astype(np.float32)   # [M, 3]
    
    # cam_dirs are unit, cam_distances = |cam - look_at|.      
    #Projection of (cam - look_at) onto d = distance * cos_angle.
    proj = (fib_dirs @ cam_dirs.T) * cam_distances[None, :]    # [M, N]
    proj[proj <=0] = np.nan
    reach = np.nanpercentile(proj, percentile, axis=1)    # [M]
    return (safety * reach).astype(np.float32)

    

def generate_fibonacci_anchor_views(mip_dataset, num_views = 12, pitch_margin=5.0, min_pitch_range=40.0, visualize=True):
    """
    Complete pipeline: Generate Fibonacci sphere anchor views adapted to dataset

    Args:
        mip_dataset: dataset with .poses attribute
        num_views: int - number of anchor views (10-15 recommended)
        pitch_margin: float - extra pitch degrees beyond dataset range
        min_pitch_range: float - minimum pitch span even if dataset is narrow
        visualize: bool - print detailed view information
    
    Returns:
        trajectory: list of dicts {'yaw', 'pitch', 'look_at', 'scale'}
        poses: np.array [num_views, 4, 4] - c2w matrices
        coverage: dict - dataset statistics

    """

    #Compute scene center (look_at point)
    mip_poses = mip_dataset.poses.cpu().numpy()
    look_at  = get_look_at_point(mip_poses)

    #Analyze dataset coverage
    coverage = analyze_dataset_spherical_coverage(mip_poses, look_at, percentile=5)

    #Determine adaptive pitch range
    pitch_min_data = coverage['pitch_min']
    pitch_max_data = coverage['pitch_max']

    #Add margin
    pitch_min = max(pitch_min_data - pitch_margin, -89)
    pitch_max = min(pitch_max_data + pitch_margin, 89)

    #Ensure minimum pitch range for diversity
    pitch_span = pitch_max - pitch_min
    if pitch_span < min_pitch_range:
        print(f"[INFO] Expanding narrow pitch range ({pitch_span:.1f}°) to {min_pitch_range:.1f}°")
        pitch_center = (pitch_min + pitch_max) / 2
        pitch_min = max(pitch_center - min_pitch_range/2, -89)
        pitch_max = min(pitch_center + min_pitch_range/2, 89)

    print(f"[INFO] Fibonacci sphere pitch range: [{pitch_min:.1f}°, {pitch_max:.1f}°]")

    #generate Fibonacci sphere directions
    directions = generate_fibonacci_sphere_adaptive(
                 num_views=num_views,
                 pitch_min=pitch_min,
                 pitch_max=pitch_max,
                 yaw_full_360=coverage['has_full_360']
                    )
    #use median distane from dataset
    scale = coverage['median_distance']

    #Build trajectory and poses
    trajectory = []
    poses = []

    for i, (yaw, pitch) in enumerate(directions):
        #Store trajectory parameters
        trajectory.append({
            'yaw': yaw,
            'pitch': pitch,
            'look_at': look_at.copy(),
            'scale': scale
        })

        #Generate c2w matrix
        c2w = fibonacci_sphere_to_c2w(yaw ,pitch, scale, look_at)
        poses.append(c2w)

        if visualize and i < 15:  # Print first 15
            print(f"  View {i:2d}: yaw={yaw:7.1f}°  pitch={pitch:6.1f}°  dist={scale:.3f}")
    
    poses = np.array(poses)

    #Summary
    print(f"\n{'='*70}")
    print(f"FIBONACCI SPHERE ANCHOR VIEWS GENERATED")
    print(f"{'='*70}")
    print(f"  Number of views: {num_views}")
    print(f"  Pitch coverage: [{pitch_min:.1f}°, {pitch_max:.1f}°]")
    print(f"  View diversity: MAXIMAL (Fibonacci sphere)")
    print(f"  Efficiency vs 5×5 grid: {25/num_views:.1f}× fewer views")
    print(f"{'='*70}\n")

    return trajectory, poses, coverage

class TorchNGPRenderAdapter:
    """
    Exposes the subset of instant-ngp's Testbed interface which
    mygui.py expects, but forwards the calls to a trained torch-ngp
    Trainer object.
    """

    def __init__(self, trainer, opt):
        self.trainer   = trainer          # Trainer(...) already initialised
        self.opt       = opt              # same opt object used by trainer
        self.device    = trainer.device
        self.hyperparams = {}

        #Conditionally load parameters based on dataset type
        if self.opt.data_type in ['mip', '3dfront']:
            print(f"[INFO] {self.opt.data_type} dataset detected. Loading params from NeRfDataset")
            mip_dataset = NeRFDataset(opt, device=self.device, type='traingui')
            assert opt.contract

            print(f'[INFO] Loaded {self.opt.data_type} dataset with {len(mip_dataset.poses)} poses {len(mip_dataset.intrinsics)} intrinsics')
            print(f'[INFO] Loaded {self.opt.data_type} dataset poses {mip_dataset.poses.dtype} intrinsics {mip_dataset.intrinsics.dtype} ')

            mip_intrinsics = mip_dataset.intrinsics.cpu().numpy()

            if not mip_dataset.simple_norm:
                self.transform_center = mip_dataset.transforms['center']
                self.transform_R = mip_dataset.transforms['R']
            
            self.simple_norm = mip_dataset.simple_norm

            #get Height and Width
            self.H = mip_dataset.H
            self.W = mip_dataset.W

            #Get Average intrinsics
            #Calcuate the mena to use as a stable default for the orbit camera
            avg_intrinsics = mip_intrinsics.mean(axis=0)

            self.fl_x_norm = avg_intrinsics[0] / self.W
            self.fl_y_norm = avg_intrinsics[1] / self.H
            self.cx = avg_intrinsics[2] / self.W
            self.cy = avg_intrinsics[3] / self.H

            if opt.contract:
                opt.cuda_ray = False
                opt.fp16 = False
            
            #Load initial camera pose
            if self.opt.enable_fibonacci_sphere:
                st = time.time()
                self.setup_fibonacci_anchor_views(mip_dataset)
                end = time.time()
                print(f"[INFO] Calculated Fibonacci points in: {end - st} secs")

                self.fibonacci_view_counter = 0
                self.fibonacci_total_views = len(self.anchor_trajectory)
                self.fibonacci_top_k_views = len(self.recommended_views)

                view_count = self.ranked_indices[self.fibonacci_view_counter]

                self.yaw = self.anchor_trajectory[view_count]['yaw']
                self.pitch = self.anchor_trajectory[view_count]['pitch']
                self.look_at = self.anchor_trajectory[view_count]['look_at']
                self.scale = self.anchor_trajectory[view_count]['scale']


            elif len(mip_dataset.poses) > 0:
                mip_poses = mip_dataset.poses.cpu().numpy()
                
                first_pose = mip_poses[0]
                print("[INFO] Setting object center of attention from stored transform")
                # Use the new function to find the ideal look_at point from original poses
                st = time.time()
                if self.opt.data_type == 'mip':
                    self.look_at = get_look_at_point(mip_poses)
                else: #3dfront dataset
                    self.look_at = np.array([0.0, 0.0, 0.0], dtype=np.float32)#mip_dataset.offset

                print(f"[INFO] Calculated look_at point: {self.look_at} in {time.time() - st} secs")
                self.first_pose = first_pose

                #Find initial yaw, pitch values
                cam_pos = first_pose[:3, 3]

                init_scale = np.linalg.norm(cam_pos - self.look_at)

                # Direction from center to camera
                direction = (cam_pos - self.look_at) / init_scale

                init_yaw_rad = np.arctan2(direction[0], direction[1])
                init_pitch_rad = np.arcsin(np.clip(direction[2], -1, 1 ))

                self.yaw = np.degrees(init_yaw_rad)
                self.pitch = np.degrees(init_pitch_rad)
                self.scale = init_scale


                self.mip_scale = 1 / np.linalg.norm(mip_dataset.poses[:, :3, 3], axis=-1).max() 
                

            # === camera state ===
            self.up_dir    = np.array([0, -1, 0], dtype=np.float32)

        else:

            #Load JSON and other intrinsic parameters
            if os.path.exists(os.path.join(opt.path, 'transforms.json')):
                data_json =  json.load(open(os.path.join(opt.path, 'transforms.json')))
            elif os.path.exists(os.path.join(opt.path, 'transforms_train.json')):
                data_json =  json.load(open(os.path.join(opt.path, 'transforms_train.json')))
            else:
                raise FileNotFoundError("No transforms.json or transforms_train.json found in the specified path.")
            
            # cache image size from GUI
            self.H = int(data_json['h'])
            self.W = int(data_json['w'])

            #camera intrinsics parameters
            self.fl_x_norm = data_json['fl_x'] / self.W 
            self.fl_y_norm = data_json['fl_y'] / self.H

            self.cx   = data_json['cx'] / self.W    
            self.cy   = data_json['cy'] / self.H

            # === camera state ===
            self.up_dir    = np.array([0, 1, 0], dtype=np.float32)
            self.look_at   = np.zeros(3, dtype=np.float32)
            self.scale     = 1.14              # same meaning as Testbed.distance
            self.yaw = 5
            self.pitch = -3.466

            #Will see if needed in this dataset for generating the sparse views
            self.candidate_views, self.translational_max_dist = self.load_views_from_json(data_json)

        
        # === camera state ===
        self.view_dir  = np.array([0,0, -1], dtype=np.float32)
        self.c2w = None

        #====GUI parameters====
        self.user_prompts = np.empty((0, 3), dtype=np.float32)
        self.user_negative_prompts = np.empty((0, 3), dtype=np.float32)

        #=== Segmentation parameters ===
        self.is_segment = False

        #=== Select View parameters ===
        self.dis_sim_scores = np.empty((0, ), dtype=np.float32)
        self.centroid_view = False

    def orbit_to_c2w(self, yaw, pitch, radius, center, up=np.array([0, 1, 0], np.float32)):
        """Convert orbit angles to a 4×4 camera-to-world matrix (same as gui.py)."""
        phi   = np.radians(yaw)
        theta = np.radians(pitch)

        # camera position in world space
        cam_pos = center + radius * np.array([
            np.cos(theta) * np.sin(phi),
            np.sin(theta),
            np.cos(theta) * np.cos(phi)
        ], np.float32)
        

        forward = center - cam_pos
        
        if np.linalg.norm(forward) > 0:
            forward /= np.linalg.norm(forward)

        right = np.cross(forward, up)
        if np.linalg.norm(right) > 0:
            right /= np.linalg.norm(right)

        up    = np.cross(right, forward)

        # Create a Blender-style C2W matrix ([right, up, back])
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = -up
        c2w[:3, 2] = forward #Back vector
        c2w[:3, 3] = cam_pos

        if self.opt.data_type in ['mip', '3dfront'] and not self.simple_norm:
            
            cam_pos = center + radius * np.array([
                np.cos(theta) * np.sin(phi), #X
                np.cos(theta) * np.cos(phi), #Y
                np.sin(theta)                #Z
            ], dtype=np.float32)

            #Camera looks towards center
            view_dir = center - cam_pos
            view_dir = view_dir / (np.linalg.norm(view_dir) + 1e-10)

            #World up is Z-axis
            world_up = np.array([0, 0, 1], dtype=np.float32)

            right = np.cross(view_dir, world_up)
            right = right / (np.linalg.norm(right) + 1e-10)

            up = np.cross(right , view_dir)
            up = up / (np.linalg.norm(up) + 1e-10)


            c2w = np.eye(4, dtype= np.float32)
            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, 0] = right
            c2w[:3, 1] = up 
            c2w[:3, 2] = -view_dir
            c2w[:3, 3] = cam_pos


        return c2w
    

    
    #--------------------GUI Functions-----------------------------------#
    def setup_fibonacci_anchor_views(self, dataset):
        """
        Set up Fibonacci sphere anchor views for segmentation
        Call this after loading your dataset
        
        """
        if len(dataset.poses) == 0:
            print(f'[ERROR] No poses in dataset!')
            return None

        #Generate adaptive Fibonacci sphere anchor views
        anchor_trajectory, anchor_poses, coverage = generate_fibonacci_anchor_views(
            mip_dataset=dataset,
            num_views=12,
            pitch_margin=5.0,
            min_pitch_range=40.0, #Ensure decent diversity
            visualize=True
        )

        look_at = anchor_trajectory[0]['look_at']
        selected_views, selected_indices = select_top_k_views(
            trajectory=anchor_trajectory,
            k=5,
            coverage=coverage,
            look_at=look_at
        )

        #Get full sorted order
        scores, ranked_indices = compute_view_informativeness(
            trajectory=anchor_trajectory,
            coverage=coverage,
            look_at=look_at
        )

        #Reorder all viewsd by score
        sorted_trajectory = [anchor_trajectory[i] for i in ranked_indices]
        sorted_poses = anchor_poses[ranked_indices]
        sorted_scores = scores[ranked_indices]

        #Store everything
        #Use in our GUI app
        
        self.anchor_trajectory = anchor_trajectory
        self.anchor_poses = anchor_poses
        self.anchor_scores = scores
        self.ranked_indices = ranked_indices
        self.dataset_coverage = coverage

        # Also store just the top k for convenience
        self.recommended_views = selected_views
        self.recommended_indices = selected_indices
        
        print(f"\n[INFO] Stored {len(sorted_trajectory)} views (sorted by score)")
        print(f"[INFO] Top {len(selected_views)} recommended for annotation")

        print(f"[SUCCESS] Ready for segmentation with {len(anchor_trajectory)} anchor views!")

    
    def unproject_single_point(self, pos2d, depth_map, c2w, width, height):
        x, y = pos2d[0], pos2d[1]
        pts_2d = np.array([[x, y]])
        depth_map = depth_map[..., 2] #depth_map -> (depth_min, depth_max, max_weighted_depth, expected_depth)


        c2w = torch.from_numpy(c2w).unsqueeze(0).to(self.device)
        effective_focal_x = self.fl_x_norm * width
        effective_focal_y = self.fl_y_norm * height

        intr  = np.array([effective_focal_x, effective_focal_y, self.cx * width, self.cy * height])

        pts_3d =  project_to_3D(c2w, intr, width, height, pts_2d, depth_map, simple_norm=not self.opt.data_type in ['mip', '3dfront'])
        return pts_3d, None
    
    def project_user_prompts(self, width, height, depth_map):
        if self.user_prompts.shape[0] == 0:
            return np.array([])
        
        depth_map = depth_map[..., 2] #depth_map -> (depth_min, depth_max, max_weighted_depth, expected_depth)

        c2w = self.orbit_to_c2w(self.yaw, self.pitch, self.scale, self.look_at)
        c2w = torch.from_numpy(c2w).to(self.device)
        effective_focal_x = self.fl_x_norm * width
        effective_focal_y = self.fl_y_norm * height

        intr  = np.array([effective_focal_x, effective_focal_y, self.cx * width, self.cy * height])
        
        pts_2d = project_to_2D(c2w, intr, width, height, self.user_prompts, depth_map, simple_norm=not self.opt.data_type in ['mip', '3dfront'])

        return pts_2d
    
    def project_user_negative_prompts(self, width, height, depth_map):                                                               
        """Project stored 3D user_negative_prompts into current NeRF view."""                                                        
        if self.user_negative_prompts.shape[0] == 0:                                                                                 
            return np.array([]).reshape(0, 2)                                                                                        
                                                                                                                                    
        depth_map = depth_map[..., 2]   # max_weighted_depth channel                                                            
        c2w = self.orbit_to_c2w(self.yaw, self.pitch, self.scale, self.look_at)
        c2w = torch.from_numpy(c2w).to(self.device)
                                    
        effective_focal_x = self.fl_x_norm * width
        effective_focal_y = self.fl_y_norm * height                 
        intr = np.array([effective_focal_x, effective_focal_y,
                        self.cx * width, self.cy * height])

        pts_2d = project_to_2D(                                     
            c2w, intr, width, height,
            self.user_negative_prompts, depth_map,
            simple_norm=not self.opt.data_type in ['mip', '3dfront'],
        )                                                           
        return pts_2d
    
    def save_3d_negative_points(self, data_dict, width, depth_map, height, key_tuple):                                  
        """Unproject 2D negative clicks at this view into 3D and accumulate."""
        if key_tuple not in data_dict:                                                                                                                     
            return                                                                                                                   
                                                                                                                                    
        labeled_pts = data_dict[key_tuple][1]                       
        pts_2d_curated = np.array(list(labeled_pts.get('neg', set())), dtype=np.int32)                                                                     
        if pts_2d_curated.shape[0] == 0:                            
            return                                                 
                                                                                                                                    
        depth_map = depth_map[..., 2]  # max_weighted_depth channel                                                                                        
                                                                                                                                    
        c2w = self.orbit_to_c2w(self.yaw, self.pitch, self.scale, self.look_at)                                                                            
        c2w = torch.from_numpy(c2w).unsqueeze(0).to(self.device)                                                                     
                                                                    
        effective_focal_x = self.fl_x_norm * width                                                                                                         
        effective_focal_y = self.fl_y_norm * height
        intr = np.array([effective_focal_x, effective_focal_y,      
                        self.cx * width, self.cy * height])  
                                                                    
        pts_3d = project_to_3D(                                                                                                                            
            c2w, intr, width, height,                                                                                                
            pts_2d_curated, depth_map,                                                                                                                     
            simple_norm=not self.opt.data_type in ['mip', '3dfront'],
        )                                                                                                                            
                                                                                                                                    
        if self.user_negative_prompts.shape[0] == 0:
            self.user_negative_prompts = pts_3d                                                                                                            
        else:                                                                                                                        
            dist_thresh = 0.01                                                                                                                             
            points_to_add = np.empty((0, 3))                                  
            for p in pts_3d:                                                                                                                               
                all_pts = np.concatenate([self.user_negative_prompts, points_to_add], axis=0)                                                              
                dists   = np.linalg.norm(all_pts - p, axis=1)                 
                if np.min(dists) > dist_thresh:                                                                                                            
                    points_to_add = np.vstack([points_to_add, p]) 
            
            if len(points_to_add) > 0:                                        
                self.user_negative_prompts = np.concatenate(                                                                                               
                    [self.user_negative_prompts, points_to_add], axis=0                                                                                    
                ).astype(np.float32)                                                                                                                       
                                                                            
        print(f"[NeRF] user_negative_prompts updated. Total: {self.user_negative_prompts.shape}")
    
    def clear_user_prompts(self):
        self.user_prompts = np.empty((0, 3), dtype=np.float32)
        self.user_negative_prompts = np.empty((0, 3), dtype=np.float32)
        print("Cleared user prompts")

    def mouse_pan(self, dx, dy):
        """Pan the camera by moving the look-at point."""
        c2w = self.orbit_to_c2w(self.yaw, self.pitch, self.scale, self.look_at)
        right = c2w[:3, 0]
        up    = c2w[:3, 1] #Note: up is -y axis in c2w

        #Defining a senistivity for panning
        sensitivity = 0.0005

        #Update the center by moving along the right and up directions
        self.look_at -= right * dx * sensitivity
        if self.opt.data_type == 'llff':
            self.look_at -= up * dy * sensitivity
        else:
            self.look_at += up * dy * sensitivity
    
    #--------------------View Selection Functions------------------------------#           

    def load_views_from_json(self, data):
        """Load camera poses from a JSON file."""
  
        frames = data["frames"]
        views = []

        #===== Load camera poses from JSON =====#
        for frame in frames:
            c2w = np.array(frame["transform_matrix"], dtype=np.float32)
            c2w_processed = nerf_matrix_to_ngp(c2w)
            views.append(c2w_processed)
    
        print(f"Loaded {len(views)} views from JSON")    
        #===== Extract camera centers =====#
        camera_centers = np.array([c2w[:3, 3] for c2w in views])  # shape: (N, 3)

        #===== Compute pairwise distances =====#
        diffs = camera_centers[:, None, :] - camera_centers[None, :, :]  # (N,N,3)
        dists = np.linalg.norm(diffs, axis=-1)  # (N,N)
        max_dist = np.max(dists)

        print(f"Maximum distance between any two cameras: {max_dist:.4f}")
        return views, max_dist
    
    # ------------------------------------------------------------------ #
    # Instant-ngp like API
    # ------------------------------------------------------------------ #
    def render_segment_multi(
            self,
            masks_array,
            bg_masks_array,
            thresholds_array,
            depth_maps,
            camera_params,
            click_depths=None,
            normalized_depths=None,
            spp=1,
            incremental=False
        ):
        self.trainer.model.set_render_segment(True, self.device)

        self.trainer.model.render_segment_multi(
            masks_array=masks_array,
            bg_masks_array=bg_masks_array,
            thresholds_array=thresholds_array,
            depth_maps=depth_maps,
            #coords=np_coords,
            camera_params=camera_params,
            focal_lengths= np.array([self.fl_x_norm * self.W, self.fl_y_norm * self.H], dtype=np.float32),
            screen_centers= np.array([self.cx, self.cy], dtype=np.float32),
            spp=spp,
            resolution=np.array([self.W, self.H], dtype=np.int32),
            simple_norm=not self.opt.data_type in ['mip', '3dfront'],
            hyperparams=self.hyperparams,
            device=self.device
        )

    def render(self,
               width, height,
               spp      = 1,
               downscale = 1,
               linear   = False,
               render_depth   = False,
               render_density = False):

        # --- 1. build camera pose & intrinsics ------------------------ #
        #focal = height/ (2 * np.tan(np.radians(self.opt.fovy) / 2))
        #focal_x = width/ (2 * np.tan(np.radians(self.opt.fovy) / 2))

        effective_focal_x = self.fl_x_norm * width
        effective_focal_y = self.fl_y_norm * height

        intr  = np.array([effective_focal_x, effective_focal_y, self.cx * width, self.cy * height], dtype=np.float32)

        # build 4×4 c2w matrix identical to orbit camera in gui.py
        if self.centroid_view and self.c2w is not None and not self.is_segment:
            c2w = self.c2w
            self.c2w = None
        else:
            c2w = self.orbit_to_c2w(
                yaw   = self.yaw,
                pitch = self.pitch,
                radius= self.scale,
                center= self.look_at,
                up    = self.up_dir
            )
        
        # --- 2. call trainer.test_gui -------------------------------- #
        render_mode = RenderMode.OVERLAY_MASK if self.is_segment else RenderMode.RGB
        
        recordRender = getattr(self, 'timing_record_render', False)
        if recordRender:
            evStart = torch.cuda.Event(enable_timing=True)
            evEnd   = torch.cuda.Event(enable_timing=True)
            evStart.record()

            out = self.trainer.test_gui(c2w, intr, width, height,
                                        bg_color=torch.ones((1,1), dtype=torch.int32),
                                        spp      = spp,
                                        render_mode = render_mode,
                                        downscale=downscale)
            evEnd.record()
            torch.cuda.synchronize()
            dtMs = evStart.elapsed_time(evEnd)
            if getattr(self, 'timing', None) is not None:
                self.timing.record('render', dtMs)
            self.timing_record_render = False  # one-shot
        
        else:
            out = self.trainer.test_gui(c2w, intr, width, height,
                                        bg_color=torch.ones((1,1), dtype=torch.int32),
                                        spp      = spp,
                                        render_mode = render_mode,
                                        downscale=downscale)
        

        img   = out['image']                             # [H,W,3]
        depth = out['depth'] 
        mask = out['mask']
        raw_depth = out['depth_range_max']
        density = out['density']
        
        overlay_img = img.copy()
        if self.is_segment and mask is not None:
            mask_bool = (mask > 0.1) # Shape [H, W]

            #Overlay param
            overlay_alpha = self.trainer.model.overlay_alpha
            overlay_color = self.trainer.model.overlay_color_init.cpu().numpy()

            overlay_img[mask_bool] = (
                img[mask_bool] * overlay_alpha + 
                (1 - overlay_alpha) * overlay_color
            )
            #white_bg = np.ones_like(img)                   # float, same dtype as img ([0,1])
            #overlay_img = np.where(mask_bool[..., None], img, white_bg)
        
        
        # --- 3. convert to the tuple format your GUI expects ---------- #
        rgba_clean = np.concatenate([img, np.ones_like(img[...,:1])], axis=-1)

        rgba_overlay = np.concatenate([overlay_img, np.ones_like(overlay_img[...,:1])], axis=-1)
               
        return (rgba_clean, raw_depth, depth, density, mask, rgba_overlay)   # mimic Testbed.render tuple
    
from files.gsroot import addGsToPath
addGsToPath()

from scene.gaussian_model import GaussianModel
from scene import Scene
from arguments import ModelParams, PipelineParams, get_combined_args
from scipy.spatial.transform import Rotation as ScipyRotation
from argparse import ArgumentParser
from utils.graphics_utils import getProjectionMatrix
from gaussian_renderer import render as gs_render

from files.utils import project_to_3D_gs, analyze_and_plot_gaussian_statistics, compute_neighborhood

import math
import segmentation

def _to_gpu(x, device):                                         
        """Move array to GPU contiguous; no-op transfer if already a tensor on device."""
        if torch.is_tensor(x):                                      
            return x.to(device, non_blocking=True).contiguous()
        return torch.from_numpy(x).to(device, non_blocking=True).contiguous()

class GSOrbitCamera:
    """
    Orbit camera that produces standard COLMAP W2C matrices.
    
    Adapted from SAGA (https://github.com/Jumpat/SegAnyGAussians).
    
    IMPORTANT difference from SAGA's OrbitCamera:
    - SAGA outputs [R_c2w | t_w2c] and feeds it through getWorld2View2(R, T)
    which internally transposes R to get the actual W2C = [R_w2c | t_w2c].
    - This class outputs standard W2C = [R_w2c | t_w2c] directly, because
    our _make_minicam() consumes the matrix directly (no getWorld2View2 in between).
    
    Convention: self.rot stores the camera orientation as a scipy Rotation.
    self.rot.as_matrix() = R_c2w (columns are camera axes in world coords).
    R_w2c = R_c2w^T.
    """
    def __init__(self, W, H, radius=2.0, fovy_deg=60.0, center=None, scene_up=None):
        self.W = W
        self.H = H
        self.radius = float(radius)
        self.center = np.array([0, 0, 0], dtype=np.float32) if center is None else np.array(center, dtype=np.float32)
        self.rot   = ScipyRotation.from_quat([0, 0, 0, 1])  # identity
        self.fovy = float(fovy_deg)
        # Scene up in original COLMAP frame (from training cameras)
        self.scene_up = scene_up if scene_up is not None else np.array([0, -1, 0], dtype=np.float32)
    
    @staticmethod
    def _orbit_to_w2c(R_c2w, radius, center):
        """
        Build a standard COLMAP W2C matrix from orbit camera parameters.

        The camera sits at:
            cam_pos = center + R_c2w @ [0, 0, -radius]
        i.e., 'radius' units behind the center along the camera's -Z axis
        (in camera space, +Z is forward in COLMAP, so -Z is behind).

        Standard COLMAP W2C:
            R_w2c = R_c2w^T
            t_w2c = -R_w2c @ cam_pos

        Args:
            R_c2w: (3,3) camera-to-world rotation (columns = camera axes in world)
            radius: float, orbital distance from center
            center: (3,) look-at point in world coordinates

        Returns:
            W2C: (4,4) standard world-to-camera matrix [R_w2c | t_w2c]
        """
        # Camera world position: place camera 'radius' units behind center
        # along the camera's viewing direction.
        # Camera local -Z = R_c2w @ [0, 0, -1], so offset = R_c2w @ [0, 0, -radius]
        offset_world = R_c2w @ np.array([0, 0, -radius], dtype=np.float32)
        cam_pos = center + offset_world

        # Standard COLMAP W2C
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ cam_pos

        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = t_w2c
        return w2c

    @property
    def pose(self):
        """
        Return 4x4 standard W2C matrix [R_w2c | t_w2c] in COLMAP convention.
        Compatible with _make_minicam() which does: world_view_transform = pose.T
        """
        R_c2w = self.rot.as_matrix().astype(np.float32)
        return self._orbit_to_w2c(R_c2w, self.radius, self.center)

    
    def build_pose(self, rot, centroid_center, zoom_radius=None):
        """
        Build a W2C matrix for a centroid view with custom rotation, radius, and center.
        
        Args:
            rot: scipy.spatial.transform.Rotation - camera orientation
            centroid_center: (3,) look-at point for this view
            zoom_radius: float, optional orbital distance (defaults to self.radius)
        """
        if zoom_radius is None:
            zoom_radius = self.radius
        R_c2w = rot.as_matrix().astype(np.float32)
        center = np.asarray(centroid_center, dtype=np.float32)
        return self._orbit_to_w2c(R_c2w, zoom_radius, center)
    
    def orbit(self, dx, dy):
        """Left-drag: rotate around scene center"""
        #up = self.rot.as_matrix()[:3, 1]
        side = self.rot.as_matrix()[:3, 0]
        
        self.rot = (
            ScipyRotation.from_rotvec(self.scene_up * np.radians(0.02 * dx)) *
            ScipyRotation.from_rotvec(side * np.radians(0.02 * dy)) *
            self.rot
        )
    
    def pan(self, dx, dy):
        """Right-drag: translate look-at center in camera plane"""
        self.center += 0.005 * self.rot.as_matrix()[:3, :3] @ np.array([-dx, -dy, 0], dtype=np.float32)
    
    def zoom(self, delta):
        """Mouse-wheel: change orbital radius. Positive delta = zoom in"""
        self.radius -= 0.5 * delta

class GaussianSplattingRenderAdapter:
    def __init__(self, opt, device, defer_heavy_init=False):
        self.opt = opt
        self.device = device
        self.is_segment = False
        self.centroid_view = False
        self.c2w = None
        self.user_prompts = np.empty((0,3), dtype=np.float32)
        self.user_negative_prompts = np.empty((0, 3), dtype=np.float32)
        self.max_grid_size = 512 if opt.data_type == 'llff' else 1024
        self.alpha_voxel_scale = 3.0  # Local geometry separation scale
        self.beta_scene_scale = 1.0   # Global scene structure scale

        self.hyperparams = {}
        sys.argv = [sys.argv[0], "--model_path", opt.workspace]
        print(f'Arguments ', sys.argv)

        gs_parser = ArgumentParser(description="3DGS GUI Parser")
        model_params = ModelParams(gs_parser, sentinel=True)
        pipeline_params = PipelineParams(gs_parser)

        gs_parser.add_argument("--iteration", default=-1, type=int)
        gs_parser.add_argument("--skip_train", action="store_true")
        gs_parser.add_argument("--skip_test", action="store_true")
        gs_parser.add_argument("--skip_mesh", action="store_true")
        gs_parser.add_argument("--quiet", action="store_true")
        gs_parser.add_argument("--render_path", action="store_true")
        gs_parser.add_argument("--voxel_size", default=-1.0, type=float, help='Mesh: voxel size for TSDF')
        gs_parser.add_argument("--depth_trunc", default=-1.0, type=float, help='Mesh: Max depth range for TSDF')
        gs_parser.add_argument("--sdf_trunc", default=-1.0, type=float, help='Mesh: truncation value for TSDF')
        gs_parser.add_argument("--num_cluster", default=50, type=int, help='Mesh: number of connected clusters to export')
        gs_parser.add_argument("--unbounded", action="store_true", help='Mesh: using unbounded mode for meshing')
        gs_parser.add_argument("--mesh_res", default=1024, type=int, help='Mesh: resolution for unbounded mesh extraction')

        gs_args = get_combined_args(gs_parser)

        self.dataset = model_params.extract(gs_args)
        self.pipe = pipeline_params.extract(gs_args)

        print(f'Resolution {self.dataset.resolution}')

        # --- Load 3DGS/2DGS Model ---
        self.gaussians = GaussianModel(self.dataset.sh_degree)
        print(f"[INFO] Loading {opt.backbone.upper()} model from {opt.workspace}")
        
        self.scene = Scene(self.dataset, self.gaussians, load_iteration=gs_args.iteration, shuffle=False)      

        # ===================================================================
        # DYNAMICALLY LOAD TRAINING RESOLUTION & FoV
        # ===================================================================
        train_cameras = self.scene.getTrainCameras()
        if len(train_cameras) > 0:
            cam = train_cameras[0]
            self.H = cam.image_height
            self.W = cam.image_width
            self.fovY = cam.FoVy
            self.fovX = cam.FoVx
            print(f"[INFO] 2DGS Camera Loaded: W={self.W}, H={self.H}")
            
            c2w_poses = []
            for cam in train_cameras:
                w2c = cam.world_view_transform.T.cpu().numpy()
                c2w_train = np.linalg.inv(w2c)
                c2w_poses.append(c2w_train)
            
            c2w_poses = np.stack(c2w_poses)
            self._c2w_poses_colmap = c2w_poses
            cam_centers = c2w_poses[:, :3, 3]
            print(f'cam_centers {cam_centers.shape}')
            scene_center = get_look_at_point(c2w_poses)  # look at this point
            dists = np.linalg.norm(cam_centers - scene_center, axis=1)

            median_dist = np.median(dists)

            self.look_at = scene_center.astype(np.float32)
            self.scale = median_dist #-13.747
            self.min_distance = -5.0 * median_dist
            self.max_distance = 5.0 * median_dist
            print(f'min_distance {self.min_distance} max_distance {self.max_distance} look_at {self.look_at}')

        else:
            # Fallback if no cameras exist
            self.H = opt.H
            self.W = opt.W
            self.fovY = math.radians(opt.fovy)
            self.fovX = 2 * math.atan(math.tan(self.fovY / 2) * (self.W / self.H))
            print(f"[WARN] No cameras found. Using default W={self.W}, H={self.H}")
            self.look_at = np.zeros(3, dtype=np.float32)
            self.scale = 1.14

        fovy_deg = math.degrees(self.fovY)

        #Compute scene's physical up from training cameras
        scene_up, self._R_align, self._T_align = compute_up_alignment_colmap(c2w_poses)
        self.gs_cam = GSOrbitCamera(
            W=self.W, H=self.H,
            radius=self.scale,
            fovy_deg=fovy_deg,
            center=self.look_at,
            scene_up=scene_up
        )
        
        #Default camera state
        self.up_dir = np.array([0, -1, 0], dtype=np.float32) #COLMAP convention Y is down
        self.yaw= 5
        self.pitch = -3.466

        #Precompute background
        bg_color = [1, 1, 1] if self.dataset.white_background else [0, 0, 0]
        self.bg_color = torch.tensor(bg_color, dtype=torch.float32, device=self.device)
        
        if not defer_heavy_init:
            st = time.time()
            self.build_divas_gs_voxel_grid()
            print(f"Density building time: {time.time() - st}")

    
    def build_divas_gs_voxel_grid(self):
        """
        Creates the density grid from 2DGS primitives to feed into DivAS,
        using principled statistical bounds and voxel scaling
        """
        with torch.no_grad():
            raw_xyz = self.gaussians.get_xyz.detach().contiguous() # [N, 3]
            raw_opacities = self.gaussians.get_opacity.detach().contiguous() # [N, 1]
            N_total = raw_xyz.shape[0]
            print(f'xyz {type(raw_xyz)} {raw_xyz.shape} opacities {type(raw_opacities)} {raw_opacities.shape}')

            # 2. Filter out NaNs and Infs (2DGS often has a few dead points)
            valid_splat_mask = ~torch.isnan(raw_xyz).any(dim=-1)
            xyz = raw_xyz[valid_splat_mask]
            opacities = raw_opacities[valid_splat_mask]

            center, foreground_radius, median_scale, needle_aspect_thresh = analyze_and_plot_gaussian_statistics(self.gaussians)

            self.scene_center = center.to(self.device)
            self.median_gaussian_scale = median_scale
            self.needle_aspect_thresh = needle_aspect_thresh
            #Shift the local point cloud to the origin (0, 0, 0)
            xyz = xyz - self.scene_center

            #Set the bound and pad it by extra 5%
            self.bound = int(math.ceil(foreground_radius * 1.05))
            print(f'xyz {type(xyz)} {xyz.shape} opacities {type(opacities)} {opacities.shape}')

            #Calculate Dynamic Grid size
            scene_radius = getattr(self.scene, 'cameras_extent', foreground_radius)
            target_voxel_size = max(
                self.alpha_voxel_scale * median_scale,
                (self.beta_scene_scale * scene_radius ) / 256.0
            )
            raw_grid_size = (2.0 * self.bound) / target_voxel_size
            calculated_grid_size = int(2 ** math.ceil(math.log2(raw_grid_size)))  # Round to nearest power of 2
            self.grid_size = min(calculated_grid_size, self.max_grid_size)
            actual_voxel_size = ( 2.0 * self.bound) / self.grid_size
            self.voxel_size = actual_voxel_size

            print(f"[STAT] Dynamic Origin-Centered Bound: {self.bound}")
            print(f"[STAT] Target Voxel Size: {target_voxel_size:.4f} | Actual voxel size {actual_voxel_size:.4f}")
            print(f"[STAT] Optimal Grid Size Calculated: {calculated_grid_size}^3 -> Capped to: {self.grid_size}^3")

            
            #AABB filtering. Find gaussians strictly inside our [-bound, bound] symmetric cube
            inside_mask = (torch.abs(xyz) < self.bound).all(dim=-1)
            #Extract only the valid points and opacities
            valid_xyz = xyz[inside_mask].contiguous()
            valid_opacities = opacities[inside_mask].squeeze(-1).contiguous()

            N_valid = valid_xyz.shape[0]
            print(f'Valid xyz {type(valid_xyz)} {valid_xyz.shape}')

            # We only need 1 cascade for 2DGS
            C = 1
            # mip must be set so that scalbnf(1.0, mip) >= bound
            # cascaded_grid_idx_at uses: mip_bound = min(2^mip, bound)
            # With mip=0, mip_bound=1 _ only covers [-1,1]!
            self.gs_mip = int(math.ceil(math.log2(self.bound))) # For bound=57, mip=6
            mips = torch.full((N_valid,), self.gs_mip, dtype=torch.int32, device=self.device)

            #get the Morton index for every single Gaussian
            grid_indices = torch.zeros(N_valid, dtype=torch.int32, device=self.device)
            raymarching.get_morton_indices_batch(
                valid_xyz, mips, C, self.bound, self.grid_size, grid_indices
            )

            # ---- Cache static per-Gaussian data ------------------------------------------------------------─
            # valid_xyz, grid_indices, scales and quats never change during
            # inference (no training). Caching here eliminates all redundant
            # NaN/AABB/Morton work in _apply_segmentation_to_gaussians.
            _N_total = raw_xyz.shape[0]
            _valid_global_idx = (torch.arange(_N_total, device=self.device, dtype=torch.int32)[valid_splat_mask][inside_mask].contiguous())
            self._gs_static_cache = {                           
                'valid_splat_mask': valid_splat_mask,          # [N_total] bool
                'inside_mask':      inside_mask,               # [N_nan_valid] bool
                'xyz':              xyz,                       
                'valid_xyz':        valid_xyz,                 # [N_inside, 3] float32
                'grid_indices':     grid_indices,              # [N_inside] int32 Morton
                'scales_raw':       self.gaussians.get_scaling[valid_splat_mask][inside_mask].contiguous(),
                'valid_quats':      self.gaussians.get_rotation[valid_splat_mask][inside_mask].contiguous(),
                'valid_global_idx': _valid_global_idx,         # [N_inside] int32 global idx
            }
            print(f'[GS-Cache] Static cache built: N_inside={valid_xyz.shape[0]}')
            # --------------------------------------------------------------------------------------------------------------------------------─

            # Initialize the empty density grid
            self.density_grid = torch.zeros(self.grid_size ** 3, dtype=torch.float32, device=self.device)

            self.density_grid.scatter_add_(0, grid_indices.long(), valid_opacities)

            total_voxels = self.grid_size ** 3

            median_density_voxel = self.density_grid[self.density_grid > 0].median()
            # Define the scientific transmittance floor
            self.TRANSMITTANCE_FLOOR = 0.5#median_density_voxel

            active_voxels = (self.density_grid > self.TRANSMITTANCE_FLOOR).sum().item()
            occupied_fraction = active_voxels / total_voxels * 100
            avg_gaussians_per_voxel = N_valid / max(active_voxels, 1)
            
            print(f"[STAT] Active voxels: {active_voxels}/{total_voxels} ({occupied_fraction:.2f}%)")
            print(f"[STAT] Avg Gaussians per active voxel: {avg_gaussians_per_voxel:.1f}")
            print(f"[STAT] Density stats: min={self.density_grid[self.density_grid > 0].min():.2f}, "
                    f"max={self.density_grid.max():.2f}, median={median_density_voxel:.2f}")

            #Create the boolean density bitfield (just like NeRF)
            density_grid_2d = self.density_grid.view(1, self.grid_size ** 3)
            self.density_bitfield = raymarching.packbits(density_grid_2d, self.TRANSMITTANCE_FLOOR)

            # ---- Build compact active-voxel list for sparse kernel launch ----
            # Active = voxels that survive the density gate. Iterating only these
            # eliminates the warp-divergence cost from the dense launch on a grid
            # that is >99% empty.
            active_mask = self.density_grid >= self.TRANSMITTANCE_FLOOR        # [G^3] bool
            self.active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1).to(torch.int32).contiguous()
            self.density_grid_active = self.density_grid[active_mask].contiguous() # float32 [n_active]
            print(f"[GS] density_values_active: {self.density_grid_active.numel()} elements ({self.density_grid_active.numel() * 4 / 1024**2:.2f} MB)")
            del self.density_grid
            torch.cuda.empty_cache()
            self.n_active   = int(self.active_idx.numel())
            print(f"[GS] Sparse launch: n_active={self.n_active} ({100.0*self.n_active/(self.grid_size**3):.4f}% of {self.grid_size**3})")

            print(f"[INFO] Voxel grid populated! Active voxels: {self.density_grid_active.numel()}")

            # ---- Per-Gaussian map: parent voxel's position in the compact active list ----get each Gaussian's parent Morton code
            # Inactive Gaussians (parent voxel below density threshold) get sentinel = n_active. A padded zero slot at voxel_view_mask_active[n_active] gives them 
            # an always-zero read, matching the dense-buffer behavior.
            gauss_morton_i64 = self._gs_static_cache['grid_indices'].to(torch.int64)   # [N_inside]
            active_idx_i64   = self.active_idx.to(torch.int64)

            # Binary search: for each Morton code in gauss_morton_i64, find the insertion position in active_idx_i64.
            # Result: pos[i] = index where gauss_morton_i64[i] would be inserted to keep sorted order
            pos = torch.searchsorted(active_idx_i64, gauss_morton_i64)                 # [N_inside] int64
            pos_clamped = pos.clamp_max(self.n_active - 1)
            hit = (pos < self.n_active) & (active_idx_i64[pos_clamped] == gauss_morton_i64)

            sentinel = torch.full_like(pos, self.n_active)
            gauss_active_pos = torch.where(hit, pos, sentinel).to(torch.int32).contiguous()
            self._gs_static_cache['gauss_active_pos'] = gauss_active_pos               # [N_inside] int32
            print(f"[GS] gauss_active_pos: {int(hit.sum().item())}/{gauss_morton_i64.numel()} gaussians map to an active voxel (rest → sentinel slot "
                  f" {self.n_active})")

    def setup_fibonacci_anchor_views_gs(self):
        """                       
        Generate Fibonacci anchor views for the GS backbone.
        Uses COLMAP-convention training poses already extracted in __init__.                                                         
        Thread-safe: reads only from immutable init-time data, writes to                                                             
        fibonacci-specific attributes.                             
        """
        if not hasattr(self, '_c2w_poses_colmap') or len(self._c2w_poses_colmap) == 0:
            print("[ERROR] No training poses available for fibonacci generation")
            return
        
        #Align poses so fibonacci Z-up assumption matches scene's actual up
        c2w_aligned = (self._T_align @ self._c2w_poses_colmap.astype(np.float64)).astype(np.float32)
        look_at_aligned = (self._R_align @ self.look_at.astype(np.float64)).astype(np.float32)
        
        trajectory, poses_zup, w2c_aligned, coverage = generate_fibonacci_anchor_views_gs(                                            
          c2w_poses_colmap=c2w_aligned,
          look_at_colmap=look_at_aligned,                           
          num_views=12,
          pitch_margin=5.0,
          min_pitch_range=40.0, 
          visualize=True
        )

        look_at_zup = trajectory[0]['look_at']

        #Score and raNK (uses Z-up trajectory - yaw/pitch are convention-agnostic)
        scores, ranked_indices = compute_view_informativeness(
            trajectory=trajectory,
            coverage=coverage,
            look_at=look_at_zup
        )

        selected_views, selected_indices = select_top_k_views(
            trajectory=trajectory,
            k=5,
            coverage=coverage,
            look_at=look_at_zup
        )

        #Store everything
        self.anchor_trajectory = trajectory
        self.anchor_poses = poses_zup   # Z-up C2W (for scoring)
        self.anchor_scores = scores
        self.ranked_indices = ranked_indices
        self.dataset_coverage = coverage
        self.recommended_views = selected_views
        self.recommended_indices = selected_indices

        #GS-specific precomputed W2C in COLMAP convention for rendering
        #Convert aligned-frame W2C -> original-frame W2C for rendering
        #W2C render = W2C_aligned @ T_align
        self.fibonacci_w2c_poses = (w2c_aligned.astype(np.float64) @ self._T_align).astype(np.float32)
        #self.fibonacci_w2c_poses = w2c_colmap # [num_views, 4, 4]



        #Navigation state
        self.fibonacci_view_counter = 0
        self.fibonacci_total_views = len(trajectory)
        self.fibonacci_top_k_views = len(selected_views)
        self.fibonacci_active = False
        self.fibonacci_current_w2c = None

        # Set top-ranked view as initial view
        top_ranked_idx = self.ranked_indices[0]
        self.set_fibonacci_view(top_ranked_idx)

        print(f"[INFO] GS Fibonacci: {len(trajectory)} views, top {len(selected_views)} recommended")
    
    def set_fibonacci_view(self, view_idx):
        """Navigate to fibonacci view by direct spiral index"""
        self.fibonacci_current_w2c = self.fibonacci_w2c_poses[view_idx]
        w2c = self.fibonacci_current_w2c
        self.fibonacci_active = True

        # ---- Sync GSOrbitCamera to match this fibonacci view ---- 
        # Decompose W2C back into orbit camera parameters so that  
        # _generate_key() and centroid view generation read correct state.
        R_w2c = w2c[:3, :3].astype(np.float64)
        t_w2c = w2c[:3, 3].astype(np.float64)
        R_c2w = R_w2c.T
        cam_pos = -R_c2w @ t_w2c

        self.gs_cam.rot = ScipyRotation.from_matrix(R_c2w)
        self.gs_cam.center = self.look_at.copy()
        self.gs_cam.radius = float(np.linalg.norm(cam_pos - self.look_at)) 

        traj = self.anchor_trajectory[view_idx]
        print(f"[Fibonacci] View (idx={view_idx}): "                                                                                 
          f"yaw={traj['yaw']:.1f}° pitch={traj['pitch']:.1f}°")
        
    def clear_fibonacci_view(self):
        """Return to interactive orbit camera control."""
        self.fibonacci_active = False
        self.fibonacci_current_w2c = None

    
    def _make_minicam(self, pose_w2c, W, H):
        """Build a lightweight MIniCam object compatible with 2DGS render"""
        from utils.graphics_utils import getProjectionMatrix
        from scene.cameras import MiniCam


        #world_view_transform: transposed w2c as a 4x4, column-major (what 2DGS expects)
        world_view_transform = torch.tensor(pose_w2c, dtype=torch.float32).cuda().T

        #Build projection matrix using 2DGS utility (also transposed)
        projection_matrix = getProjectionMatrix(
            znear=0.01, zfar=100.0,
            fovX=self.fovX, fovY=self.fovY
        ).cuda().T

        #Compute full projection transform
        full_proj_transform = (world_view_transform.unsqueeze(0).bmm(
            projection_matrix.unsqueeze(0))).squeeze(0)
        
        #Instantiate the lightweight MiniCam
        minicam = MiniCam(
            width=W,
            height=H,
            fovy=self.fovY,
            fovx=self.fovX,
            znear=0.01,
            zfar=100.0,
            world_view_transform=world_view_transform,
            full_proj_transform=full_proj_transform
        )

        return minicam
    
    def unproject_single_point(self, pos2d, depth_map, pose_matrix, W=None, H=None):
        """
        Unprojects a 2D pixel coordinate into 3D world space for the 2DGS backbone

        Args:
        x (float): 2D pixel X coordinate
        y (float): 2D pixel Y coordinate
        depth_map : The rendered depth map [H, W]
        pose_matrix: 4x4 camera pose matrix

        Returns:
        the [x, y, z] 3D world coordinate
        """
        #Ensure pixel coordinate are within the depth map bounds
       
        if hasattr(self.gs_cam, 'fovX') and hasattr(self.gs_cam, 'fovY'):
            fovx = self.gs_cam.fovX
            fovy = self.gs_cam.fovY
        else:
            fovx = self.fovX
            fovy = self.fovY

        return project_to_3D_gs(pos2d[0], pos2d[1], depth_map, pose_matrix, fovx, fovy)

    def project_user_prompts_gs(self, width, height, raw_depth_map):
        """Project stored 3D user_prompts into current Gs camera view

        Args:
            width, height: Image dimensions
            raw_depth_map: [H, W, N] raw depth map; channel 6 = median depth
        Returns:
            np.ndarray: [M, 2] visible 2D points, or empty [0, 2] array

        """
        if self.user_prompts.shape[0] == 0:
            return np.array([]).reshape(0,2)

        # C2W = inv(W2C)
        w2c = self.gs_cam.pose      # [4,4] COLMAP W2C
        c2w = np.linalg.inv(w2c).astype(np.float32)
        c2w_tensor = torch.from_numpy(c2w).to(self.device)

        #Intrinsics from FoV
        fx = (0.5 * width) / np.tan(0.5 * self.fovX)
        fy= (0.5 * height) / np.tan(0.5 * self.fovY)
        intr = np.array([fx, fy, width / 2.0, height / 2.0])

        depth_2d = raw_depth_map[..., 6]   # median depth [ H, W]

        pts_2d = project_to_2D(c2w_tensor, intr, width, height, self.user_prompts, depth_2d, simple_norm=True, backbone='2dgs')

        return pts_2d
    
    def project_user_negative_prompts_gs(self, width, height, raw_depth_map):
        """Project stored 3D user_negative_prompts into current GS camera view"""
        if self.user_negative_prompts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)
        
        #Same projection logic as project_user_prompts_gs but with user_negative_prompts
        w2c = self.gs_cam.pose
        c2w = np.linalg.inv(w2c).astype(np.float32)
        c2w_tensor = torch.from_numpy(c2w).to(self.device)

        focal_x = self.W / (2.0 * np.tan(self.fovX / 2.0))
        focal_y = self.H / (2.0 * np.tan(self.fovY / 2.0))
        intr = np.array([focal_x, focal_y, self.W * 0.5, self.H * 0.5])
        depth_2d = raw_depth_map[..., 6]

        pts_2d = project_to_2D(c2w_tensor, intr, width, height, self.user_negative_prompts, depth_2d, simple_norm=True, backbone='2dgs')

        return pts_2d
    
    def save_3d_points_gs(self, pts_2d_list, median_depth, w2c):
        """Unproject 2D positive prompts to 3D and accumulate in user prompts
        
        Args:
            pts_2d_list: iterable of (x, y) pixel coords
            median_depth_map: [H, W] single-channel median depth
            w2c: [4, 4] W2C matrix used when the prompts were placed
        """
        for (x, y) in pts_2d_list:
            try:
                pt_3d, _ = project_to_3D_gs(int(x), int(y), median_depth, w2c, self.fovX, self.fovY)
                # Dedup _ same logic as save_3d_points
                if self.user_prompts.shape[0] == 0:
                    self.user_prompts = pt_3d.astype(np.float32)
                else:
                    dists = np.linalg.norm(self.user_prompts - pt_3d, axis=1)
                    if np.min(dists) > 0.01:
                        self.user_prompts = np.concatenate(
                            [self.user_prompts, pt_3d], axis=0
                        ).astype(np.float32)
            except Exception as e:
                print(f"[WARN] Failed to unproject ({x}, {y}): {e}")
        
        print(f"[GS] user_prompts updated: {self.user_prompts.shape}")

    def save_3d_negative_points_gs(self, pts_2d_list, median_depth, w2c):
        """Unproject 2D negative prompts to 3D and accumulate"""
        for (x, y) in pts_2d_list:
            try:
                pt_3d, _ = project_to_3D_gs(int(x), int(y), median_depth, w2c, self.fovX, self.fovY)
                if self.user_negative_prompts.shape[0] == 0:
                    self.user_negative_prompts = pt_3d.astype(np.float32)
                else:
                    dists = np.linalg.norm(self.user_negative_prompts - pt_3d, axis=1)
                    if np.min(dists) > 0.01:
                        self.user_negative_prompts = np.concatenate(
                            [self.user_negative_prompts, pt_3d], axis=0
                        ).astype(np.float32)
            except Exception as e:
                print(f'[WARN] Failed to unproject neg ({x}, {y}): {e}')

        print(f"[GS] user_negative prompts updated: {self.user_negative_prompts.shape}") 

    def compute_centroid_neighborhood(self, pos2d, depth_map, pose_matrix, rot, patch_fraction=0.3):
        """
        Thin wrapper around compute_neighborhood() for GS backbone.
        pose_matrix: W2C (4 x 4) of the anchor view
        rot: scipy Rotation of the anchor camera
        Returns: target_indices, r_initial, anchor_bbox_pixels, R_physical
        """
        target_3d, z_depth = self.unproject_single_point(
            pos2d, depth_map, pose_matrix
        )
        if target_3d is None or z_depth is None:
            return None, self.gs_cam.radius, None, None

        return compute_neighborhood(
            gaussians=self.gaussians,
            target_3d=target_3d[0],   #unproject returns (1,3), take first
            z_depth=z_depth,
            fovX=self.fovX,
            fovY=self.fovY,
            rot=rot,
            anchor_w2c=pose_matrix,
            W=self.W,
            H=self.H,
            patch_fraction=patch_fraction
        )
    
    def render_depth_probe(self, w2c, W, H):
        """
        Render raw depth map at arbitrary resolution for Strategy 2 probing,
        Returns raw_depth [h, W, 7] (channel 6 = median depth)
        
        """
        minicam = self._make_minicam(w2c, W, H)
        self.pipe.cumulative_weight = float(self.hyperparams.get('cumulative_weight', 0.75))
        with torch.no_grad():
            result = gs_render(minicam, self.gaussians, self.pipe, self.bg_color, compute_depth_maps=True)
        
        raw_depth = result["depth_range_max"].permute(1, 2, 0).cpu().numpy()  # [H , W, 7]
        return raw_depth
    
    def set_render_segment(self, value, device):
        """
        Initialize segmentation grid and bitfield for the Gs backend.
        Uses the same voxel grid structure built by build_divas_gs_voxel_grid().
        """
        if hasattr(self, 'm_render_segment') and self.m_render_segment and value:
            return # Already initialized
        self.m_render_segment = value

        if self.m_render_segment:
            #GS uses a single cascade (C=1)
            C = 1
            segmentation_grid_active = torch.zeros(
                [C, self.n_active], dtype=torch.float32, device=device
            )
            segmentation_bitfield = torch.zeros(
                C * (self.grid_size ** 3) // 8,
                dtype=torch.uint8, device=device
            )
            self.segmentation_grid_active = segmentation_grid_active
            self.segmentation_bitfield = segmentation_bitfield
            self.cascade = C
            self._voxel_view_mask = torch.zeros(self.n_active + 1, dtype=torch.int32, device=device)   # +1 for inactive-Gaussian sentinel                       
                                                
            # Reset incremental cache whenever the voxel grid is re-initialised
            self._gpu_cache = None
            self._n_seg_masks = 0
            print(f"[GS] Segmentation grid initialized (compact): n_active={self.n_active}, grid_size={self.grid_size}, bound={self.bound}, cascade={C}")
    
    
    def render_segment_multi(
            self,
            masks_array,      # [N, H, W]
            bg_masks_array,   # [M, H, W]
            thresholds_array, # [N]
            depth_maps,       # [N, H, W, D]
            camera_params,    # [N, 4, 4] c2w matrices for GS
            click_depths=None,# [N, 3] (min, max, cam_distance) click depths by the user, cam_distance = orbital radius of the centroid view used by CUDA 
                              #see-through gate.
            normalized_depths=None, #[N, H, W] normalized depths used to weight the masks
            spp=1,
            incremental=False # True- only delta views passed; cat onto GPU cache
        ):
        """
        Mark the segmentation grid using SAM masks for the GS backend.

        incremental=True path (interactive): caller passes only the NEW k views.
        This function cat-appends them to self._gpu_cache so the kernel always
        sees the full N accumulated views, but CPU→GPU transfer is O(k) not O(N).

        incremental=False path (batch/metrics): caller passes all N views; behaves
        exactly like the original implementation and re-seeds the cache.

        camera params: [N, 4, 4] c2w matrices  (already built from quaternion + radius + center).
        """
        st = time.time()
        self.set_render_segment(True, self.device)

        k = masks_array.shape[0]          # new views incoming this call
        m_masks = bg_masks_array.shape[0]
        height, width = masks_array.shape[1:3]
        device = self.device
        scene_center_np = self.scene_center.cpu().numpy()

        # ------------------------------------------------------------------ #
        # Shift + scale for the k incoming views (always O(k), not O(N))     #
        # ============================================================
        # CRITICAL: Shift camera translations to voxel grid coordinates.
        # build_divas_gs_voxel_grid() centered the Gaussians at origin
        # by subtracting scene_center. The voxel positions in the kernel
        # are in this shifted system. Camera translations must match.
        # ============================================================
        # ------------------------------------------------------------------ #
        new_cams_np = camera_params.copy()                                                                                           
        new_cams_np[:, :3, 3] -= scene_center_np # Shift c2w translation
        cam_pos_world = camera_params[:, :3, 3]                                                                                      
        new_scales_np = np.linalg.norm(cam_pos_world - scene_center_np, axis=1).astype(np.float32)
        
        # ------------------------------------------------------------------ #                                                       
        # CPU → GPU: only the k new views                                     #                                                      
        # ------------------------------------------------------------------ #
        new_masks_gpu   = _to_gpu(masks_array,   device)
        new_depths_gpu  = torch.from_numpy(depth_maps).to(device).contiguous()
        new_clicks_gpu  = torch.from_numpy(click_depths).to(device).contiguous()
        new_cams_gpu    = torch.from_numpy(new_cams_np).to(device).contiguous()
        new_scales_gpu  = torch.from_numpy(new_scales_np).to(device).contiguous()

        # ------------------------------------------------------------------ #
        # Integral images for the k new views only                            #
        # --- Compute integral image of num_samples (channel 4) for O(1) range queries ---
        # This lets the CUDA kernel compute mean splat count over any rectangular
        # footprint in O(1), enabling scene-adaptive depth tolerance tightening.
        # ------------------------------------------------------------------ #
        new_num_samples = new_depths_gpu[:, :, :, 4].float()       # [k, H, W]
        new_integral = torch.zeros((k, height + 1, width + 1), dtype=torch.int64, device=device)
        new_integral[:, 1:, 1:] = torch.cumsum(
          torch.cumsum(new_num_samples, dim=1), dim=2).to(torch.int64)                                           
        new_integral = new_integral.contiguous()                    

        new_num_samples_sq = new_num_samples.double() ** 2         # float64 required
        new_integral_sq = torch.zeros((k, height + 1, width + 1), dtype=torch.float64, device=device)
        new_integral_sq[:, 1:, 1:] = torch.cumsum(
            torch.cumsum(new_num_samples_sq, dim=1), dim=2)                                                           
        new_integral_sq = new_integral_sq.contiguous()
        
        
        # ------------------------------------------------------------------ #
        # Build full-N GPU tensors: cat with cache (incremental) or use as-is#
        # ------------------------------------------------------------------ #
        cache = getattr(self, '_gpu_cache', None)
        if incremental and cache is not None:                       
          masks_all_gpu        = torch.cat([cache['masks'],       new_masks_gpu],  dim=0)
          depth_all_gpu        = torch.cat([cache['depths'],      new_depths_gpu], dim=0)
          click_depths_all_gpu = torch.cat([cache['clicks'],      new_clicks_gpu], dim=0)
          cams_gpu             = torch.cat([cache['cams'],        new_cams_gpu],   dim=0)
          scales_gpu           = torch.cat([cache['scales'],      new_scales_gpu], dim=0)
          integral_gpu         = torch.cat([cache['integral'],    new_integral],   dim=0).contiguous()
          integral_sq_gpu      = torch.cat([cache['integral_sq'], new_integral_sq],dim=0).contiguous()

        else:
            # First incremental call (cache empty) OR non-incremental batch call
            masks_all_gpu        = new_masks_gpu
            depth_all_gpu        = new_depths_gpu
            click_depths_all_gpu = new_clicks_gpu
            cams_gpu             = new_cams_gpu
            scales_gpu           = new_scales_gpu
            integral_gpu         = new_integral
            integral_sq_gpu      = new_integral_sq
        
        n_masks = masks_all_gpu.shape[0]   # true total (N after cat)

        #Update GPU cache for next incremental call
        self._gpu_cache = {        
          'masks':       masks_all_gpu,                           
          'depths':      depth_all_gpu,
          'clicks':      click_depths_all_gpu,                    
          'cams':        cams_gpu,
          'scales':      scales_gpu,                              
          'integral':    integral_gpu,
          'integral_sq': integral_sq_gpu,
        }

        # ------------------------------------------------------------------ #
        # Constant-size tensors — cheap to recompute (2 elements each)       #
        # ------------------------------------------------------------------ #
        resolution_gpu      = torch.tensor([width, height], dtype=torch.int32, device=device)
        focal_x = self.W / (2.0 * math.tan(self.fovX / 2.0))
        focal_y = self.H / (2.0 * math.tan(self.fovY / 2.0))        
        focal_lengths_gpu   = torch.tensor([focal_x, focal_y], dtype=torch.float32, device=device)
        #Screen centers (assume principal point at image center)
        screen_centers_gpu  = torch.tensor([0.5, 0.5], dtype=torch.float32, device=device)
        bg_masks_all_gpu    = torch.from_numpy(bg_masks_array).to(device).contiguous()

        n_elements        = self.grid_size ** 3
        consensus_threshold = np.float32(0.5)                       
        num_voxels_set    = torch.zeros(1, dtype=torch.int32, device=device)
        max_dist_found    = torch.zeros(2, dtype=torch.float32, device=device)
        min_near          = 0.01 # Same as znear in _make_minicam
        
        self._voxel_view_mask.zero_()
        voxel_view_mask = self._voxel_view_mask
        use_thin_dist_gate = True

        #if normalized_depths is not None:
        #    normalized_depths_gpu = torch.from_numpy(normalized_depths).to(self.device).contiguous()

        # Store GPU state for mask-aware clip and _apply_segmentation_to_gaussians
        self._seg_masks_gpu = masks_all_gpu
        self._seg_depths_gpu = depth_all_gpu
        self._seg_cams_gpu = cams_gpu          # already shifted by scene_center
        self._n_seg_masks = n_masks
        self._resolution_gpu = resolution_gpu
        self._focal_lengths_gpu = focal_lengths_gpu
        self._screen_centers_gpu = screen_centers_gpu

        self.segmentation_grid_active.zero_()
        #---- Call the CUDA kernel (same as NeRF path) ---
        segmentation.mark_segmentation_grid_gs(
            n_elements,
            self.n_active,
            self.active_idx,
            n_masks,
            m_masks,
            spp,
            self.bound,
            self.grid_size,
            masks_all_gpu,
            bg_masks_all_gpu,
            depth_all_gpu,
            click_depths_all_gpu,
            self.segmentation_grid_active,
            self.density_grid_active,
            scales_gpu,
            resolution_gpu,
            cams_gpu,
            min_near,
            focal_lengths_gpu,
            screen_centers_gpu,
            num_voxels_set,
            max_dist_found,
            self.hyperparams,
            consensus_threshold,
            integral_gpu,
            integral_sq_gpu,
            voxel_view_mask,
            use_thin_dist_gate
        )

        segmentation.active_to_bitfield(
            self.active_idx,
            self.segmentation_grid_active,                              
            consensus_threshold,
            self.segmentation_bitfield                                  
        )

        self._voxel_view_mask = voxel_view_mask
        #---- Apply segmentation to Gaussians ---
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()

        self._apply_segmentation_to_gaussians()
        ev_e.record()
        torch.cuda.synchronize()
        v2s_ms = ev_s.elapsed_time(ev_e)
        if getattr(self, 'timing', None) is not None:
            self.timing.record('voxel_to_surfel', v2s_ms)
    
    def _apply_segmentation_to_gaussians(self):
        """
        Use the segmentation bitfield to mask Gaussians.
        Gaussians in non-segmented voxels get their opacity set to -100 (invisible).
        Gaussians in segmented voxels keep their original opacity

        Voxel-to-surfel mapping (three monotone passes).                                   
        Pass 1: admit every Gaussian whose center lies in a segmented voxel (bitfield lookup).
        Pass 2: remove needle surfels (aspect ratio above the per-scene 99th percentile).  
        Pass 3: remove boundary bleeders whose projected footprint mostly lies outside the SAM masks.
        The result is stored as per-Gaussian override colors (white = segmented, black = not).
        """

        st = time.time()
        with torch.no_grad():
            # ---- Load static cache (built once in build_divas_gs_voxel_grid) --------─ 
            c = self._gs_static_cache
            valid_splat_mask = c['valid_splat_mask']
            inside_mask      = c['inside_mask']
            xyz              = c['xyz']
            valid_xyz        = c['valid_xyz']
            grid_indices     = c['grid_indices']
            N_total = valid_splat_mask.shape[0]


            # ---- Pass 1: bitfield lookup ----
            byte_indices = grid_indices // 8
            bit_shifts = grid_indices % 8
            bits = self.segmentation_bitfield[byte_indices.long()]
            is_segmented = (bits & ( 1 << bit_shifts)) > 0

            # ---- Pass 2: needle culling ----
            scales_raw =  c['scales_raw']                                  
            max_scale = scales_raw.max(dim=-1).values  # largest axis per Gaussian
            min_scale = scales_raw.min(dim=-1).values  # smallest axis per Gaussian 

            eps = 1e-6
            aspect_ratio = max_scale / (min_scale + eps)              

            # ---- Filter A: Needle surfels exceeding voxel size ----                                                            
            # A surfel is a "needle floater" if:                                                                                 
            #   1. It is highly elongated (aspect ratio > threshold)                                                             
            #   2. Its long axis exceeds voxel_size (can reach adjacent voxels)       
            NEEDLE_ASPECT_THRESH = self.needle_aspect_thresh     # aspect ratio above which a surfel is "needle-like"
            is_needle = aspect_ratio > NEEDLE_ASPECT_THRESH                                                                                                                                               

            needle_floater_mask = is_needle & is_segmented                                                       
            is_segmented[needle_floater_mask] = False

            
            # ---- Filter 3: Surfel Footprint Coverage ----
            #Project each segmented Gasussin's disc to SAM mask views.
            # Cull if <coverage_threshold of footprint pixels are on SAM mask.
            if hasattr(self, '_seg_masks_gpu') and hasattr(self, '_seg_depths_gpu'):
                seg_idx = torch.where(is_segmented)[0]
                n_seg = seg_idx.shape[0]

                seg_global_indices = c['valid_global_idx'][seg_idx].to(torch.int32).contiguous()
                

                #Get per-surfel voxel morton indices for view mask lookup
                seg_voxel_indices = self._gs_static_cache['gauss_active_pos'][seg_idx].contiguous()  # active position

                # Gather data for segmented Gaussians only
                seg_positions = valid_xyz[seg_idx].contiguous()   # Shifted coords
                seg_scales = scales_raw[seg_idx].contiguous()
                #seg_quats = self.gaussians.get_rotation[valid_splat_mask][inside_mask][seg_idx].contiguous()
                seg_quats = c['valid_quats'][seg_idx].contiguous()

                coverage_scores = torch.zeros(n_seg, dtype=torch.float32, device=self.device)
                gaussians_view_2 = torch.zeros(n_seg, dtype=torch.int32, device=self.device)
                max_seg_radius_sq = torch.zeros(n_seg, dtype=torch.float32, device=self.device)

                surfel_extents    = torch.zeros(n_seg, 4, dtype=torch.float32, device=self.device)  # required by signature; unused here
                # we won't act on the unprojected (u,v) here. Set MIN_COS_GRAZE=0 so no abstention.                                          
                seg_depth_min    = self._seg_depths_gpu[..., 0].contiguous()                                                                 
                seg_depth_median = self._seg_depths_gpu[..., 6].contiguous()                                                                 
                MIN_COS_GRAZE    = 0.0
                #print(f'Time taken in _apply_segmentation_to_gaussians before entering the Filter-3 kernel:{time.time() - st} secs')
                
                segmentation.surfel_footprint_coverage_gather(             
                    n_seg, self._n_seg_masks,
                    seg_positions, seg_scales, seg_quats,                  
                    self._seg_masks_gpu, self._seg_depths_gpu, 7,
                    seg_depth_min, seg_depth_median, MIN_COS_GRAZE,        
                    self._seg_cams_gpu, self._resolution_gpu,
                    self._focal_lengths_gpu, self._screen_centers_gpu,     
                    coverage_scores,      
                    0.5,                 # mask_threshold
                    max_seg_radius_sq,    
                    gaussians_view_2,
                    surfel_extents,      # populated but unused            
                    seg_global_indices,   
                    self._voxel_view_mask,
                    seg_voxel_indices,    
                )

                COVERAGE_THRESH = self.hyperparams.get('COVERAGE_THRESH', 0.5)
                
                boundary_bleeders = coverage_scores < COVERAGE_THRESH
                is_segmented[seg_idx[boundary_bleeders]] = False

            #Build global mask
            global_segmented_mask = torch.zeros(N_total, dtype=torch.bool, device=self.device)
            clean_mask = torch.zeros(xyz.shape[0], dtype=torch.bool, device=self.device)
            clean_mask[inside_mask] = is_segmented
            global_segmented_mask[valid_splat_mask] = clean_mask

            #Build per-Gaussian color override for occlusion-aware mask rendering:
            # segmented white [1, 1, 1] (will appear bright in mask render)
            # non segmented _ black [0, 0, 0] (won't contribute to mask)
            seg_colors = torch.zeros(N_total, 3, dtype=torch.float32, device=self.device)
            seg_colors[global_segmented_mask] = 1.0
            self.seg_override_color = seg_colors # [N, 3], stored for render()
                
    def render(self, width, height,
               spp=1,
               downscale=1,
               linear=False,
               render_depth=False,
               render_density=False
               ):

        downscale = 1 #reducing resolution lead to artifact
        
        W, H = int(width * downscale), int(height * downscale)

        if self.centroid_view and self.c2w is not None and not self.is_segment:
            pose_w2c = self.c2w
            self.c2w = None
        elif hasattr(self, 'fibonacci_active') and self.fibonacci_active and self.fibonacci_current_w2c is not None:
            pose_w2c = self.fibonacci_current_w2c
        else:
            pose_w2c = self.gs_cam.pose#np.linalg.inv(self.orbit_to_c2w(self.yaw, self.pitch,self.scale, self.look_at))

        #Create the lightweight camera
        minicam = self._make_minicam(pose_w2c, W, H)

        #Render using the official  2DGS pipeline
        c2w = np.linalg.inv(pose_w2c)
        self.pipe.cumulative_weight = float(self.hyperparams.get('cumulative_weight', 0.75))

        record_render = getattr(self, 'timing_record_render', False)
        with torch.no_grad():
            if record_render:
                ev_s = torch.cuda.Event(enable_timing=True)                                                                     
                ev_e = torch.cuda.Event(enable_timing=True)                                                                     
                ev_s.record()
                result = gs_render(minicam, self.gaussians, self.pipe, self.bg_color, compute_depth_maps=True)
                ev_e.record()                                                                                                   
                torch.cuda.synchronize()                                                                                         
                dt_ms = ev_s.elapsed_time(ev_e)                                                                               
                if getattr(self, 'timing', None) is not None:                                                                    
                    self.timing.record('render', dt_ms)                                                                         
                self.timing_record_render = False  # one-shot
            else:
                result = gs_render(minicam, self.gaussians, self.pipe, self.bg_color, compute_depth_maps=True)
        
        img = result["render"].permute(1, 2, 0).clamp(0, 1).cpu().numpy() # [H, W, 3]


        #Exttract Depth from the processed allmap (surf_depth)
        surf_depth = result["surf_depth"] #[1, H, W]       
        depth = surf_depth.permute(1, 2, 0) # [H, W , 1]
        raw_depth = result["depth_range_max"]
        raw_depth = raw_depth.permute(1, 2, 0) # [H, W, 1]
        depth = depth[..., 0].cpu().numpy()
        raw_depth = raw_depth.cpu().numpy()        
        
        # ---- Segmentation overlay ----
        mask = None
        if self.is_segment and hasattr(self, 'seg_override_color'):
            # Render once more with override_color: segmented=white, non-segmented=black.
            # All Gaussians keep their true opacities _ correct occlusion ordering.
            black_bg = torch.zeros(3, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                seg_result = gs_render(minicam, self.gaussians, self.pipe,
                                bg_color=black_bg,
                                override_color=self.seg_override_color,
                                compute_depth_maps=False)
                
            masked_img = seg_result.get("render", None)
            if masked_img is not None:
                mask = masked_img.cpu().numpy()  # [3, H, W]
               
                mask[mask < 0.1] = 0
                mask[mask !=0 ] = 1
                mask = mask[0, :, :]
            else:
                #Fallback: use depth > 0 as proxy for visible regions
                mask = (depth > 0.001).astype(np.float32)
            

        rgba_clean = np.concatenate([img, np.ones_like(img[..., :1])], axis=-1)
        density = np.zeros_like(depth)

        overlay_img = img.copy()
        if self.is_segment and mask is not None:
            mask_bool = mask > 0
            overlay_alpha = 0.6
            overlay_color = np.array([0.0, 1.0, 1.0])  #orange
            overlay_img[mask_bool] = (
                img[mask_bool] * overlay_alpha + (1 - overlay_alpha) * overlay_color
            )        
        rgba_overlay = np.concatenate([overlay_img, np.ones_like(overlay_img[...,:1])], axis=-1)
        
        return (rgba_clean, raw_depth, depth, density, mask, rgba_overlay)