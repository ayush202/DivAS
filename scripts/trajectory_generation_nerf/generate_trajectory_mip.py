import os
import json
import tqdm
import numpy as np
import torch

from files.provider import center_poses, nerf_matrix_to_ngp
from files.colmap_utils import read_cameras_binary, read_images_binary, read_points3d_binary

DATA_TYPE = 'mip'          # 'llff' or 'mip'
DATASET_PATH = "../datasets/360_scenes/bonsai" # Path to your dataset
OUT_DIR = "trajectory_files"       # Output folder
N_FRAMES = 120             # Total frames in video
ELEVATION_DEG = 0          # Elevation angle (0 = horizontal ring)
RADIUS_SCALE = 0.75         # M

def get_mip_poses(root_path, downscale=1):
    """
    Replicates the MIP-NeRF 360 data loading and normalization logic 
    from provider.py to get the scene's normalized coordinate system.
    """
    colmap_path = None
    candidate_paths = [
        os.path.join(root_path, "colmap_sparse", "0"),
        os.path.join(root_path, "sparse", "0"),
        os.path.join(root_path, "colmap"),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            colmap_path = path
            break
    
    if colmap_path is None:
        raise ValueError(f"Cannot find colmap sparse output under {root_path}")

    # Read Colmap Data
    imdata = read_images_binary(os.path.join(colmap_path, "images.bin"))
    imkeys = np.array(sorted(imdata.keys()))
    
    poses = []
    for k in imkeys:
        P = np.eye(4, dtype=np.float64)
        P[:3, :3] = imdata[k].qvec2rotmat()
        P[:3, 3] = imdata[k].tvec
        poses.append(P)
    
    # Convert World-to-Cam to Cam-to-World
    poses = np.linalg.inv(np.stack(poses, axis=0)) 

    # Read Points (needed for centering)
    ptsdata = read_points3d_binary(os.path.join(colmap_path, "points3D.bin"))
    ptskeys = np.array(sorted(ptsdata.keys()))
    pts3d = np.array([ptsdata[k].xyz for k in ptskeys])

    # 1. Center Poses (aligns mean "up" to +Z and centers scene)
    poses, pts3d, _ = center_poses(poses, pts3d, enable_cam_center=True)

    # 2. MIP-NeRF 360 Specific Permutations (from provider.py)
    poses[:, :3, 1:3] *= -1
    poses = poses[:, [1, 0, 2, 3], :]
    poses[:, 2] *= -1

    # 3. Auto-Scale
    poses[:, :3, 3] *= 0.33

    return poses

def get_look_at_point(poses):
    """
    Calculates the look-at point by finding the point of closest
    intersection to all camera rays.
    """
    # poses: [N, 4, 4]
    origins = poses[:, :3, 3]
    directions = poses[:, :3, 2] # +Z is forward in MIP-NeRF/COLMAP convention

    # This finds the point P that minimizes the sum of squared distances
    # to each line defined by an origin O and direction D.
    # It solves the linear system: (Σ(I - D*D^T)) * P = Σ(I - D*D^T) * O
    I = np.identity(3)
    A = np.zeros((3, 3))
    b = np.zeros(3)

    for o, d in zip(origins, directions):
        d = d / np.linalg.norm(d) # Ensure direction is a unit vector
        R = I - np.outer(d, d)
        A += R
        b += R @ o
    
    try:
        look_at = np.linalg.solve(A, b)
        return look_at
    except np.linalg.LinAlgError:
        print("[WARN] Could not solve for look_at point, defaulting to geometric center.")
        return origins.mean(0)

def look_at(cam, target, up):
    """Constructs a look_at matrix with a specific up vector."""
    forward = (target - cam)
    forward /= np.linalg.norm(forward)

    right = np.cross(forward, up)
    right /= np.linalg.norm(right)

    up2 = np.cross(right, forward)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = right  # Camera Right
    pose[:3, 1] = up2    # Camera Up
    pose[:3, 2] = -forward # Camera Forward (provider.py convention might vary, usually -Z is forward in OpenGL)
    pose[:3, 3] = cam
    
    # NOTE: The 'provider.py' MIP normalization shuffles axes [1, 0, 2, 3]. 
    # If we use standard LookAt, we might need to permute it to match the trained model's expectation.
    # However, standard rendering usually expects a standard camera matrix. 
    # If your render output looks rotated 90 degrees, uncomment the permutation below:
    # pose = pose[[1, 0, 2, 3], :] 
    
    return pose

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if DATA_TYPE == 'mip':
        print(f"Loading MIP-NeRF 360 poses from {DATASET_PATH}...")
        poses = get_mip_poses(DATASET_PATH)
        
        # Calculate scene statistics in the normalized space
        center = get_look_at_point(poses)#np.mean(poses[:, :3, 3], axis=0)# # Should be close to [0,0,0]
        radius = np.mean(np.linalg.norm(poses[:, :3, 3] - center, axis=1)) * RADIUS_SCALE
        center[2] = -0.43
        
        # Important: Use the mean UP vector of the dataset to orient our camera
        # provider.py normalization often aligns World Z with an axis, but permutes camera axes.
        # We trust the dataset's mean camera Y vector as the "Up" reference.
        avg_up = np.array([0,0,1],dtype=np.float32)#np.mean(poses[:, :3, 1], axis=0)
        avg_up /= np.linalg.norm(avg_up)
        
        # Assuming the normalization aligned the "World Up" to Z-axis (before permutations), 
        # we generate a circle in the XY plane.
        print(f"Generating trajectory: Radius={radius:.2f}, Center={center}")


    trajectory_poses = []
    
    # Generate 360 degree circle
    for i in range(N_FRAMES):
        theta = 2 * np.pi * i / N_FRAMES
        
        # Circle in XY plane
        x = radius * np.cos(theta)
        y = radius * np.sin(theta)
        z = radius * np.sin(np.radians(ELEVATION_DEG)) # Slight elevation offset
        
        cam_pos = center + np.array([x, y, z], dtype=np.float32)
        
        # We look at the center, maintaining the dataset's average up vector
        pose = look_at(cam_pos, center, avg_up)
        
        trajectory_poses.append(pose.tolist())

    # Save all poses
    # provider.py expects one JSON file per frame or a single list. 
    # Based on your upload, it seems to handle 1 file = 1 list of poses? 
    # No, provider.py loops over files in 'trajectory_root'. Usually 1 file per trajectory is better, 
    # but your previous code saved 1 file per frame. We will stick to that.
    
    
    out_path = os.path.join(OUT_DIR, f"trajectory.json")
    with open(out_path, "w") as f:
        # Save as a list containing the single pose matrix
        json.dump({"trajectory": trajectory_poses}, f, indent=4)
            
    print(f"Saved {len(trajectory_poses)} frames to {out_path}")

if __name__ == "__main__":
    main()
