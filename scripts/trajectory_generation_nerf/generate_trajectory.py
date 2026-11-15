'''import os
import json
import numpy as np
from files.provider import nerf_matrix_to_ngp, center_poses

# ============================
# CONFIG (ADJUST AS YOU LIKE)
# ============================
N_FRAMES = 18        # total frames
AZIMUTH_DEG = 15      # left-right sweep
ELEVATION_DEG = 10      # small upward tilt
OUT_DIR = "experiments/exp_14/trajectory_files"   # output folder
DATASET = "../datasets/nerf_llff_data/trex"  # LLFF scene
# ============================

def look_at(cam, target, up=np.array([0,1,0],dtype=np.float32)):
    forward = (target - cam)
    forward /= np.linalg.norm(forward)

    right = np.cross(forward, up)
    right /= np.linalg.norm(right)

    up2 = np.cross(right, forward)

    pose = np.eye(4, dtype=np.float32)
    pose[:3,0] = right
    pose[:3,1] = -up2
    pose[:3,2] = forward
    pose[:3,3] = cam
    return pose

def main():
    # Create output directory
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load LLFF transforms inside SANeRF-HQ coordinate system
    with open(f"{DATASET}/transforms.json", "r") as f:
        tf = json.load(f)

    poses = []
    for fr in tf["frames"]:
        m = np.array(fr["transform_matrix"], dtype=np.float32)
        pose = nerf_matrix_to_ngp(m, scale=0.33)
        
        poses.append(pose)

    poses = np.stack(poses)

    camera_centers = poses[:, :3, 3]
    center = np.array([0,0,0], dtype=np.float32)#camera_centers.mean(axis=0)#
    
    radius = 1.14#np.mean(np.linalg.norm(camera_centers - center, axis=1))
    print(f'radius {radius}')

    

    # Angle sweep
    phi_max = np.radians(AZIMUTH_DEG)
    theta_max = np.radians(ELEVATION_DEG)

    phi_vals = np.concatenate([
            np.linspace(-phi_max, phi_max, N_FRAMES//2, endpoint=False),
            np.linspace(phi_max, -phi_max, N_FRAMES//2)
        ])
    theta_vals = np.concatenate([
            np.linspace(-theta_max, theta_max, N_FRAMES//2, endpoint=False),
            np.linspace(theta_max, -theta_max, N_FRAMES//2)
        ])

    all_poses = []

    for phi, theta in zip(phi_vals, theta_vals):
        offset = np.array([
            radius * np.cos(theta) * np.sin(phi),
            radius * np.sin(theta),
            radius * np.cos(theta) * np.cos(phi)
        ], dtype=np.float32)

        cam = center + offset
        pose = look_at(cam, center)
        all_poses.append(pose.tolist())

    # Save ALL poses in ONE json file
    out_path = os.path.join(OUT_DIR, "trajectory.json")
    with open(out_path, "w") as f:
        json.dump({"trajectory": all_poses}, f, indent=2)

    print("Saved all poses to:", out_path)
if __name__ == "__main__":
    main()
'''

import os
import json
import numpy as np
from files.provider import nerf_matrix_to_ngp

# ============================
# CONFIG
# ============================
N_FRAMES = 120
OUT_DIR = "experiments/exp_14/trajectory_files"
DATASET = "../datasets/nerf_llff_data/trex"

LLFF_SCALE = 0.33   # <<< MUST MATCH your training auto-scale
ZRATE = 0.5
ROTATIONS = 1

def normalize(v):
    return v / np.linalg.norm(v)

def viewmatrix(z, up, pos):
    # same as NeRF's viewmatrix
    x = normalize(np.cross(up, z))
    y = normalize(np.cross(z, x))
    m = np.stack([-x, y, -z, pos], axis=1)
    return m

def render_path_spiral(c2w_mean, up, rads, focal, zdelta, zrate, rots, N):
    render_poses = []
    for t in np.linspace(0, 2 * np.pi * rots, N):
        offset = np.array([
            np.cos(t),
            -1.4 * np.sin(t),
            -np.sin(t * zrate) * zdelta
        ]) * rads

        cam = c2w_mean[:3, 3] + offset

        # Look direction
        z = normalize(cam - np.array([0, 0, 0]))
        pose = viewmatrix(z, up, cam)
        render_poses.append(pose)

    return render_poses


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(f"{DATASET}/transforms.json", "r") as f:
        tf = json.load(f)

    # Load + convert LLFF poses EXACTLY like training
    poses = []
    for fr in tf["frames"]:
        m = np.array(fr["transform_matrix"], dtype=np.float32)
        pose = nerf_matrix_to_ngp(m, scale=LLFF_SCALE)
        poses.append(pose)

    poses = np.stack(poses)

    # Compute center, up vector, focal
    camera_centers = poses[:, :3, 3]
    c2w_mean = poses.mean(axis=0)
    up = normalize(poses[:, :3, 1].sum(axis=0))

    radius = np.mean(np.linalg.norm(camera_centers - c2w_mean[:3, 3], axis=1))
    focal = radius * 0.8

    rads = np.array([radius, radius, radius * 0.2])

    print("radius =", radius)
    print("focal =", focal)

    # Generate spiral
    spiral = render_path_spiral(
        c2w_mean, up, rads, focal, zdelta=0.2,
        zrate=ZRATE, rots=ROTATIONS, N=N_FRAMES
    )

    # Save poses
    out_path = os.path.join(OUT_DIR, "trajectory.json")
    with open(out_path, "w") as f:
        json.dump({"trajectory": [p.tolist() for p in spiral]}, f, indent=2)

    print(f"[OK] Saved: {out_path}")


if __name__ == "__main__":
    main()


