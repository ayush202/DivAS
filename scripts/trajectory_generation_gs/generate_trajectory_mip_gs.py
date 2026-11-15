"""
MIP-NeRF 360 ring trajectory for the 2DGS (GS) backbone.

Writes a `trajectory.json` whose entries are 4x4 COLMAP W2C matrices.
2DGS on mip scenes lives in raw COLMAP world coordinates (no
nerf_matrix_to_ngp permutation), so we generate a 360-deg ring directly
in that frame using the trained cameras' centers and average up.

Orbit positions are novel views; training cameras are only used to
estimate scene center / radius / up.
"""

import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GS_PATH = os.path.abspath(os.path.join(HERE, "../../../2d-gaussian-splatting"))
if GS_PATH not in sys.path:
    sys.path.insert(0, GS_PATH)

from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from scene.gaussian_model import GaussianModel

# ============ CONFIG ============
WORKSPACE      = "../2d-gaussian-splatting/output/360_scenes/bonsai"
N_FRAMES       = 120
ELEVATION_DEG  = 0
RADIUS_SCALE   = 0.75
OUT_PATH       = "trajectory_files/GS/bonsai/trajectory_mip_gs.json"
# ================================


def colmap_lookat_w2c(camPos, target, worldUp):
    fwd = target - camPos; fwd /= np.linalg.norm(fwd) + 1e-10
    right = np.cross(fwd, worldUp); right /= np.linalg.norm(right) + 1e-10
    down  = np.cross(fwd, right);   down  /= np.linalg.norm(down)  + 1e-10
    R_c2w = np.stack([right, down, fwd], axis=1)
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ camPos
    w2c = np.eye(4, dtype=np.float32); w2c[:3, :3] = R_w2c; w2c[:3, 3] = t_w2c
    return w2c


def closestPointToRays(origins, dirs):
    I = np.eye(3); A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in zip(origins, dirs):
        d = d / (np.linalg.norm(d) + 1e-10)
        R = I - np.outer(d, d); A += R; b += R @ o
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return origins.mean(0)


def loadTrainCams(workspace):
    sys.argv = [sys.argv[0], "--model_path", workspace]
    parser = ArgumentParser()
    mp = ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test",  action="store_true")
    parser.add_argument("--skip_mesh",  action="store_true")
    parser.add_argument("--quiet",      action="store_true")
    args = get_combined_args(parser)
    g = GaussianModel(mp.extract(args).sh_degree)
    scene = Scene(mp.extract(args), g, load_iteration=args.iteration, shuffle=False)
    cams = scene.getTrainCameras()

    origins, fwds, downs = [], [], []
    for c in cams:
        w2c = c.world_view_transform.T.cpu().numpy()
        R = w2c[:3, :3]; t = w2c[:3, 3]
        origins.append(-R.T @ t)
        fwds.append(R.T @ np.array([0, 0, 1], dtype=np.float32))   # cam +Z = forward
        downs.append(R.T @ np.array([0, 1, 0], dtype=np.float32))  # cam +Y = down
    origins = np.stack(origins).astype(np.float32)
    fwds    = np.stack(fwds).astype(np.float32)
    avgDown = np.mean(np.stack(downs), axis=0); avgDown /= np.linalg.norm(avgDown)
    return origins, fwds, avgDown


def main():
    origins, fwds, avgDown = loadTrainCams(WORKSPACE)
    center = closestPointToRays(origins, fwds).astype(np.float32)
    radius = float(np.mean(np.linalg.norm(origins - center, axis=1)) * RADIUS_SCALE)
    print(f"[INFO] center={center}  radius={radius:.3f}")

    # Orbit plane orthogonal to the world up axis (= opposite of avgDown).
    up = -avgDown
    helper = np.array([1, 0, 0], dtype=np.float32)
    if abs(np.dot(helper, up)) > 0.9:
        helper = np.array([0, 1, 0], dtype=np.float32)
    e1 = np.cross(up, helper); e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    poses = []
    for i in range(N_FRAMES):
        th = 2 * np.pi * i / N_FRAMES
        camPos = center + radius * (np.cos(th) * e1 + np.sin(th) * e2) \
                        + radius * np.sin(np.radians(ELEVATION_DEG)) * up
        w2c = colmap_lookat_w2c(camPos.astype(np.float32), center, up)
        poses.append(w2c.tolist())

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"trajectory": poses}, f, indent=2)
    print(f"[OK] Wrote {len(poses)} W2C poses to {OUT_PATH}")


if __name__ == "__main__":
    main()
