"""
LLFF spiral/sweep trajectory for the 2DGS (GS) backbone.

Writes a `trajectory.json` whose entries are 4x4 COLMAP W2C matrices,
consumed by MODE 2 of files/code_files/evaluation.py (the GS branch reads
`w2c = np.array(pose)` directly).

Scene center / radius / up are derived from the trained 2DGS cameras
(loaded via the 2DGS `Scene` class) so the trajectory stays in the same
coordinate frame as the trained representation. The orbit positions
themselves are novel views, not training-camera copies.
"""

import os
import sys
import json
import numpy as np

# Locate the 2DGS repo (same trick as render_adapter.py)
HERE = os.path.dirname(os.path.abspath(__file__))
print(f'HERE: {HERE}')
from files.gsroot import addGsToPath
addGsToPath()

from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from scene.gaussian_model import GaussianModel

# ============ CONFIG ============
WORKSPACE      = "../2d-gaussian-splatting/output/llff/trex"   # --model_path used at train time
N_FRAMES       = 120
OUT_PATH       = "trajectory_files/GS/trex/trajectory_gs.json"

# Spiral parameters (1:1 with NeRF generate_trajectory.py render_path_spiral):
#   rads     = radius * (X_RAD_FACTOR, Y_RAD_FACTOR, Z_RAD_FACTOR)
#   offset_t = ( cos(t),
#                Y_SCALE * sin(t),
#               -sin(zrate*t) * zdelta ) * rads
# Defaults below match the NeRF script exactly.
RADIUS_SCALE   = 1.14    # overall scale on the mean-camera-distance "radius"
ROTATIONS      = 1      # number of full loops over N_FRAMES
ZRATE          = 0.5    # depth-oscillation frequency relative to orbit
ZDELTA         = 0.2    # depth-oscillation amplitude factor
Y_SCALE        = -1.4   # vertical/horizontal swing ratio (sign flips spiral direction)
X_RAD_FACTOR   = 1.0    # horizontal radius multiplier
Y_RAD_FACTOR   = 1.0    # vertical radius multiplier
Z_RAD_FACTOR   = 0.2    # depth radius multiplier
# ================================


def colmap_lookat_w2c(camPos, target, worldUp):
    """COLMAP W2C from a look-at. COLMAP camera: +X right, +Y down, +Z forward."""
    fwd = target - camPos
    fwd /= np.linalg.norm(fwd) + 1e-10
    right = np.cross(fwd, worldUp)
    right /= np.linalg.norm(right) + 1e-10
    down = np.cross(fwd, right)
    down /= np.linalg.norm(down) + 1e-10

    R_c2w = np.stack([right, down, fwd], axis=1)
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ camPos

    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R_w2c
    w2c[:3,  3] = t_w2c
    return w2c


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

    gaussians = GaussianModel(mp.extract(args).sh_degree)
    scene = Scene(mp.extract(args), gaussians, load_iteration=args.iteration, shuffle=False)
    cams = scene.getTrainCameras()

    centers, downs, fwds = [], [], []
    for c in cams:
        # cam.world_view_transform is W2C^T (2DGS convention); transpose to get W2C.
        w2c = c.world_view_transform.T.cpu().numpy()
        R = w2c[:3, :3]
        t = w2c[:3, 3]
        centers.append(-R.T @ t)                                          # world position
        downs.append(R.T @ np.array([0, 1, 0], dtype=np.float32))         # cam +Y in world (down)
        fwds.append(R.T  @ np.array([0, 0, 1], dtype=np.float32))         # cam +Z in world (forward)

    centers = np.stack(centers).astype(np.float32)
    fwdsArr = np.stack(fwds).astype(np.float32)
    avgDown = np.mean(np.stack(downs), axis=0); avgDown /= np.linalg.norm(avgDown)
    avgFwd  = fwdsArr.mean(axis=0);             avgFwd  /= np.linalg.norm(avgFwd)
    return centers, fwdsArr, avgDown, avgFwd


def closestPointToRays(origins, dirs):
    """Least-squares intersection of camera forward rays = scene look-at point."""
    I = np.eye(3); A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in zip(origins, dirs):
        d = d / (np.linalg.norm(d) + 1e-10)
        R = I - np.outer(d, d); A += R; b += R @ o
    try:
        return np.linalg.solve(A, b).astype(np.float32)
    except np.linalg.LinAlgError:
        return origins.mean(0).astype(np.float32)


def main():
    centers, fwds, avgDown, avgFwd = loadTrainCams(WORKSPACE)
    rigCenter    = centers.mean(axis=0)                                    # mean of camera positions
    lookatTarget = closestPointToRays(centers, fwds)                       # actual scene/object point
    radius = float(np.mean(np.linalg.norm(centers - rigCenter, axis=1)) * RADIUS_SCALE)

    avgUp = -avgDown

    # Orthonormal rig basis from the dataset's mean forward / up.
    rigRight = np.cross(avgFwd, avgUp);    rigRight /= np.linalg.norm(rigRight) + 1e-10
    rigUp    = np.cross(rigRight, avgFwd); rigUp    /= np.linalg.norm(rigUp)    + 1e-10
    rigFwd   = avgFwd

    print(f"[INFO] rigCenter={rigCenter}  lookat={lookatTarget}  radius={radius:.3f}")

    # ----------------------------------------------------------------
    # Spiral path -- 1:1 with NeRF render_path_spiral (generate_trajectory.py:119)
    #
    #   offset(t) = ( cos(t),
    #                 Y_SCALE * sin(t),
    #                -sin(zrate * t) * zdelta ) * rads
    #   rads      = radius * (X_RAD_FACTOR, Y_RAD_FACTOR, Z_RAD_FACTOR)
    #   camera   = rigCenter + offset (in the rigRight, rigUp, rigFwd basis)
    #   lookat   = closest-point-to-rays of training cameras (true scene point)
    #
    # The depth term is what makes the path an actual spiral (not just a
    # flat ellipse); zdelta=0.2 / zrate=0.5 is a gentle wobble, matching the
    # supplementary video.
    # ----------------------------------------------------------------
    rads = radius * np.array([X_RAD_FACTOR, Y_RAD_FACTOR, Z_RAD_FACTOR], dtype=np.float32)

    allPoses = []
    for t in np.linspace(0.0, 2.0 * np.pi * ROTATIONS, N_FRAMES):
        dx =  np.cos(t)                          * rads[0]
        dy =  Y_SCALE * np.sin(t)                * rads[1]
        dz = -np.sin(t * ZRATE) * ZDELTA         * rads[2]

        # NeRF's world +Z is "out of the scene" (cameras look -Z), but COLMAP's
        # +Z = rigFwd points INTO the scene, so we negate dz to keep the same
        # "dip toward / away from scene" sense as the NeRF spiral.
        offset = dx * rigRight + dy * rigUp + (-dz) * rigFwd
        camPos = (rigCenter + offset).astype(np.float32)
        w2c = colmap_lookat_w2c(camPos, lookatTarget, avgUp)
        allPoses.append(w2c.tolist())

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"trajectory": allPoses}, f, indent=2)
    print(f"[OK] Wrote {len(allPoses)} W2C poses to {OUT_PATH}")


if __name__ == "__main__":
    main()
