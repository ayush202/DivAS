#!/usr/bin/env python3              
"""                                 
Evaluation launcher _ switch backbone & experiment params here.           
Run from the repository root:
    python scripts/eval.py                         # NeRF defaults
    python scripts/eval.py --backbone 2dgs         # 2DGS defaults
    python scripts/eval.py --backbone 2dgs --save_overlay --mask_threshold 0.5
"""
import subprocess
import sys
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The data type decides which hash grid encoder is loaded (same as scripts/run_gui_nerf.sh).
ENCODER_DIRS = {"llff": "LLFF_encoder", "mip": "MIP_encoder"}

# ================================================================                                                                                     
#  EXPERIMENT CONFIGURATION _ edit these for each experiment              
# ================================================================ 

# --- Backbone selection ---        
BACKBONE = "2dgs"           # "nerf" or "2dgs"                              

# --- Paths ---                     
DATASET_PATH = "../3D_Segmentation/datasets/360_scenes/garden"                             
NERF_WORKSPACE = "../3D_Segmentation/torch-ngp/experiments/360_scenes/garden/exp_2" 
GS_WORKSPACE = "../3D_Segmentation/2d-gaussian-splatting/output/360_scenes/garden"    # Change to your 2DGS output path    

# --- Resolution ---                
NERF_H, NERF_W = 3361, 5187          # NeRF native resolution             
GS_H, GS_W = 3361, 5187          # 0 = use training resolution from checkpoint                                                                     

# --- Mask threshold ---            
NERF_MASK_THRESHOLD = 0.1           
GS_MASK_THRESHOLD = 0.1             # Raise to 0.5 if you see bleeding   

# --- NeRF-specific ---             
CUMULATIVE_WEIGHT = 0.75            
DATA_TYPE = "mip"                    # "llff", "mip"         

# --- Trajectory (set to None to render test views instead) ---           
RENDER_TRAJECTORY = None#"trajectory_files/GS/bonsai/trajectory_mip_gs.json"           # e.g., "path/to/trajectory.json"   

# --- Extra outputs ---             
SAVE_OVERLAY = False                
SAVE_RGB = False                    

# ================================================================

def readTrainDataType(workspace):
    """Return data_type from the NeRF workspace args.txt, or None if it is not there."""
    argsPath = os.path.join(workspace, 'args.txt')
    if not os.path.exists(argsPath):
        return None
    with open(argsPath, 'r') as f:
        for line in f:
            if line.startswith('data_type: '):
                return line.split(': ', 1)[1].strip()
    return None


def buildEnv(dataType):
    """Put the encoder folder, its gridencoder kernel and the repository root on PYTHONPATH."""
    encoderDir = os.path.join(REPO_ROOT, ENCODER_DIRS[dataType])
    paths = [encoderDir, os.path.join(encoderDir, 'gridencoder'), REPO_ROOT]
    env = os.environ.copy()
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    return env


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Eval launcher")
    parser.add_argument('--backbone', type=str, default=BACKBONE, choices=['nerf', '2dgs'])
    parser.add_argument('--mask_threshold', type=float, default=None)
    parser.add_argument('--save_overlay', action='store_true', default=SAVE_OVERLAY)                                                                   
    parser.add_argument('--save_rgb', action='store_true', default=SAVE_RGB)                                                                           
    parser.add_argument('--render_trajectory', type=str, default=RENDER_TRAJECTORY)    
    parser.add_argument('--seg_checkpoint', type=str, default=None)                                                                
    parser.add_argument('--H', type=int, default=None)                    
    parser.add_argument('--W', type=int, default=None)
    parser.add_argument('--data_type', type=str, default=DATA_TYPE, choices=list(ENCODER_DIRS))
    args = parser.parse_args()

    backbone = args.backbone
    dataType = args.data_type

    # A wrong encoder fails later with a kernel argument mismatch, so stop early with a clear message.
    if backbone == 'nerf':
        trainDataType = readTrainDataType(NERF_WORKSPACE) or 'llff'  # evaluation.py uses llff when args.txt has no data_type
        if trainDataType != dataType:
            sys.exit(f"[eval.py] DATA_TYPE is '{dataType}' but {NERF_WORKSPACE}/args.txt was trained "
                     f"with '{trainDataType}'. Set DATA_TYPE (or --data_type) to '{trainDataType}'.")

    if backbone == 'nerf':
        workspace = NERF_WORKSPACE
        H = args.H if args.H else NERF_H
        W = args.W if args.W else NERF_W                                  
        threshold = args.mask_threshold if args.mask_threshold is not None else NERF_MASK_THRESHOLD                                                    
    else:                           
        workspace = GS_WORKSPACE    
        H = args.H if args.H else GS_H                                    
        W = args.W if args.W else GS_W                                    
        threshold = args.mask_threshold if args.mask_threshold is not None else GS_MASK_THRESHOLD
    
    # Build the command             
    eval_script = os.path.join(REPO_ROOT, 'files', 'code_files', 'evaluation.py')
    cmd = [                         
        sys.executable, eval_script,
        DATASET_PATH,               
        "--workspace", workspace,   
        "--backbone", backbone,     
        "--mask_threshold", str(threshold),                               
        "--cumulative_weight", str(CUMULATIVE_WEIGHT),                    
    ]

    if H > 0:                       
        cmd.extend(["--H", str(H)]) 
    if W > 0:                       
        cmd.extend(["--W", str(W)]) 

    if args.seg_checkpoint:
          cmd.extend(["--seg_checkpoint", args.seg_checkpoint])

    traj = args.render_trajectory   
    if traj:                        
        cmd.extend(["--render_trajectory", traj])                         
                                    
    if args.save_overlay:           
        cmd.append("--save_overlay")                                      
    if args.save_rgb:               
        cmd.append("--save_rgb")    

    env = buildEnv(dataType)

    print(f"[eval.py] Backbone: {backbone}")
    print(f"[eval.py] Encoder:  {ENCODER_DIRS[dataType]} (data type '{dataType}')")
    print(f"[eval.py] Command:  {' '.join(cmd)}")
    print("=" * 60)

    subprocess.run(cmd, check=True, env=env)

if __name__ == '__main__':
    main()