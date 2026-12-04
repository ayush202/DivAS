import torch
import argparse
import numpy as np
import json
import cv2
import os
import sys
import math

from files.utils import *

def run_nerf_evaluation(opt):
    from files.provider import NeRFDataset, nerf_matrix_to_ngp
    
    from files.network import NeRFNetwork
    from files.code_files.helper import RenderMode

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    #Load training options from the saved args.txt
    train_opt_path = os.path.join(opt.workspace, 'args.txt')
    if not os.path.exists(train_opt_path):
        raise FileNotFoundError(f"Could not find training args at {train_opt_path}")

    class DummyOpt:
        pass

    train_opt = DummyOpt()
    with open(train_opt_path, 'r') as f:
        for line in f.readlines():
            line = line.strip()
            if not line or ': ' not in line:
                continue

            key, val = line.split(': ', 1)

            # Handle booleans
            if val.lower() == 'true':
                setattr(train_opt, key, True)
            elif val.lower() == 'false':
                setattr(train_opt, key, False)
            # Handle list-like strings (for 'offset')
            elif val.startswith('[') and val.endswith(']'):
                try:
                    # Use json.loads for safe parsing and ensure float32
                    parsed_list = [np.float32(x) for x in json.loads(val)]
                    setattr(train_opt, key, parsed_list)
                except (json.JSONDecodeError, ValueError):
                    # Fallback to string if parsing fails
                    setattr(train_opt, key, val)
            # Handle all other numbers (positive, negative, int, float)
            else:
                try:
                    # Convert to float32 first
                    num_val = np.float32(val)
                    # If it's a whole number, store as int
                    if num_val == int(num_val):
                        setattr(train_opt, key, int(num_val))
                    else:
                        setattr(train_opt, key, num_val)
                except ValueError:
                    # If all number conversions fail, it's a string
                    setattr(train_opt, key, val)

    #Set some arguments
    train_opt.cumulative_weight = opt.cumulative_weight

    # Paths in args.txt are relative to the folder used for training, so use the dataset path given here.
    train_opt.path = opt.path
    if opt.test_view_path is not None:
        train_opt.test_view_path = opt.test_view_path
    elif getattr(train_opt, 'test_view_path', None):
        train_opt.test_view_path = os.path.join(opt.path, os.path.basename(train_opt.test_view_path))
    if not hasattr(train_opt, 'data_type'):
        train_opt.data_type = 'llff'
        train_opt.contract = False
    
    if hasattr(train_opt, 'num_steps_list'):
        train_opt.num_steps_list = [int(x) for x in train_opt.num_steps_list]
    
    #Instantiate the model with the same parameters used for training
    nerf_model = NeRFNetwork(
        encoding="hashgrid",
        bound=train_opt.bound,
        cuda_ray=train_opt.cuda_ray,
        density_scale=1,
        min_near=train_opt.min_near,
        density_thresh=train_opt.density_thresh,
        bg_radius=train_opt.bg_radius,
        is_fp16=train_opt.fp16,
        opt=train_opt
    )


    #Instantiate a trainer to handle checkpoint loading
    optimizer = torch.optim.Adam(nerf_model.get_params(train_opt.lr), eps=1e-15)
    # decay to 0.1 * init_lr at last iter step
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda iter: 0.1 ** min(iter / train_opt.iters, 1))
    trainer = Trainer(name='ngp', opt=train_opt, model=nerf_model, device=device, workspace=opt.workspace, fp16=train_opt.fp16, optimizer=optimizer, lr_scheduler=scheduler)
    trainer.load_checkpoint()
    trainer.model.eval()
    trainer.model.set_render_segment(True, device)

    #Load the saved segmentation data (grid and bitfield)
    data_path = os.path.join(opt.workspace, 'checkpoints', 'segmentation_data.pt')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Could not find segmentation data.pt in {data_path}")
    
    segmentation_data = torch.load(data_path)

    #Assign the segmentation grid and the pre-computed bitfield directly to the model
    trainer.model.segmentation_grid = segmentation_data['grid'].to(device)
    trainer.model.segmentation_bitfield = segmentation_data['bitfield'].to(device)
    print(f"[*] Successfully loaded NeRF model, segmentation grid, and bitfield.")

    # Create the 'results' directory inside the workspace
    output_dir = os.path.join(opt.workspace, 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    #--- Load the Target Camera View ---
    if train_opt.data_type == 'llff' and opt.test_view_path is None and opt.render_trajectory is None:
        print(f"[*] Loading view {opt.view_index} from validation set.")

        val_transform_path = os.path.join(opt.path, 'transforms_val.json')
        print(f'val_transform_path {val_transform_path}')
        if not os.path.exists(val_transform_path):
            raise FileNotFoundError(f"Could not find transforms_val.json in {val_transform_path}")
        
        with open(val_transform_path, 'r') as f:
            val_data = json.load(f)
        
        frame = val_data['frames'][opt.view_index]
        c2w = np.array(frame['transform_matrix'], dtype=np.float32)
        print(f'scale {train_opt.scale} {type(train_opt.scale)} offset {train_opt.offset} {type(train_opt.offset)}')
        
        c2w = nerf_matrix_to_ngp(c2w, scale=train_opt.scale, offset=train_opt.offset)

        H_train = val_data['h']
        W_train = val_data['w']
        fl_x = val_data['fl_x'] * (opt.W / W_train)
        fl_y = val_data['fl_y'] * (opt.H / H_train)
        cx = val_data['cx'] * (opt.W / W_train)
        cy = val_data['cy'] * (opt.H / H_train)
        intrinsics = np.array([fl_x, fl_y, cx, cy], dtype=np.float32)
       
        #Get the original image filename to create a corresponding mask filename
        original_filename = os.path.basename(frame['file_path'])
        base_name, ext = os.path.splitext(original_filename)
        mask_filename = f"{base_name}_mask.png"
        output_path = os.path.join(output_dir, mask_filename)

        #--- Render the view ---

        with torch.no_grad():
            output = trainer.test_gui(
                pose=c2w,
                intrinsics=intrinsics,
                H=opt.H,
                W=opt.W,
                render_mode=RenderMode.BINARY_MASK,
                spp=1
            )

            grayscale_mask_image = output['image']

            #Save RGB image
            '''img = output['image']
            out = (img * 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            cv2.imwrite(output_path, out)
            print(f"Saved mask: {output_path}")'''

            # --- Save the output mask ---
            mask = grayscale_mask_image[..., 0] # Extract one channel
            print(f'mask min {mask.min()} max {mask.max()} mean {mask.mean()} std {mask.std()}')
            binary_mask = (mask > 0.1).astype(np.uint8) * 255 # Threshold to create binary mask mask * 255
            cv2.imwrite(output_path, binary_mask)

            # --- Save the overlay image---
            '''img = output['image']
            mask = output['mask']
            mask_bool = (mask > 0.1) 
            overlay_img = img.copy()
            #Overlay param
            overlay_alpha = 1
            overlay_color = np.array([0.96,0.29,0.64], dtype=np.float32)

            overlay_img[mask_bool] = (
                img[mask_bool] * overlay_alpha + 
                (1 - overlay_alpha) * overlay_color
            )
            overlay_img[~mask_bool] = np.array([1,1,1], dtype=np.float32)
            out = (overlay_img * 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            cv2.imwrite(output_path, out)
            print(f"Saved mask: {output_path}")'''
    
    elif train_opt.data_type == 'llff' and opt.render_trajectory is not None:
        traj_path = opt.render_trajectory
        if not os.path.exists(traj_path):
            raise FileNotFoundError(f"Trajectory file not found: {traj_path}")

        # Load trajectory JSON (all poses in one file)
        with open(traj_path, "r") as f:
            traj = json.load(f)

        poses_list = traj["trajectory"]
        print(f"[*] Loaded {len(poses_list)} poses from trajectory.")

        val_transform_path = os.path.join(opt.path, 'transforms_val.json')
        if not os.path.exists(val_transform_path):
            raise FileNotFoundError(f"Could not find transforms_val.json in {val_transform_path}")
        
        with open(val_transform_path, 'r') as f:
            val_data = json.load(f)
        
        H_train = val_data['h']
        W_train = val_data['w']
        fl_x = val_data['fl_x'] * (opt.W / W_train)
        fl_y = val_data['fl_y'] * (opt.H / H_train)
        cx = val_data['cx'] * (opt.W / W_train)
        cy = val_data['cy'] * (opt.H / H_train)
        intrinsics = np.array([fl_x, fl_y, cx, cy], dtype=np.float32)
        print(f'intrinsics {intrinsics}')


        output_dir = os.path.join(opt.workspace, 'trajectory_output')
        os.makedirs(output_dir, exist_ok=True)

        for i, pose in enumerate(poses_list):

            pose = np.array(pose, dtype=np.float32)  # DIRECT c2w (no extra transforms)
            #pose = nerf_matrix_to_ngp(pose, scale=train_opt.scale, offset=train_opt.offset)

            # Render mask
            with torch.no_grad():
                output = trainer.test_gui(
                    pose=pose,
                    intrinsics=intrinsics,
                    H=opt.H,
                    W=opt.W,
                    render_mode=RenderMode.BINARY_MASK,
                    spp=1
                )

            # Save mask
            grayscale = output["image"][..., 0]
            binary_mask = (grayscale > 0.1).astype(np.uint8) * 255

            out_name = f"{i:05d}_mask.png"
            output_path = os.path.join(output_dir, out_name)
            cv2.imwrite(output_path, binary_mask)

            #Save RGB image
            '''img = output['image']
            out = (img * 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            cv2.imwrite(output_path, out)
            print(f"Saved mask: {output_path}")'''

            #Save Overlay image
            '''img = output['image']
            mask = output['mask']
            mask_bool = (mask > 0.1) 
            overlay_img = img.copy()
            #Overlay param
            overlay_alpha = 1.0
            overlay_color = np.array([0,1,0], dtype=np.float32)

            overlay_img[mask_bool] = (
                img[mask_bool] * overlay_alpha + 
                (1 - overlay_alpha) * overlay_color
            )
            overlay_img[~mask_bool] = np.array([1,1,1], dtype=np.float32)
            out = (overlay_img * 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            cv2.imwrite(output_path, out)
            print(f"Saved mask: {output_path}")
 
        print(f"[INFO] Rendered {len(poses_list)} trajectory frames.")'''
    
    elif train_opt.data_type == 'mip' and opt.render_trajectory is not None:
        traj_path = opt.render_trajectory
        if not os.path.exists(traj_path):
            raise FileNotFoundError(f"Trajectory file not found: {traj_path}")

        # Load trajectory JSON (all poses in one file)
        with open(traj_path, "r") as f:
            traj = json.load(f)

        poses_list = traj["trajectory"]
        print(f"[*] Loaded {len(poses_list)} poses from trajectory.")

        mip_dataset = NeRFDataset(train_opt, device=device, type='val')
        intrinsics = mip_dataset.intrinsics.cpu().numpy().mean(axis=0) # (4, )


        #print(f'pose {pose}')

        H_train, W_train = mip_dataset.H, mip_dataset.W
        #Compute scale factors
        scale_H = opt.H / H_train
        scale_W = opt.W / W_train

        #Adjust intrinsics for new resolution
        scaled_intr = intrinsics.copy()
        scaled_intr[0] *= scale_W # fx
        scaled_intr[1] *= scale_H # fy
        scaled_intr[2] *= scale_W # cx
        scaled_intr[3] *= scale_H # cy

        output_dir = os.path.join('./', 'trajectory_output')
        os.makedirs(output_dir, exist_ok=True)

        for i, pose in enumerate(poses_list):
            pose = np.array(pose, dtype=np.float32)  # DIRECT c2w (no extra transforms)
            #pose = nerf_matrix_to_ngp(pose, scale=train_opt.scale, offset=train_opt.offset)

            # Render mask
            with torch.no_grad():
                output = trainer.test_gui(
                    pose=pose,
                    intrinsics=scaled_intr,
                    H=opt.H,
                    W=opt.W,
                    render_mode=RenderMode.OVERLAY_MASK,
                    spp=1
                )
            
            out_name = f"{i:05d}_mask.png"
            output_path = os.path.join(output_dir, out_name)

            '''grayscale_mask_image = output['image']
                
            # --- Save the output mask ---
            mask = grayscale_mask_image[..., 0] # Extract one channel
            #print(f'mask min {mask.min()} max {mask.max()} mean {mask.mean()} std {mask.std()}')
            binary_mask = (mask > 0.1).astype(np.uint8) * 255# Threshold to create binary mask mask * 255
            cv2.imwrite(output_path, binary_mask)'''

            #Save RGB image
            '''img = output['image']
            out = (img * 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            cv2.imwrite(output_path, out)
            print(f"Saved mask: {output_path}")'''

            #Save Overlay image
            img = output['image']
            mask = output['mask']
            mask_bool = (mask > 0.1) 
            overlay_img = img.copy()
            #Overlay param
            overlay_alpha = 0.7
            overlay_color = np.array([0,1,0], dtype=np.float32)

            overlay_img[mask_bool] = (
                img[mask_bool] * overlay_alpha + 
                (1 - overlay_alpha) * overlay_color
            )
            #overlay_img[~mask_bool] = np.array([1,1,1], dtype=np.float32)
            out = (overlay_img * 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            cv2.imwrite(output_path, out)
            print(f"Saved mask: {output_path}")
    
    elif train_opt.data_type == 'mip':
        print(f'inside mip dataset evaluation')
        mip_dataset = NeRFDataset(train_opt, device=device, type='val')
        
        # ----- Loop over test views -----
        with open(train_opt.test_view_path, 'r') as f:
            val_data = json.load(f)
            test_views = val_data['test_view_list']
        
        #datset.imgnames contains all loaded image names in order
        imgname_to_index = {os.path.basename(k)[:-4]:i for i,k in enumerate(mip_dataset.img_names)}

        for view_name in test_views:
            idx = imgname_to_index[view_name]
            if idx is None:
                print(f"View {view_name} not found in dataset.imgnames! Skipping.")
                continue
            
            pose = mip_dataset.poses[idx].cpu().numpy()
            intrinsics = mip_dataset.intrinsics[idx].cpu().numpy() # (4, )


            #print(f'pose {pose}')

            H_train, W_train = mip_dataset.H, mip_dataset.W
            #Compute scale factors
            scale_H = opt.H / H_train
            scale_W = opt.W / W_train

            #Adjust intrinsics for new resolution
            scaled_intr = intrinsics.copy()
            scaled_intr[0] *= scale_W # fx
            scaled_intr[1] *= scale_H # fy
            scaled_intr[2] *= scale_W # cx
            scaled_intr[3] *= scale_H # cy
            
            #--- Render the view ---

            with torch.no_grad():
                output = trainer.test_gui(
                    pose=pose,
                    intrinsics=scaled_intr,
                    H=opt.H,
                    W=opt.W,
                    render_mode=RenderMode.BINARY_MASK,
                    spp=1
                )

                img_file = mip_dataset.img_names[idx]
                mask_name = f"{os.path.basename(img_file)[:-4]}_mask.png"
                output_path = os.path.join(output_dir, mask_name)

                grayscale_mask_image = output['image']
                

                # --- Save the output mask ---
                mask = grayscale_mask_image[..., 0] # Extract one channel
                #print(f'mask min {mask.min()} max {mask.max()} mean {mask.mean()} std {mask.std()}')
                binary_mask = (mask > 0.1).astype(np.uint8) * 255# Threshold to create binary mask mask * 255
                
                
                cv2.imwrite(output_path, binary_mask)

                #Save RGB image
                '''img = output['image']
                out = (img * 255).astype(np.uint8)
                out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
                cv2.imwrite(output_path, out)
                print(f"Saved mask: {output_path}")'''

                #Save Overlay image
                '''img = output['image']
                mask = output['mask']
                mask_bool = (mask > 0.1) 
                overlay_img = img.copy()
                #Overlay param
                overlay_alpha = 1.0
                overlay_color = np.array([0,1,0], dtype=np.float32)

                overlay_img[mask_bool] = (
                    img[mask_bool] * overlay_alpha + 
                    (1 - overlay_alpha) * overlay_color
                )
                overlay_img[~mask_bool] = np.array([1,1,1], dtype=np.float32)
                out = (overlay_img * 255).astype(np.uint8)
                out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
                cv2.imwrite(output_path, out)'''
                
                print(f"Saved mask for {img_file} to {output_path}")

   
    print(f"[INFO] Done! Segmentation mask saved to {output_path}")

def run_gs_evaluation(opt):
    """GS ackbone evaluation: load model + segmentation, render binary masks."""
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    #We need the 2DGS imports adjust sys.path to the 2DGS root
    from files.gsroot import addGsToPath
    addGsToPath()
    
    from scene import Scene, GaussianModel
    from gaussian_renderer import render as gs_render
    from arguments import ModelParams, PipelineParams, get_combined_args
    from utils.graphics_utils import getProjectionMatrix
    from scene.cameras import MiniCam

    from argparse import ArgumentParser

    # -- Parse 2DGS model params ---
    # Temporarily override sys.argv so get_combined_args finds --model_path
    original_argv = sys.argv
    sys.argv = [sys.argv[0], "--model_path", opt.workspace]

    gs_parser = ArgumentParser(description="GS Eval Parser")
    model_params = ModelParams(gs_parser, sentinel=True)
    pipeline_params = PipelineParams(gs_parser)
    gs_parser.add_argument("--iteration", default=-1, type=int)
    gs_parser.add_argument("--quiet", action="store_true")
    gs_args = get_combined_args(gs_parser)

    dataset  = model_params.extract(gs_args)
    pipe = pipeline_params.extract(gs_args)
    sys.argv = original_argv

    # --- Load Gaussians ---
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=gs_args.iteration, shuffle=False)

    with torch.no_grad():
    
        N_total = gaussians.get_xyz.shape[0]
        print(f"[*] Loaded {N_total} Gaussians from {opt.workspace}")

        # --- Load segmentation data ---
        data_path = opt.seg_checkpoint or os.path.join(opt.workspace, 'checkpoints', 'segmentation_data.pt')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Could not find segmentation_data.pt at {data_path}")
        
        seg_data = torch.load(data_path, map_location=device)
        global_segmented_mask = seg_data['global_segmented_mask'].to(device)  # [N_total] float32
        global_segmented_mask = global_segmented_mask == 1.0 #[N_total] bool

        #Sanity check
        if global_segmented_mask.shape[0] != N_total:
            raise ValueError(
                f"Mask size mismatch: saved mask has {global_segmented_mask.shape[0]} entries "                                                            
                f"but model has {N_total} Gaussians. Was the model retrained?"
            )
        
        #Build seg_override color (same as _apply_segmentation_to_gaussians)
        seg_override_color = torch.zeros(N_total, 3, dtype=torch.float32, device=device)
        print(f'global_segmented_mask {global_segmented_mask.shape} type {type(global_segmented_mask)} dtype {global_segmented_mask.dtype}')
        seg_override_color[global_segmented_mask] = 1.0

        n_seg = global_segmented_mask.sum().item()
        print(f"[*] Loaded segmentation: {n_seg} segmented / {N_total} total Gaussians") 

        # -- background color ---
        bg_color = [1, 1, 1]   if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device=device)
        black_bg = torch.zeros(3, dtype=torch.float32, device=device)

        # --- Get camera info from training cameras ---
        train_cameras = scene.getTrainCameras()
        if len(train_cameras) == 0:
            raise RuntimeError("No training cameras found in scene!") 
        ref_cam = train_cameras[0]
        fovX = ref_cam.FoVx
        fovY = ref_cam.FoVy
        H_train = ref_cam.image_height
        W_train = ref_cam.image_width

        # Use requested output resolution, or fall back to training resolution
        H_out = opt.H if opt.H > 0 else H_train
        W_out = opt.W if opt.W > 0 else W_train

        print(f'opt.H {opt.H} opt.W {opt.W} H_out {H_out} W_out {W_out}')

    def make_minicam(w2c_4x4, W, H):
        """Build MiniCam from a 4x4 W2C matrix."""
        world_view_transform = torch.tensor(w2c_4x4, dtype=torch.float32).cuda().T
        projection_matrix = getProjectionMatrix(
            znear=0.01, zfar=100.0, fovX=fovX, fovY=fovY
        ).cuda().T
        full_proj_transform = (
            world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))
        ).squeeze(0)
        return MiniCam(W, H, fovY, fovX, 0.01, 100.0, world_view_transform, full_proj_transform)
    
    def render_binary_mask(minicam):
        """
        Render a binary msk using the SegAnyGaussians approach:
        override color = (1, 1, 1) for sgmented, (0, 0, 0) for rest,
        rasterize against black background, threshold.
        """
        with torch.no_grad():
            #Normal render (for RGB / overlay)
            result = gs_render(minicam, gaussians, pipe, background)
            rgb_img = result["render"].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

            #Mask render
            seg_result = gs_render(minicam, gaussians, pipe, bg_color=black_bg, override_color=seg_override_color)
            mask_raw = seg_result["render"].cpu().numpy() # [3, H, W]
            mask_ch = mask_raw[0]  # single channel is enough (R=G=B)
            binary = (mask_ch > opt.mask_threshold).astype(np.uint8) * 255

            return binary, rgb_img, mask_ch
    
    # --- Create output directory ---
    output_dir = os.path.join(opt.workspace, 'results')
    os.makedirs(output_dir, exist_ok=True)

    # ==============================================================      
    # MODE 1: Render test cameras from the scene                          
    # ==============================================================   
    if opt.render_trajectory is None:
        test_cameras = scene.getTestCameras()
        if len(test_cameras) == 0:
            print("[WARN] No test cameras found, falling back to train cameras.")                                                                      
            test_cameras = train_cameras
        
        for idx, cam in enumerate(test_cameras):
            # Extract W2C from the camera object
            w2c = cam.world_view_transform.T.cpu().numpy() # [4,4]
            minicam = make_minicam(w2c, W_out, H_out)

            binary_mask, rgb_img, mask_ch = render_binary_mask(minicam)

            #Determine output filename
            if hasattr(cam, 'image_name') and cam.image_name:
                base_name = os.path.splitext(cam.image_name)[0]
            else:
                base_name = f"{idx:05d}"
            
            # Save binary mask
            mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
            cv2.imwrite(mask_path, binary_mask)

            #Save overlay (optional, controled by flag)
            if opt.save_overlay:
                mask_bool = mask_ch > opt.mask_threshold
                overlay = rgb_img.copy()
                overlay_color = np.array([0.5, 0.0, 0.0], dtype=np.float32)
                overlay[mask_bool] = rgb_img[mask_bool] * 0.6 + 0.4 * overlay_color
                out = (overlay * 255).astype(np.uint8)
                out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                overlay_path = os.path.join(output_dir, f"{base_name}_overlay.png")
                cv2.imwrite(overlay_path, out)

            #Save RGB (optional)
            if opt.save_rgb:
                out = (rgb_img * 255).astype(np.uint8)
                out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                rgb_path = os.path.join(output_dir, f"{base_name}_rgb.png")
                cv2.imwrite(rgb_path, out)
            
            print(f"  [{idx+1}/{len(test_cameras)}] Saved {base_name}_mask.png")
    
    # ==============================================================      
    # MODE 2: Render from a trajectory file                               
    # ==============================================================
    else:
        traj_path = opt.render_trajectory
        if not os.path.exists(traj_path):
            raise FileNotFoundError(f'Trajectory file not found: {traj_path}')
        with open(traj_path, "r") as f:
            traj = json.load(f)
        
        poses_list = traj["trajectory"]
        print(f"[*] Loaded {len(poses_list)} poses from trajectory.")

        # Output folder: torch-ngp/trajectory_output/<scene>/{binary_masks,masked_rgbs,overlay_masks}
        # Resolve relative to torch-ngp/ (= 3 levels up from this file: nerf/my_code/evaluation.py)
        ngp_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        scene_name = os.path.basename(os.path.normpath(opt.workspace))
        out_root = os.path.join(ngp_root, "trajectory_output", "GS", scene_name)
        bin_dir     = os.path.join(out_root, "binary_masks")    
        masked_dir  = os.path.join(out_root, "masked_rgbs")
        overlay_dir = os.path.join(out_root, "overlay_masks")
        for d in (bin_dir, masked_dir, overlay_dir):            
            os.makedirs(d, exist_ok=True)

        # Match GS overlay style from render_adapter.py render():
        #   overlay_alpha = 0.6, overlay_color = [0, 1, 1]  (cyan, RGB)
        OVERLAY_ALPHA = 0.6
        OVERLAY_COLOR = np.array([0.0, 1.0, 1.0], dtype=np.float32)

        for i, pose in enumerate(poses_list):
            # Trajectory poses are assumed to be W2C 4x4
            w2c = np.array(pose, dtype=np.float32)
            minicam = make_minicam(w2c, W_out, H_out)

            binary_mask, rgb_img, mask_ch = render_binary_mask(minicam)
            mask_bool = mask_ch > opt.mask_threshold
            
            # (1) binary mask
            cv2.imwrite(os.path.join(bin_dir, f"{i:05d}_mask.png"), binary_mask)

            # (ii) Masked RGB: object pixels = RGB, background = white
            masked = np.ones_like(rgb_img)
            masked[mask_bool] = rgb_img[mask_bool]              
            out = (np.clip(masked, 0, 1) * 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(masked_dir, f"{i:05d}_masked.png"), out)

            # (iii) Overlay (cyan blend on masked pixels, same as render())
            overlay = rgb_img.copy()
            overlay[mask_bool] = (                              
                rgb_img[mask_bool] * OVERLAY_ALPHA
                + (1.0 - OVERLAY_ALPHA) * OVERLAY_COLOR
            )                                                   
            out = (np.clip(overlay, 0, 1) * 255).astype(np.uint8)
            out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(overlay_dir, f"{i:05d}_overlay.png"), out)


        print(f"[INFO] Wrote {len(poses_list)} frames to {out_root}")
        print(f"        binary_masks/   masked_rgbs/   overlay_masks/")
    
    print(f"[INFO] GS evaluation done! Output in {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=str, help='Path to the dataset.')
    parser.add_argument('--workspace', type=str, required=True, help="Path to the trained model's workspace")
    parser.add_argument('--backbone', type=str, default='nerf', choices=['nerf', '2dgs'],                                                                
                          help="Which backbone to evaluate: 'nerf' or '2dgs'")
    parser.add_argument('--view_index', type=int, default=0, help="Index of the view to render from transforms_val.json")
    parser.add_argument('--test_view_path', type=str, default=None, help="Path to a JSON file listing views to be excluded from training (used for validation set).")
    parser.add_argument('--cumulative_weight',type=float,default=0.75, help="Accumulate weight_sum of ray during inference")
    parser.add_argument('--render_trajectory', type=str, default=None, help="Generate files for spiral path ")
    parser.add_argument('--H', type=int, default=0, help="Output image height")
    parser.add_argument('--W', type=int, default=0, help="Output image width")

    #Additional argument params
    parser.add_argument('--mask_threshold', type=float, default=0.1,      
                          help="Per-pixel threshold on the rendered mask (0.1 for both NeRF and 2DGS, as in the paper)")
    parser.add_argument('--seg_checkpoint', type=str, default=None,
                          help="Path to a segmentation .pt to evaluate. "
                               "Defaults to <workspace>/checkpoints/segmentation_data.pt")                                                       
    parser.add_argument('--save_overlay', action='store_true', help="Also save overlay images")                                                        
    parser.add_argument('--save_rgb', action='store_true', help="Also save clean RGB renders")

    #parser.add_argument('--bound', type=int, default=16, help="Scene bound used during training")

    opt = parser.parse_args()

    if opt.backbone == 'nerf':      
        run_nerf_evaluation(opt)    
    elif opt.backbone == '2dgs':      
        run_gs_evaluation(opt)
    else:
        raise ValueError(f"Invalid backbone!!")
    