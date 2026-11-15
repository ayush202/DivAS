import os
import glob
import tqdm
import math
import imageio
import random
import warnings
import tensorboardX

import numpy as np
import pandas as pd

import time
from datetime import datetime

import cv2
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader

import trimesh
import mcubes
from rich.console import Console
from torch_ema import ExponentialMovingAverage

from packaging import version as pver
import lpips
from torchmetrics.functional import structural_similarity_index_measure
from collections import defaultdict

from files.code_files.helper import RenderMode

def custom_meshgrid(*args):
    # ref: https://pytorch.org/docs/stable/generated/torch.meshgrid.html?highlight=meshgrid#torch.meshgrid
    if pver.parse(torch.__version__) < pver.parse('1.10'):
        return torch.meshgrid(*args)
    else:
        return torch.meshgrid(*args, indexing='ij')


@torch.jit.script
def linear_to_srgb(x):
    return torch.where(x < 0.0031308, 12.92 * x, 1.055 * x ** 0.41666 - 0.055)


@torch.jit.script
def srgb_to_linear(x):
    return torch.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


@torch.cuda.amp.autocast(enabled=False)
def get_rays(poses, intrinsics, H, W, N=-1, error_map=None, patch_size=1, simple_norm=True):
    """ get rays
    Args:
        poses: [B, 4, 4], cam2world
        intrinsics: [4]
        H, W, N: int
        error_map: [B, 128 * 128], sample probability based on training error
        simple_norm: False, in case of advance pose normalization by Mip-NeRF 360
    Returns:
        rays_o, rays_d: [B, N, 3]
        inds: [B, N]
    """

    device = poses.device
    B = poses.shape[0]
    # Handle both single and batched intrinsics
    if intrinsics.ndim == 1:
        fx, fy, cx, cy = intrinsics
    else:
        # Advanced case (random_image_batch): one set of intrinsics per pose
        # We need to add a dimension for broadcasting with rays
        fx = intrinsics[:, 0].unsqueeze(1)
        fy = intrinsics[:, 1].unsqueeze(1)
        cx = intrinsics[:, 2].unsqueeze(1)
        cy = intrinsics[:, 3].unsqueeze(1)

    i, j = custom_meshgrid(torch.linspace(0, W-1, W, device=device), torch.linspace(0, H-1, H, device=device)) # float
    random_sample = B > 1 or intrinsics.ndim > 1

    if not random_sample:
        i = i.t().reshape([1, H*W]).expand([B, H*W]) + 0.5
        j = j.t().reshape([1, H*W]).expand([B, H*W]) + 0.5
    else: # i.e B > 1 to prevent massigve grid creation in GPU
        i = i.t().contiguous().view(-1) + 0.5
        j = j.t().contiguous().view(-1) + 0.5

    results = {}

    if N > 0:
        N = min(N, H*W)

        # if use patch-based sampling, ignore error_map
        if patch_size > 1:

            # random sample left-top cores.
            # NOTE: this impl will lead to less sampling on the image corner pixels... but I don't have other ideas.
            num_patch = N // (patch_size ** 2)
            inds_x = torch.randint(0, H - patch_size, size=[num_patch], device=device)
            inds_y = torch.randint(0, W - patch_size, size=[num_patch], device=device)
            inds = torch.stack([inds_x, inds_y], dim=-1) # [np, 2]

            # create meshgrid for each patch
            pi, pj = custom_meshgrid(torch.arange(patch_size, device=device), torch.arange(patch_size, device=device))
            offsets = torch.stack([pi.reshape(-1), pj.reshape(-1)], dim=-1) # [p^2, 2]

            inds = inds.unsqueeze(1) + offsets.unsqueeze(0) # [np, p^2, 2]
            inds = inds.view(-1, 2) # [N, 2]
            inds = inds[:, 0] * W + inds[:, 1] # [N], flatten

            inds = inds.expand([B, N])

        elif error_map is None:
            inds = torch.randint(0, H*W, size=[N], device=device) # may duplicate
            if not random_sample:
                inds = inds.expand([B, N])
        else:

            # weighted sample on a low-reso grid
            inds_coarse = torch.multinomial(error_map.to(device), N, replacement=False) # [B, N], but in [0, 128*128)

            # map to the original resolution with random perturb.
            inds_x, inds_y = inds_coarse // 128, inds_coarse % 128 # `//` will throw a warning in torch 1.10... anyway.
            sx, sy = H / 128, W / 128
            inds_x = (inds_x * sx + torch.rand(B, N, device=device) * sx).long().clamp(max=H - 1)
            inds_y = (inds_y * sy + torch.rand(B, N, device=device) * sy).long().clamp(max=W - 1)
            inds = inds_x * W + inds_y

            results['inds_coarse'] = inds_coarse # need this when updating error_map
        
        #print(f'random_sample {random_sample} i.shape {i.shape} inds.shape {inds.shape} B {B} N {N}')

        i = torch.gather(i, -1, inds)
        j = torch.gather(j, -1, inds)

        if not random_sample:
            results['inds'] = inds
        else:
            results['i'] = i.long().cpu()
            results['j'] = j.long().cpu()
            i = i.unsqueeze(-1)
            j = j.unsqueeze(-1)
        
        #print(f'After resizing random_sample {random_sample} i.shape {i.shape}')

    else:
        inds = torch.arange(H*W, device=device).expand([B, H*W])

    if simple_norm:
        zs = torch.ones_like(i)
        xs = (i - cx) / fx * zs
        ys = (j - cy) / fy * zs
        directions = torch.stack((xs, ys, zs), dim=-1)
        directions = directions / torch.norm(directions, dim=-1, keepdim=True)
    
    else:
        xs = (i - cx) / fx
        ys = -(j - cy) / fy
        zs = -torch.ones_like(xs)

        directions = torch.stack((xs, ys, zs), dim=-1)
        #directions = directions / torch.norm(directions, dim=-1, keepdim=True)  # do not normalize to get actual depth, ref: https://github.com/dunbar12138/DSNeRF/issues/29
    
    rays_d = directions @ poses[:, :3, :3].transpose(-1, -2) # (B, N, 3)
    #print(f'directions {directions[:, 265289, :]} poses[:, :3, :3].transpose(-1, -2) {poses[:, :3, :3].transpose(-1, -2)}')
    #print(f'\n\n rays_d[] {rays_d[:, 265289, :]}')

    rays_o = poses[..., :3, 3] # [B, 3]
    rays_o = rays_o[..., None, :].expand_as(rays_d) # [B, N, 3]

    results['rays_o'] = rays_o
    results['rays_d'] = rays_d

    return results



def project_to_3D(pose, intrinsics, W, H, pts_2d, depth_map, simple_norm):
    """
    Projects 2D points with depth values to 3D world coordinates.

    Args:
        pose (torch.Tensor): The [1, 4, 4] camera-to-world matrix.
        intrinsics (np.ndarray): The [4] camera intrinsics (fx, fy, cx, cy).
        W (int): The width of the image.
        H (int): The height of the image.
        pts_2d (np.ndarray): An [N, 2] array of 2D points in (x, y) format.
        depth_map (np.ndarray): The [H, W] depth map for the current view.

    Returns:
        torch.Tensor: An [N, 3] tensor of the calculated 3D points.
    """
    intrinsics = torch.from_numpy(intrinsics).to(pose.device)
    pts_2d = torch.from_numpy(pts_2d).to(pose.device)
    depth_map = torch.from_numpy(depth_map).to(pose.device)

    rays = get_rays(pose, intrinsics, H, W, simple_norm=simple_norm)
    #print(f"\nrays_o {rays['rays_o'].shape} rays_d {rays['rays_d'].shape} pts {pts_2d} {pts_2d.shape} depth_map \
    #      {type(depth_map)} {depth_map.shape}\n")
    
    # Reshape rays to be easily indexed by pixel coordinates (y, x)
    rays_o = rays['rays_o'].reshape(H, W, 3)
    rays_d = rays['rays_d'].reshape(H, W, 3)

    x_coords = pts_2d[:, 0]
    y_coords = pts_2d[:, 1]

    #Select the rays corresponding to the 2D points
    point_rays_o = rays_o[y_coords, x_coords]  # [N, 3]
    point_rays_d = rays_d[y_coords, x_coords]  # [N, 3]

    point_depths = depth_map[y_coords, x_coords]  # [N]
    
    #Calculate the 3D position using the ray equation: P = O + t * D
    #    We unsqueeze the depth tensor to allow for broadcasting: [N] -> [N, 1]
    pts_3d = point_rays_o + point_rays_d * point_depths.unsqueeze(-1)

    return pts_3d.cpu().numpy()

def project_to_2D(pose, intrinsics, W, H, pts_3d, depth_map, simple_norm, backbone='nerf'):
    """
    Projects stored 3D points to the current 2D view and handles occlusion,
    using PyTorch for GPU acceleration.

    Args:
        pose (np.ndarray or torch.Tensor): The [4, 4] camera-to-world matrix.
        intrinsics (np.ndarray or torch.Tensor): The [4] camera intrinsics (fx, fy, cx, cy).
        W (int): The width of the image.
        H (int): The height of the image.
        pts_3d (np.ndarray or torch.Tensor): An [N, 3] array of 3D points.
        depth_map (np.ndarray or torch.Tensor): The [H, W] depth map.
        simple_norm: Different norm conditions for different datasets in NeRF
        backbone: T specify its 2DGS/3DGS or NeRF

    Returns:
        torch.Tensor: An [M, 2] tensor of the final visible 2D points on the specified device.
    """

    intrinsics = torch.from_numpy(intrinsics).float().to(pose.device)
    pts_3d = torch.from_numpy(pts_3d).float().to(pose.device)
    depth_map = torch.from_numpy(depth_map).float().to(pose.device)

    # --- 1. Deconstruct the Camera-to-World (C2W) pose matrix ---
    # The first 3x3 block is the rotation matrix (R)
    # The last column of the first 3 rows is the translation/position (t)
    
    R = pose[:3, :3]
    t = pose[:3, 3]

    # --- 2. Transform 3D points from World to Camera Coordinates ---
    # For an orthonormal rotation matrix, its inverse is its transpose.
    
    R_inv = R.transpose(-1, -2)

    pts_relative_to_cam = pts_3d - t  # Translate points to camera origin

    # Then, rotate them into the camera's coordinate system.
    # The formula is p_camera = R_inverse * (p_world - t_camera)
    # We use .T to handle the matrix multiplication with a batch of points.
    pts_in_cam = (R_inv @ pts_relative_to_cam.transpose(-1, -2)).transpose(-1, -2)

    fx, fy, cx, cy = intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3]
    pts_in_cam_z = pts_in_cam[:, 2]

    #print(f'pts_in_cam_z {pts_in_cam_z}')
    #Filter out the pts that are behind the camera
    visible_mask = pts_in_cam_z > 0 if simple_norm else pts_in_cam_z < 0
    if not torch.any(visible_mask):
        print(f'Returning the empty array from project_to_2D function')
        return np.empty((0, 2), dtype=int) # Return empty array if no points are visible
    
    #Project the 3D camera coordinates to 2D normalized device coordinates
    x_proj = pts_in_cam[visible_mask, 0] / pts_in_cam_z[visible_mask]
    y_proj = pts_in_cam[visible_mask, 1] / pts_in_cam_z[visible_mask]

    #Convert to final pixel coordinates
    pixels_x = (x_proj * fx) + cx
    pixels_y = (y_proj * fy) + cy

    

    #---Perform Screen and Occlusion Checks-----
    on_screen_mask = (pixels_x >= 0) & (pixels_x < W) & (pixels_y >= 0) & (pixels_y < H)

    valid_coords = torch.stack((pixels_x[on_screen_mask], pixels_y[on_screen_mask]), dim=1).long()
    valid_depths = pts_in_cam_z[visible_mask][on_screen_mask]
    valid_depths = torch.abs(valid_depths)

    if valid_coords.shape[0] == 0:
        print(f'Returning the empty array from projet_to_2D function return 1')
        return np.empty((0, 2), dtype=int)

    #print(f'Projected 2D points before Depth check {valid_coords[:, 1].shape} \n {valid_coords[:, 0]} \n {valid_coords[:, 1]}')
    #Check against the rendered depth map to handle occlusions
    observed_depths = depth_map[valid_coords[:, 1], valid_coords[:, 0]]
    tolerance = 0.05 if backbone == 'nerf' else torch.clamp(0.05 * valid_depths, min=0.03, max=0.1)
    occulusion_mask = torch.abs(valid_depths - observed_depths) <= tolerance  # A small tolerance

    print(f'valid_depths {valid_depths} \n observed_depths {observed_depths}')
    
    final_2d_pts = valid_coords[occulusion_mask]
    #print(f'Projected 2D points after Depth check {valid_coords[:, 1].shape} \n {final_2d_pts[:, 0]} \n {final_2d_pts[:, 1]}')

    return final_2d_pts.cpu().numpy()

def calc_dissimilarity(cam_1, cam_2, max_dist, weight_rot=0.9, device='cpu'):
    # Convert inputs to torch tensors
    cam_1 = torch.as_tensor(cam_1, dtype=torch.float32, device=device)
    cam_2 = torch.as_tensor(cam_2, dtype=torch.float32, device=device)

    R1 = cam_1[:3, :3]
    R2 = cam_2[:3, :3]
    t1 = cam_1[:3, 3]
    t2 = cam_2[:3, 3]

    #Compute normalized rotation difference
    R_rel = R1.T @ R2
    d_rot = torch.arccos(torch.clamp((torch.trace(R_rel) - 1) / 2, -1 + 1e-7, 1 - 1e-7))  # in [0, pi]
    d_rot_norm = d_rot / torch.pi  # normalize to [0, 1]

    #Compute normalized translation difference
    dist = torch.norm(t1 - t2, p=2)
    d_trans_norm = dist / max_dist  # normalize to [0, 1]

    return weight_rot * d_rot_norm + (1 - weight_rot) * d_trans_norm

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


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    #torch.backends.cudnn.deterministic = True
    #torch.backends.cudnn.benchmark = True


def torch_vis_2d(x, renormalize=False):
    # x: [3, H, W] or [1, H, W] or [H, W]
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    
    if isinstance(x, torch.Tensor):
        if len(x.shape) == 3:
            x = x.permute(1,2,0).squeeze()
        x = x.detach().cpu().numpy()
        
    print(f'[torch_vis_2d] {x.shape}, {x.dtype}, {x.min()} ~ {x.max()}')
    
    x = x.astype(np.float32)
    
    # renormalize
    if renormalize:
        x = (x - x.min(axis=0, keepdims=True)) / (x.max(axis=0, keepdims=True) - x.min(axis=0, keepdims=True) + 1e-8)

    plt.imshow(x)
    plt.show()

def normalize_map(map):
    map_min = map.min()
    map_max = map.max()

    normalized = (map - map_min) / (map_max - map_min)

    return normalized


def extract_fields(bound_min, bound_max, resolution, query_func, S=128):

    X = torch.linspace(bound_min[0], bound_max[0], resolution).split(S)
    Y = torch.linspace(bound_min[1], bound_max[1], resolution).split(S)
    Z = torch.linspace(bound_min[2], bound_max[2], resolution).split(S)

    u = np.zeros([resolution, resolution, resolution], dtype=np.float32)
    with torch.no_grad():
        for xi, xs in enumerate(X):
            for yi, ys in enumerate(Y):
                for zi, zs in enumerate(Z):
                    xx, yy, zz = custom_meshgrid(xs, ys, zs)
                    pts = torch.cat([xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)], dim=-1) # [S, 3]
                    val = query_func(pts).reshape(len(xs), len(ys), len(zs)).detach().cpu().numpy() # [S, 1] --> [x, y, z]
                    u[xi * S: xi * S + len(xs), yi * S: yi * S + len(ys), zi * S: zi * S + len(zs)] = val
    return u


def extract_geometry(bound_min, bound_max, resolution, threshold, query_func):
    #print('threshold: {}'.format(threshold))
    u = extract_fields(bound_min, bound_max, resolution, query_func)

    #print(u.shape, u.max(), u.min(), np.percentile(u, 50))
    
    vertices, triangles = mcubes.marching_cubes(u, threshold)

    b_max_np = bound_max.detach().cpu().numpy()
    b_min_np = bound_min.detach().cpu().numpy()

    vertices = vertices / (resolution - 1.0) * (b_max_np - b_min_np)[None, :] + b_min_np[None, :]
    return vertices, triangles


class PSNRMeter:
    def __init__(self):
        self.V = 0
        self.N = 0

    def clear(self):
        self.V = 0
        self.N = 0

    def prepare_inputs(self, *inputs):
        outputs = []
        for i, inp in enumerate(inputs):
            if torch.is_tensor(inp):
                inp = inp.detach().cpu().numpy()
            outputs.append(inp)

        return outputs

    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths) # [B, N, 3] or [B, H, W, 3], range[0, 1]
          
        # simplified since max_pixel_value is 1 here.
        psnr = -10 * np.log10(np.mean((preds - truths) ** 2))
        
        self.V += psnr
        self.N += 1

    def measure(self):
        return self.V / self.N

    def write(self, writer, global_step, prefix=""):
        writer.add_scalar(os.path.join(prefix, "PSNR"), self.measure(), global_step)

    def report(self):
        return f'PSNR = {self.measure():.6f}'


class SSIMMeter:
    def __init__(self, device=None):
        self.V = 0
        self.N = 0

        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def clear(self):
        self.V = 0
        self.N = 0

    def prepare_inputs(self, *inputs):
        outputs = []
        for i, inp in enumerate(inputs):
            inp = inp.permute(0, 3, 1, 2).contiguous() # [B, 3, H, W]
            inp = inp.to(self.device)
            outputs.append(inp)
        return outputs

    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths) # [B, H, W, 3] --> [B, 3, H, W], range in [0, 1]

        ssim = structural_similarity_index_measure(preds, truths)

        self.V += ssim
        self.N += 1

    def measure(self):
        return self.V / self.N

    def write(self, writer, global_step, prefix=""):
        writer.add_scalar(os.path.join(prefix, "SSIM"), self.measure(), global_step)

    def report(self):
        return f'SSIM = {self.measure():.6f}'


class LPIPSMeter:
    def __init__(self, net='alex', device=None):
        self.V = 0
        self.N = 0
        self.net = net

        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.fn = lpips.LPIPS(net=net).eval().to(self.device)

    def clear(self):
        self.V = 0
        self.N = 0

    def prepare_inputs(self, *inputs):
        outputs = []
        for i, inp in enumerate(inputs):
            inp = inp.permute(0, 3, 1, 2).contiguous() # [B, 3, H, W]
            inp = inp.to(self.device)
            outputs.append(inp)
        return outputs
    
    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths) # [B, H, W, 3] --> [B, 3, H, W], range in [0, 1]
        v = self.fn(truths, preds, normalize=True).item() # normalize=True: [0, 1] to [-1, 1]
        self.V += v
        self.N += 1
    
    def measure(self):
        return self.V / self.N

    def write(self, writer, global_step, prefix=""):
        writer.add_scalar(os.path.join(prefix, f"LPIPS ({self.net})"), self.measure(), global_step)

    def report(self):
        return f'LPIPS ({self.net}) = {self.measure():.6f}'

def log_gradient_stats(model, logger_fn, prefix=""):
    """Log gradient statistics for model parameters"""
    grad_stats = {}
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.data
            grad_stats[f"{prefix}{name}"] = {
                'min': grad.min().item(),
                'max': grad.max().item(),
                'mean': grad.mean().item(),
                'sum': grad.sum().item(),
                'norm': grad.norm().item()
            }
    
    return grad_stats


class Trainer(object):
    def __init__(self, 
                 name, # name of this experiment
                 opt, # extra conf
                 model, # network 
                 criterion=None, # loss function, if None, assume inline implementation in train_step
                 optimizer=None, # optimizer
                 ema_decay=None, # if use EMA, set the decay
                 lr_scheduler=None, # scheduler
                 metrics=[], # metrics for evaluation, if None, use val_loss to measure performance, else use the first metric.
                 local_rank=0, # which GPU am I
                 world_size=1, # total num of GPUs
                 device=None, # device to use, usually setting to None is OK. (auto choose device)
                 mute=False, # whether to mute all print
                 fp16=False, # amp optimize level
                 eval_interval=1, # eval once every $ epoch
                 max_keep_ckpt=2, # max num of saved ckpts in disk
                 workspace='workspace', # workspace to save logs & ckpts
                 best_mode='min', # the smaller/larger result, the better
                 use_loss_as_metric=True, # use loss as the first metric
                 report_metric_at_train=False, # also report metrics at training
                 use_checkpoint="latest", # which ckpt to use at init time
                 use_tensorboardX=True, # whether to use tensorboard for logging
                 scheduler_update_every_step=False, # whether to call scheduler.step() after every train step
                 ):
        
        self.name = name
        self.opt = opt
        self.mute = mute
        self.metrics = metrics
        self.local_rank = local_rank
        self.world_size = world_size
        self.workspace = workspace
        self.ema_decay = ema_decay
        self.fp16 = fp16
        self.best_mode = best_mode
        self.use_loss_as_metric = use_loss_as_metric
        self.report_metric_at_train = report_metric_at_train
        self.max_keep_ckpt = max_keep_ckpt
        self.eval_interval = eval_interval
        self.use_checkpoint = use_checkpoint
        self.use_tensorboardX = use_tensorboardX
        self.time_stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.scheduler_update_every_step = scheduler_update_every_step
        self.device = device if device is not None else torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
        self.console = Console()

        model.to(self.device)
        if self.world_size > 1:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
        self.model = model

        if isinstance(criterion, nn.Module):
            criterion.to(self.device)
        self.criterion = criterion

        # optionally use LPIPS loss for patch-based training
        if self.opt.patch_size > 1:
            import lpips
            self.criterion_lpips = lpips.LPIPS(net='alex').to(self.device)

        if optimizer is None:
            self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=5e-4) # naive adam
        else:
            self.optimizer = optimizer

        if lr_scheduler is None:
            self.lr_scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda epoch: 1) # fake scheduler
        else:
            self.lr_scheduler = lr_scheduler

        if ema_decay is not None:
            self.ema = ExponentialMovingAverage(self.model.parameters(), decay=ema_decay)
        else:
            self.ema = None

        self.scaler = torch.cuda.amp.GradScaler(enabled=self.fp16)

        # variable init
        self.epoch = 0
        self.global_step = 0
        self.local_step = 0
        self.stats = {
            "loss": [],
            "valid_loss": [],
            "results": [], # metrics[0], or valid_loss
            "checkpoints": [], # record path of saved ckpt, to automatically remove old ckpt
            "best_result": None,
            }

        # auto fix
        if len(metrics) == 0 or self.use_loss_as_metric:
            self.best_mode = 'min'

        # workspace prepare
        self.log_ptr = None
        if self.workspace is not None:
            os.makedirs(self.workspace, exist_ok=True)        
            self.log_path = os.path.join(workspace, f"log_{self.name}.txt")
            self.log_ptr = open(self.log_path, "a+")

            self.ckpt_path = os.path.join(self.workspace, 'checkpoints')
            self.best_path = f"{self.ckpt_path}/{self.name}.pth"
            os.makedirs(self.ckpt_path, exist_ok=True)
        
        self.freeze_nerf = getattr(opt, 'freeze_nerf', False)
        
        #Gradient logging
        self.log_gradients = getattr(opt, 'log_gradients', False)
        self.gradient_stats = defaultdict(list)
            
        self.log(f'[INFO] Trainer: {self.name} | {self.time_stamp} | {self.device} | {"fp16" if self.fp16 else "fp32"} | {self.workspace}')
        self.log(f'[INFO] #parameters: {sum([p.numel() for p in model.parameters() if p.requires_grad])}')

        if self.workspace is not None:
            if self.use_checkpoint == "scratch":
                self.log("[INFO] Training from scratch ...")
            elif self.use_checkpoint == "latest":
                self.log("[INFO] Loading latest checkpoint ...")
                self.load_checkpoint()
            elif self.use_checkpoint == "latest_model":
                self.log("[INFO] Loading latest checkpoint (model only)...")
                self.load_checkpoint(model_only=True)
            elif self.use_checkpoint == "best":
                if os.path.exists(self.best_path):
                    self.log("[INFO] Loading best checkpoint ...")
                    self.load_checkpoint(self.best_path)
                else:
                    self.log(f"[INFO] {self.best_path} not found, loading latest ...")
                    self.load_checkpoint()
            else: # path to ckpt
                self.log(f"[INFO] Loading {self.use_checkpoint} ...")
                self.load_checkpoint(self.use_checkpoint)      


    def __del__(self):
        if self.log_ptr: 
            self.log_ptr.close()


    def log(self, *args, **kwargs):
        if self.local_rank == 0:
            if not self.mute: 
                #print(*args)
                self.console.print(*args, **kwargs)
            if self.log_ptr: 
                print(*args, file=self.log_ptr)
                self.log_ptr.flush() # write immediately to file

    ### ------------------------------	

    def log_collision_stats_simple(self, model, epoch, iteration, type_encoder):
        """Log collision statistics in CSV format for easy visualization"""
        stats = None
        if type_encoder == 'nerf':
            if hasattr(model, 'encoder') and hasattr(model.encoder, 'get_collision_stats'):
                stats = model.encoder.get_collision_stats()
            
        if stats is not None:    
            # Write header once
            if iteration == 1 and epoch == 1:
                with open(f'{self.workspace}/collision_stats_{type_encoder}.csv', 'w') as f:
                    f.write('epoch,iteration,level,collision_rate,used_slots,total_slots,total_queries,max_slot_usage,avg_slot_usage\n')
                    # Write data for each level
            with open(f'{self.workspace}/collision_stats_{type_encoder}.csv', 'a') as f:
                for level_key, level_stats in stats.items():
                    level_num = level_key.split('_')[1]
                    f.write(f"{epoch},{iteration},{level_num},"
                        f"{level_stats['collision_rate']},"
                        f"{level_stats['used_slots']},"
                        f"{level_stats['total_slots']},"
                        f"{level_stats['total_queries']},"
                        f"{level_stats['max_slot_usage']},"
                        f"{level_stats['avg_slot_usage']}\n")
                    
        

    def train_step(self, data):

        rays_o = data['rays_o'] # [B, N, 3]
        rays_d = data['rays_d'] # [B, N, 3]

        # if there is no gt image, we train with CLIP loss.
        if 'images' not in data:

            B, N = rays_o.shape[:2]
            H, W = data['H'], data['W']

            # currently fix white bg, MUST force all rays!
            
            outputs = self.model.render(rays_o, rays_d, staged=False, bg_color=None, perturb=True, force_all_rays=True, **vars(self.opt))
            pred_rgb = outputs['image'].reshape(B, H, W, 3).permute(0, 3, 1, 2).contiguous()

            # [debug] uncomment to plot the images used in train_step
            #torch_vis_2d(pred_rgb[0])

            loss = self.clip_loss(pred_rgb)
            
            return pred_rgb, None, loss

        images = data['images'] # [B, N, 3/4]
        #print(f'images.shape {images.shape}')
          
        if images.ndim == 3:
            B, N, C = images.shape
        else:
            B = 1
            N, C = images.shape

        if self.opt.color_space == 'linear':
            images[..., :3] = srgb_to_linear(images[..., :3])

        if C == 3 or self.model.bg_radius > 0 or self.opt.background != 'random':
            bg_color = 1
        # train with random background color if not using a bg model and has alpha channel.
        else:
            #bg_color = torch.ones(3, device=self.device) # [3], fixed white background
            #bg_color = torch.rand(3, device=self.device) # [3], frame-wise random.
            bg_color = torch.rand_like(images[..., :3]) # [N, 3], pixel-wise random.

        if C == 4:
            gt_rgb = images[..., :3] * images[..., 3:] + bg_color * (1 - images[..., 3:])
        else:
            gt_rgb = images
        
        if self.opt.contract:
            update_proposal = (self.global_step <= 3000 or self.global_step % 5 == 0)
            update_density_grid = (self.global_step <=16 or self.global_step % 16 == 0)
        else:
            update_proposal = False
            update_density_grid = False

        #print(f'inside train_step going in render function {rays_o.shape}')
        outputs = self.model.render(rays_o, rays_d, staged=False, bg_color=bg_color, perturb=True, update_proposal=update_proposal, update_density_grid=update_density_grid, force_all_rays=False if self.opt.patch_size == 1 else True, **vars(self.opt))

        pred_rgb = outputs['image']
        
        # RGB loss
        rgb_loss = self.criterion(pred_rgb, gt_rgb).mean(-1) # [B, N, 3] --> [B, N]

        total_loss = rgb_loss.mean()

        # Add proposal loss, if available (from renderer output)
        if 'proposal_loss' in outputs and self.opt.lambda_proposal > 0:
            total_loss = total_loss + self.opt.lambda_proposal * outputs['proposal_loss']

        # Add distort loss, if available (from renderer output)
        if 'distort_loss' in outputs and self.opt.lambda_distort > 0:
            total_loss = total_loss + self.opt.lambda_distort * outputs['distort_loss']
        
        #Detach RGB loss if NeRf is frozen
        if self.freeze_nerf:
            total_loss_detached = total_loss.detach()
        else:
            total_loss_detached = total_loss

        # patch-based rendering
        if self.opt.patch_size > 1:
            gt_rgb = gt_rgb.view(-1, self.opt.patch_size, self.opt.patch_size, 3).permute(0, 3, 1, 2).contiguous()
            pred_rgb = pred_rgb.view(-1, self.opt.patch_size, self.opt.patch_size, 3).permute(0, 3, 1, 2).contiguous()

            # torch_vis_2d(gt_rgb[0])
            # torch_vis_2d(pred_rgb[0])

            # LPIPS loss [not useful...]
            total_loss_detached = total_loss_detached + 1e-3 * self.criterion_lpips(pred_rgb, gt_rgb)

        # special case for CCNeRF's rank-residual training
        '''if len(rgb_loss.shape) == 3: # [K, B, N]
            rgb_loss = rgb_loss.mean(0)'''

        # update error_map
        if self.error_map is not None:
            index = data['index'] # [B]
            inds = data['inds_coarse'] # [B, N]

            # take out, this is an advanced indexing and the copy is unavoidable.
            error_map = self.error_map[index] # [B, H * W]

            # [debug] uncomment to save and visualize error map
            # if self.global_step % 1001 == 0:
            #     tmp = error_map[0].view(128, 128).cpu().numpy()
            #     print(f'[write error map] {tmp.shape} {tmp.min()} ~ {tmp.max()}')
            #     tmp = (tmp - tmp.min()) / (tmp.max() - tmp.min())
            #     cv2.imwrite(os.path.join(self.workspace, f'{self.global_step}.jpg'), (tmp * 255).astype(np.uint8))

            error = rgb_loss.detach().to(error_map.device) # [B, N], already in [0, 1]
            
            # ema update
            ema_error = 0.1 * error_map.gather(1, inds) + 0.9 * error
            error_map.scatter_(1, inds, ema_error)

            # put back
            self.error_map[index] = error_map
        
        #Store losses for epoch logging
        if not self.opt.adaptive_num_rays:
            self.current_rgb_loss = rgb_loss.detach()

        # extra loss
        # pred_weights_sum = outputs['weights_sum'] + 1e-8
        # loss_ws = - 1e-1 * pred_weights_sum * torch.log(pred_weights_sum) # entropy to encourage weights_sum to be 0 or 1.
        # loss = loss + loss_ws.mean()

        #print(f'total_loss {total_loss.shape} {total_loss.min()} {total_loss.max()} {total_loss.mean()}')

        # adaptive num_rays
        if self.opt.adaptive_num_rays and self.opt.contract:
            self.opt.num_rays = int(
                round((self.opt.num_points / outputs['num_points']) * self.opt.num_rays))

        return pred_rgb, gt_rgb, total_loss_detached

    def eval_step(self, data, pose=None):

        rays_o = data['rays_o'] # [B, N, 3]
        rays_d = data['rays_d'] # [B, N, 3]
        images = data['images'] # [B, H, W, 3/4]
        pose = data['poses']

        if images.ndim == 4:
            B, H, W, C = images.shape
        else:
            B = 1
            H, W, C = images.shape

        #print(f'inside eval_step poses: {pose.shape} {pose}')

        if self.opt.color_space == 'linear':
            images[..., :3] = srgb_to_linear(images[..., :3])

        # eval with fixed background color
        bg_color = 1
        if C == 4:
            gt_rgb = images[..., :3] * images[..., 3:] + bg_color * (1 - images[..., 3:])
        else:
            gt_rgb = images
        
        outputs = self.model.render(rays_o, rays_d, staged=True, pose=pose, bg_color=bg_color, perturb=False, **vars(self.opt))

        #print(f"outputs[image] {outputs['image'].shape} gt_rgb {gt_rgb.shape}")    
        gt_rgb = gt_rgb.reshape(B, H, W, 3)    
        pred_rgb = outputs['image'].reshape(B, H, W, 3)
        pred_depth = outputs['depth'].reshape(B, H, W)

        loss = self.criterion(pred_rgb, gt_rgb).mean()

        # Compute cosine similarity in eval step
        cosine_sim = None

        return pred_rgb, pred_depth, gt_rgb, loss, cosine_sim

    # moved out bg_color and perturb for more flexible control...
    def test_step(self, data, bg_color=None, render_mode=RenderMode.RGB, pose=None, perturb=False, downscale=1):  

        rays_o = data['rays_o'] # [B, N, 3]
        rays_d = data['rays_d'] # [B, N, 3]
        H, W = data['H'], data['W']

        if bg_color is not None:
            bg_color = bg_color.to(self.device) 

        if pose is None:
            pose = data['poses'].to(self.device)
        
        self.opt.H = H
        self.opt.W = W
        #print(f'H {H} W {W}')
        debug_flag = False
        red_pixel= False
        debug_x, debug_y = 418, 233#294, 342#400, 276#398, 282#409, 227#686, 368
        
        outputs = self.model.render(rays_o, rays_d, staged=True, render_mode=render_mode, pose=pose,
                                    bg_color=bg_color, perturb=perturb, debug_flag=debug_flag, red_pixel=red_pixel, debug_x=debug_x,
                                      debug_y=debug_y, **vars(self.opt))
        

        pred_rgb = outputs['image'].reshape(-1, H, W, 3)
        pred_depth = outputs['depth'].reshape(-1, H, W)
        #print(f'outputs keys {outputs.keys()}')
        if outputs['depth_range_max'] is not None:
            pred_depth_range_max = outputs['depth_range_max'].reshape(-1, H, W, 5)
        else:
            pred_depth_range_max = None
        
        if outputs['density'] is not None:
            pred_density = outputs['density'].reshape(-1, H, W)
        else:
            pred_density = None
        
        if outputs['mask'] is not None:
            pred_mask = outputs['mask'].reshape(-1, H, W)
        else:
            pred_mask = None

        #For debugging purposes
        if debug_flag:
            print(f'pred_depth_range_max {pred_depth_range_max.shape} '
                  f' {pred_depth_range_max[:, int(debug_y * downscale), int(debug_x * downscale)]}')


        return pred_rgb, pred_depth, pred_depth_range_max, pred_density, pred_mask


    def save_mesh(self, save_path=None, resolution=256, threshold=10):

        if save_path is None:
            save_path = os.path.join(self.workspace, 'meshes', f'{self.name}_{self.epoch}.ply')

        self.log(f"==> Saving mesh to {save_path}")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        def query_func(pts):
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=self.fp16):
                    sigma = self.model.density(pts.to(self.device))['sigma']
            return sigma

        vertices, triangles = extract_geometry(self.model.aabb_infer[:3], self.model.aabb_infer[3:], resolution=resolution, threshold=threshold, query_func=query_func)

        mesh = trimesh.Trimesh(vertices, triangles, process=False) # important, process=True leads to seg fault...
        mesh.export(save_path)

        self.log(f"==> Finished saving mesh.")

    ### ------------------------------

    def train(self, train_loader, valid_loader, max_epochs):
        if self.use_tensorboardX and self.local_rank == 0:
            self.writer = tensorboardX.SummaryWriter(os.path.join(self.workspace, "run", self.name))
        
        
        # mark untrained region (i.e., not covered by any camera from the training dataset)
        if self.model.cuda_ray:
            self.model.mark_untrained_grid(train_loader._data.poses, train_loader._data.intrinsics)

        # get a ref to error_map
        self.error_map = train_loader._data.error_map
        
        for epoch in range(self.epoch + 1, max_epochs + 1):
            self.epoch = epoch

            self.train_one_epoch(train_loader)

            if self.epoch == max_epochs:
                # Only do this if we are not using the CUDA backend (which does it automatically)
                if not self.model.cuda_ray:
                    print(f"[INFO] Final epoch reached. Updating density grid for checkpoint...")
                    self.model.packet_density_bitfield()


            if self.workspace is not None and self.local_rank == 0:
                self.save_checkpoint(full=True, best=False)

            if self.epoch % self.eval_interval == 0:
                self.evaluate_one_epoch(valid_loader)
                self.save_checkpoint(full=False, best=True)

        if self.use_tensorboardX and self.local_rank == 0:
            self.writer.close()

    def evaluate(self, loader, name=None):
        self.use_tensorboardX, use_tensorboardX = False, self.use_tensorboardX
        self.evaluate_one_epoch(loader, name)
        self.use_tensorboardX = use_tensorboardX

    def test(self, loader, save_path=None, name=None, write_video=True):

        if save_path is None:
            save_path = os.path.join(self.workspace, 'results')

        if name is None:
            name = f'{self.name}_ep{self.epoch:04d}'

        os.makedirs(save_path, exist_ok=True)
        
        self.log(f"==> Start Test, save results to {save_path}")

        pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        self.model.eval()

        if write_video:
            all_preds = []
            all_preds_depth = []

        with torch.no_grad():

            for i, data in enumerate(loader):
                
                with torch.cuda.amp.autocast(enabled=self.fp16):
                    preds, preds_depth, preds_depth_range_max, preds_density, preds_mask= self.test_step(data)

                if self.opt.color_space == 'linear':
                    preds = linear_to_srgb(preds)

                pred = preds[0].detach().cpu().numpy()
                pred = (pred * 255).astype(np.uint8)

                pred_depth = preds_depth[0].detach().cpu().numpy()
                pred_depth = (pred_depth * 255).astype(np.uint8)


                if write_video:
                    all_preds.append(pred)
                    all_preds_depth.append(pred_depth)
                else:
                    cv2.imwrite(os.path.join(save_path, f'{name}_{i:04d}_rgb.png'), cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(os.path.join(save_path, f'{name}_{i:04d}_depth.png'), pred_depth)

                pbar.update(loader.batch_size)
        
        if write_video:
            all_preds = np.stack(all_preds, axis=0)
            all_preds_depth = np.stack(all_preds_depth, axis=0)

            #Get the current height and width
            h, w = all_preds.shape[1], all_preds.shape[2]
            #Calculate the padding for height and width if they are odd
            pad_h = 1 if h % 2 !=0 else 0
            pad_w = 1 if w % 2 !=0 else 0

            #Apply padding if necessary 
            if pad_h > 0 or pad_w > 0:
                print(f"[INFO] Padding video frames from {h}x{w} to {h+pad_h}x{w+pad_w} for FFMPEG compatibility.")
                # The format for np.pad is ((pad_before, pad_after), ...) for each axis
                all_preds = np.pad(all_preds, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
                all_preds_depth = np.pad(all_preds_depth, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)

            imageio.mimwrite(os.path.join(save_path, f'{name}_rgb.mp4'), all_preds, fps=25, quality=8, macro_block_size=1)
            imageio.mimwrite(os.path.join(save_path, f'{name}_depth.mp4'), all_preds_depth, fps=25, quality=8, macro_block_size=1)

        self.log(f"==> Finished Test.")
    
    # [GUI] just train for 16 steps, without any other overhead that may slow down rendering.
    def train_gui(self, train_loader, step=16):

        self.model.train()

        total_loss = torch.tensor([0], dtype=torch.float32, device=self.device)
        
        loader = iter(train_loader)

        # mark untrained grid
        if self.global_step == 0:
            self.model.mark_untrained_grid(train_loader._data.poses, train_loader._data.intrinsics)

        for _ in range(step):
            
            # mimic an infinite loop dataloader (in case the total dataset is smaller than step)
            try:
                data = next(loader)
            except StopIteration:
                loader = iter(train_loader)
                data = next(loader)

            # update grid every 16 steps
            if self.model.cuda_ray and self.global_step % self.opt.update_extra_interval == 0:
                with torch.cuda.amp.autocast(enabled=self.fp16):
                    self.model.update_extra_state()
            
            self.global_step += 1

            self.optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=self.fp16):
                preds, truths, rgb_loss = self.train_step(data)
         
            self.scaler.scale(rgb_loss).backward()

            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            if self.scheduler_update_every_step:
                self.lr_scheduler.step()

            total_loss += loss.detach()

        if self.ema is not None:
            self.ema.update()

        average_loss = total_loss.item() / step

        if not self.scheduler_update_every_step:
            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.lr_scheduler.step(average_loss)
            else:
                self.lr_scheduler.step()

        outputs = {
            'loss': average_loss,
            'lr': self.optimizer.param_groups[0]['lr'],
        }
        
        return outputs

    
    # [GUI] test on a single image
    def test_gui(self, pose, intrinsics, W, H, bg_color=None, spp=1, render_mode=RenderMode.RGB, downscale=1):
        
        # render resolution (may need downscale to for better frame rate)
        rH = int(H * downscale)
        rW = int(W * downscale)
        intrinsics = intrinsics * downscale

        pose = torch.from_numpy(pose).unsqueeze(0).to(self.device)
       
        #print(f'intrinsics {intrinsics}')

        rays = get_rays(pose, intrinsics, rH, rW, -1, simple_norm=not self.opt.data_type in ['mip', '3dfront'])

        data = {
            'rays_o': rays['rays_o'],
            'rays_d': rays['rays_d'],
            'H': rH,
            'W': rW,
        }
        
        self.model.eval()

        if self.ema is not None:
            self.ema.store()
            self.ema.copy_to()

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.fp16):
                # here spp is used as perturb random seed! (but not perturb the first sample)
                preds, preds_depth, preds_depth_range_max, preds_density, preds_mask = self.test_step(data, bg_color=bg_color, 
                                                        render_mode=render_mode, pose=pose, perturb=False if spp == 1 else spp, 
                                                        downscale=downscale)

        if self.ema is not None:
            self.ema.restore()
        

        # interpolation to the original resolution
        if downscale != 1:
            # TODO: have to permute twice with torch...
            preds = F.interpolate(preds.permute(0, 3, 1, 2), size=(H, W), mode='nearest').permute(0, 2, 3, 1).contiguous()
            preds_depth = F.interpolate(preds_depth.unsqueeze(1), size=(H, W), mode='nearest').squeeze(1)
            if preds_depth_range_max is not None:
                preds_depth_range_max = F.interpolate(preds_depth_range_max.permute(0, 3, 1, 2), size=(H, W), mode='nearest').permute(0, 2, 3, 1).contiguous()
            if preds_density is not None:
                preds_density = F.interpolate(preds_density.unsqueeze(1), size=(H, W), mode='nearest').squeeze(1)
            if preds_mask is not None:
                preds_mask = F.interpolate(preds_mask.unsqueeze(1), size=(H, W), mode='nearest').squeeze(1)

        if self.opt.color_space == 'linear':
            preds = linear_to_srgb(preds)

        pred = preds[0].detach().cpu().numpy()
        pred_depth = preds_depth[0].detach().cpu().numpy()
       
        
        if preds_depth_range_max is not None:
            pred_depth_range_max = preds_depth_range_max[0].detach().cpu().numpy()
        else:
            pred_depth_range_max = None

        if preds_density is not None:
            pred_density = preds_density[0].detach().cpu().numpy()
        else:
            pred_density = None
        
        if preds_mask is not None:
             pred_mask = preds_mask[0].detach().cpu().numpy()
        else:
            pred_mask = None

        outputs = {
            'image': pred,
            'depth': pred_depth,
            'depth_range_max': pred_depth_range_max,
            'density': pred_density,
            'mask': pred_mask
        }

        return outputs

    def train_one_epoch(self, loader):
        self.log(f"==> Start Training Epoch {self.epoch}, lr={self.optimizer.param_groups[0]['lr']:.6f} ...")

        total_loss = 0
        total_rgb_loss = 0 # Track RGB loss separately

        if self.local_rank == 0 and self.report_metric_at_train:
            for metric in self.metrics:
                metric.clear()

        if self.freeze_nerf:
            self.model.eval()
        else:
            self.model.train()

        # distributedSampler: must call set_epoch() to shuffle indices across multiple epochs
        # ref: https://pytorch.org/docs/stable/data.html
        if self.world_size > 1:
            loader.sampler.set_epoch(self.epoch)
        
        loader._data.epoch = self.epoch
        loader._data.global_step = self.global_step + 1
        
        if self.local_rank == 0:
            pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')

        self.local_step = 0

        if self.log_gradients:
            if not self.freeze_nerf and  hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'reset_collision_stats'):
                print(f'Resetting the nerf collision stats')
                self.model.encoder.reset_collision_stats()
        counter = 0

        for data in loader:
            
            # update grid every 16 steps
            if self.model.cuda_ray and self.global_step % self.opt.update_extra_interval == 0:
                with torch.cuda.amp.autocast(enabled=self.fp16):
                    self.model.update_extra_state()
                    
            self.local_step += 1
            self.global_step += 1

            self.optimizer.zero_grad()

            #print(f"Going inside train_step")
            #start = time.time()
            
            counter += 1
            with torch.cuda.amp.autocast(enabled=self.fp16):
                preds, truths, rgb_loss = self.train_step(data)
            
            #print(f"ouside the train step after {time.time() - start} secs")

            #Calculate total loss for logging
            if self.freeze_nerf:
                total_step_loss = 0
            else:
                total_step_loss = rgb_loss
            
            #Backward pass
            if self.freeze_nerf:
                pass
            else:
                #Combined loss backward
                self.scaler.scale(total_step_loss).backward()

            #Log gradient statistics
            if self.log_gradients:
                #Log NeRF gradients
                if not self.freeze_nerf:
                    self.log_collision_stats_simple(self.model, self.epoch, self.local_step, 'nerf')
            
            #Optimizer steps
            if not self.freeze_nerf:
                #Step NeRF optimizer
                self.scaler.step(self.optimizer)
            
            self.scaler.update()

            #Scheduler steps
            if self.scheduler_update_every_step:
                if not self.freeze_nerf:
                    self.lr_scheduler.step()

            #Loss tracking
            loss_val = total_step_loss.item() if hasattr(total_step_loss, 'item') else total_step_loss
            total_loss += loss_val

            #Track separate losses
            if hasattr(self, 'current_rgb_loss') and not self.opt.adaptive_num_rays:
                total_rgb_loss += self.current_rgb_loss

            if self.local_rank == 0:
                if self.report_metric_at_train:
                    for metric in self.metrics:
                        metric.update(preds, truths)
                        
                if self.use_tensorboardX:
                    self.writer.add_scalar("train/total_loss", loss_val, self.global_step)
                    self.writer.add_scalar("train/rgb_loss", loss_val, self.global_step)
                    
                    #log learning rates
                    self.writer.add_scalar("train/nerf_lr", self.optimizer.param_groups[0]['lr'], self.global_step)

                # Progress bar description
                if self.scheduler_update_every_step:
                    nerf_lr = self.optimizer.param_groups[0]['lr']  

                    pbar.set_description(f"loss={loss_val:.4f} ({total_loss/self.local_step:.4f}),nerf_lr={nerf_lr:.6f}")
                else:
                    pbar.set_description(f"loss={loss_val:.4f} ({total_loss/self.local_step:.4f})")
                pbar.update(loader.batch_size)
            
        # EMA updates
        if self.ema is not None and not self.freeze_nerf:
            self.ema.update()
        
        #Epoch Summary
        average_loss = total_loss / self.local_step
        average_rgb_loss = total_rgb_loss / self.local_step

        self.stats["loss"].append(average_loss)

        if self.local_rank == 0:
            pbar.close()

            if self.report_metric_at_train:
                for metric in self.metrics:
                    self.log(metric.report(), style="red")
                    if self.use_tensorboardX:
                        metric.write(self.writer, self.epoch, prefix="train")
                    metric.clear()

        if not self.scheduler_update_every_step:
            if not self.freeze_nerf:
                if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.lr_scheduler.step(average_loss)
                else:
                    self.lr_scheduler.step()

        self.log(f"==> Finished Epoch {self.epoch}.")
        #if self.epoch == 750:
        #exit(0)


    def evaluate_one_epoch(self, loader, name=None):
        self.log(f"++> Evaluate at epoch {self.epoch} ...")

        if name is None:
            name = f'{self.name}_ep{self.epoch:04d}'

        total_loss = 0
        cosine_similarities = [] # Track cosine similarities

        if self.local_rank == 0:
            for metric in self.metrics:
                metric.clear()

        self.model.eval()

        if self.ema is not None:
            self.ema.store()
            self.ema.copy_to()

        if self.local_rank == 0:
            pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')

        with torch.no_grad():
            self.local_step = 0

            for data in loader:    
                self.local_step += 1

                with torch.cuda.amp.autocast(enabled=self.fp16):
                    preds, preds_depth, truths, loss, cosine_sim = self.eval_step(data)

                # all_gather/reduce the statistics (NCCL only support all_*)
                if self.world_size > 1:
                    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                    loss = loss / self.world_size
                    
                    preds_list = [torch.zeros_like(preds).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(preds_list, preds)
                    preds = torch.cat(preds_list, dim=0)

                    preds_depth_list = [torch.zeros_like(preds_depth).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(preds_depth_list, preds_depth)
                    preds_depth = torch.cat(preds_depth_list, dim=0)

                    truths_list = [torch.zeros_like(truths).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(truths_list, truths)
                    truths = torch.cat(truths_list, dim=0)
                
                loss_val = loss.item()
                total_loss += loss_val

                # only rank = 0 will perform evaluation.
                if self.local_rank == 0:

                    for metric in self.metrics:
                        metric.update(preds, truths)

                    # save image
                    save_path = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_rgb.png')
                    save_path_gt = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_gt.png')
                    

                    #self.log(f"==> Saving validation image to {save_path}")
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)

                    if self.opt.color_space == 'linear':
                        preds = linear_to_srgb(preds)

                    pred = preds[0].detach().cpu().numpy()
                    pred = (pred * 255).astype(np.uint8)
                    truth = truths[0].detach().cpu().numpy()
                    truth = (truth * 255).astype(np.uint8)

                    pred_depth = preds_depth[0].detach().cpu().numpy()
                    #print(f'pred_depth in evaluate_one_epoch {save_path_depth} {pred_depth.min()} {pred_depth.max()} {pred_depth.mean()}')
                    #exit(0)
                    
                    
                    cv2.imwrite(save_path, cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(save_path_gt, cv2.cvtColor(truth, cv2.COLOR_RGB2BGR))

                    if self.opt.contract:
                        save_path_depth = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_depth.npy')
                        np.save(save_path_depth, pred_depth)

                    else:
                        save_path_depth = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_depth.png')
                        pred_depth = (pred_depth * 255).astype(np.uint8)
                        cv2.imwrite(save_path_depth, pred_depth)

                    pbar.set_description(f"loss={loss_val:.4f} ({total_loss/self.local_step:.4f})")
                    pbar.update(loader.batch_size)


        average_loss = total_loss / self.local_step
        self.stats["valid_loss"].append(average_loss)

        if self.local_rank == 0:
            pbar.close()
            if not self.use_loss_as_metric and len(self.metrics) > 0:
                result = self.metrics[0].measure()
                self.stats["results"].append(result if self.best_mode == 'min' else - result) # if max mode, use -result
            else:
                self.stats["results"].append(average_loss) # if no metric, choose best by min loss

            for metric in self.metrics:
                self.log(metric.report(), style="blue")
                if self.use_tensorboardX:
                    metric.write(self.writer, self.epoch, prefix="evaluate")
                metric.clear()

        if self.ema is not None:
            self.ema.restore()

        self.log(f"++> Evaluate epoch {self.epoch} Finished.")

    def save_checkpoint(self, name=None, full=False, best=False, remove_old=True):

        if name is None:
            name = f'{self.name}_ep{self.epoch:04d}'

        state = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'stats': self.stats,
        }

        if self.model.cuda_ray:
            state['mean_count'] = self.model.mean_count
            state['mean_density'] = self.model.mean_density
        
        else:
            state['mean_density'] = self.model.mean_density
        
        #NeRF section- all NeRF-related states
        state['nerf'] = {
            'model': self.model.state_dict()
        }

        if full:
            #Add NeRF training states
            state['nerf'].update({
                'optimizer': self.optimizer.state_dict(),
                'lr_scheduler': self.lr_scheduler.state_dict(),
                'scaler': self.scaler.state_dict(),
            })
            
            #NeRF EMA
            if self.ema is not None:
                state['nerf']['ema'] = self.ema.state_dict()
        
        if not best:

            file_path = f"{self.ckpt_path}/{name}.pth"

            if remove_old:
                self.stats["checkpoints"].append(file_path)

                if len(self.stats["checkpoints"]) > self.max_keep_ckpt:
                    old_ckpt = self.stats["checkpoints"].pop(0)
                    if os.path.exists(old_ckpt):
                        os.remove(old_ckpt)

            torch.save(state, file_path)

        else:    
            if len(self.stats["results"]) > 0:
                if self.stats["best_result"] is None or self.stats["results"][-1] < self.stats["best_result"]:
                    self.log(f"[INFO] New best result: {self.stats['best_result']} --> {self.stats['results'][-1]}")
                    self.stats["best_result"] = self.stats["results"][-1]

                    # save ema results for NeRF
                    if self.ema is not None:
                        self.ema.store()
                        self.ema.copy_to()

                    # Update nodel states with EMA
                    state['nerf']['model'] = self.model.state_dict()

                    # we don't consider continued training from the best ckpt, so we discard the unneeded density_grid to save some storage (especially important for dnerf)
                    if 'density_grid' in state['nerf']['model']:
                        del state['nerf']['model']['density_grid']
                    
                    if 'model' in state and  'density_grid' in state['model']:
                        del state['model']['density_grid']
                
                    # Restore EMA states
                    if self.ema is not None:
                        self.ema.restore()
                    
                    torch.save(state, self.best_path)
            else:
                self.log(f"[WARN] no evaluated results found, skip saving best checkpoint.")
            
    def load_checkpoint(self, checkpoint=None, model_only=False):
        """Load checkpoint with nested NeRF structure"""

        if checkpoint is None:

            checkpoint_list = sorted(glob.glob(f'{self.ckpt_path}/{self.name}_ep*.pth'))
            if checkpoint_list:
                checkpoint = checkpoint_list[-1]
                self.log(f"[INFO] Latest checkpoint is {checkpoint}")
            else:
                self.log("[WARN] No checkpoint found, model randomly initialized.")
                return

        checkpoint_dict = torch.load(checkpoint, map_location=self.device)

        #Load global states
        if 'epoch' in checkpoint_dict:
            self.epoch = checkpoint_dict['epoch']
        if 'global_step' in checkpoint_dict:
            self.global_step = checkpoint_dict['global_step']
        if 'stats' in checkpoint_dict:
            self.stats = checkpoint_dict['stats']
        
        
        #Load NeRF model and states
        if 'nerf' in checkpoint_dict:
            # Load NeRF model
            self.model.load_state_dict(checkpoint_dict['nerf']['model'])
            self.log("[INFO] Loaded NeRF model")

            if not model_only:
                #Load NeRF training states
                if 'optimizer' in checkpoint_dict['nerf']:
                    self.optimizer.load_state_dict(checkpoint_dict['nerf']['optimizer'])
                    self.log("[INFO] Loaded NeRF optimizer")
                if 'lr_scheduler' in checkpoint_dict['nerf']:
                    self.lr_scheduler.load_state_dict(checkpoint_dict['nerf']['lr_scheduler'])
                    self.log("[INFO] Loaded NeRF scheduler")
                
                if 'scaler' in checkpoint_dict['nerf']:
                    self.scaler.load_state_dict(checkpoint_dict['nerf']['scaler'])
                    self.log("[INFO] Loaded NeRF scaler")
                
                if 'ema' in checkpoint_dict['nerf'] and self.ema is not None:
                    self.ema.load_state_dict(checkpoint_dict['nerf']['ema'])
                    self.log("[INFO] Loaded NeRF EMA")
                    
        if self.model.cuda_ray:
            if 'mean_count' in checkpoint_dict:
                self.model.mean_count = checkpoint_dict['mean_count']
            if 'mean_density' in checkpoint_dict:
                self.model.mean_density = checkpoint_dict['mean_density']
        
        else:
            if 'mean_density' in checkpoint_dict:
                self.model.mean_density = checkpoint_dict['mean_density']
                self.log(f"[INFO] Loaded mean_density for Python path: {self.model.mean_density:.4f}")
        
        if model_only:
            return
        
        self.log(f"[INFO] load at epoch {self.epoch}, global step {self.global_step}")


#GS backbone utility functions
from scipy.spatial.transform import Rotation as ScipyRotation

def analyze_and_plot_gaussian_statistics(gaussians):
    """
    Generates statistical plots of Gaussian distributions for thesis figures 
    and calculates semantic separability bounds and voxel sizes.
    """

    print("\n--- Running Statistical Analysis ---")

    with torch.no_grad():
        raw_xyz = gaussians.get_xyz.detach().cpu() # [N, 3]
        raw_scales = gaussians.get_scaling.detach().cpu() # [N, 2] or [N, 3]

        valid_splat_mask = ~torch.isnan(raw_xyz).any(dim=-1)
        xyz = raw_xyz[valid_splat_mask]
        scales = raw_scales[valid_splat_mask]

        print(f'raw_xyz {raw_xyz.shape} raw_scales {raw_scales.shape}')
        print(f'xyz {xyz.shape} scales {scales.shape}')

        # ==========================================
        # PART 1: RADIAL DISTANCE DISTRIBUTION (The Bound)
        # ==========================================
        center = torch.median(xyz, dim=0).values
        radial_distances = torch.norm(xyz - center, dim=1).numpy()
        
        # Use 99th percentile to capture foreground geometry and reject floaters
        foreground_bound = np.percentile(radial_distances, 99)
        
        print(f"[STAT] 99th Percentile Radial Bound: {foreground_bound:.4f}")

        # ==========================================
        # PART 2: PHYSICAL SCALE DISTRIBUTION (The Voxel Size)
        # ==========================================
        max_scale_per_gaussian = torch.max(scales, dim=1).values.numpy()
        median_gaussian_scale = np.median(max_scale_per_gaussian)
        
        print(f"[STAT] Median Gaussian Physical Scale: {median_gaussian_scale:.6f}")

        # ==========================================
        # PART 3: ASPECT RATIO DISTRIBUTION (Needle Filter Threshold)
        # ==========================================
        min_scale_per_gaussian = torch.min(scales, dim=1).values
        aspect_ratios = (max_scale_per_gaussian / (min_scale_per_gaussian.numpy() + 1e-6))
        needle_aspect_thresh = float(np.percentile(aspect_ratios, 99))
        print(f"[STAT] 99th Percentile Aspect Ratio: {needle_aspect_thresh:.2f}")
        
        return center, foreground_bound, median_gaussian_scale, needle_aspect_thresh

def get_density_threshold(density_grid):

    # --- Scientific density threshold ---
    active_densities = density_grid[density_grid > 0]
    if active_densities.numel() > 0:
        # Method: Otsu-style bi-modal separation
        # Surface voxels form a cluster at density >> 1
        # Floater voxels cluster at density ~ 1
        log_densities = torch.log1p(active_densities) # Log-transform to reduce skew
        log_mean = log_densities.mean()

        # Threshold at exp(mean) - 1 _ geometric mean of densities
        # This naturally separates the two modes in log space
        auto_thresh = torch.expm1(log_mean).item()

        #Also compute percentile-based threshold
        p25 = torch.quantile(active_densities, 0.25).item()
        p75 = torch.quantile(active_densities, 0.75).item()
        median_dens = active_densities.median().item()

        print(f"[DENSITY-STATS] active_voxels={active_densities.numel()}, "
                f"p25={p25:.2f}, median={median_dens:.2f}, "
                f"p75={p75:.2f}, geometric_mean={auto_thresh:.2f}")
        
        #Use the geometric mean as the threshold
        computed_density_thresh = max(auto_thresh, 1.5) #Floor at 1.5

        # --- Thesis Plotting ---
        densities_np = active_densities.detach().cpu().numpy()
        
        plt.figure(figsize=(10, 6))
        # Use a logarithmic x-axis to cleanly visualize the spread from 0.01 to 1000+
        bins = np.logspace(np.log10(densities_np.min() + 1e-5), np.log10(densities_np.max()), 200)
        plt.hist(densities_np, bins=bins, color='darkorchid', alpha=0.8, log=True)
        plt.xscale('log')
        
        plt.axvline(x=computed_density_thresh, color='crimson', linestyle='dashed', linewidth=2,
                    label=f'Geometric Mean Threshold = {computed_density_thresh:.2f}')
        
        plt.title('Distribution of Active Voxel Densities (2DGS)', fontsize=14)
        plt.xlabel('Voxel Density (Sum of Explicit Opacities) - Log Scale', fontsize=12)
        plt.ylabel('Frequency (Log Scale)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('thesis_voxel_density_distribution.png', dpi=300)
        plt.close()
        print("[STAT] Saved 'thesis_voxel_density_distribution.png'")
    
    else:
        computed_density_thresh = 1.5
        print("[WARN] No active voxels found.")

    return computed_density_thresh

def project_to_3D_gs(x, y, depth_map, pose_matrix, fovx, fovy):
    """
    Unprojects a 2D pixel coordinate into 3D world space for the 2DGS backbone.

    Args:
    x (float): 2D pixel X coordinate
    y (float): 2D pixel Y coordinate
    depth_map (np.ndarray): The rendered median depth map [H, W]
    pose_matrix (np.ndarray): the 4x4 World-to-Camera (W2C) pose matrix
    fovx (float): Field of view in X axis (radians)
    fovy (float): Field of View in Y axis (radians)
    
    Returns:
    np.ndarray: The [X, Y, Z] 3D world coordinate
    """
    print(f'depth_map {type(depth_map)} {depth_map.shape}')
    H, W = depth_map.shape[:2]
   
    if x<0 or x >= W or y < 0 or y >= H:
        raise ValueError(f"Invalid 2D coordinates x:{x}.y:{y}")
    
    z_depth = float(depth_map[y, x])
    print(f'x {x} y {y} z_depth {z_depth}')

    if z_depth <= 0.01 or z_depth > 100.0:
        print(f"[WARNING] Unprojecting a pixel with invalid depth: {z_depth}. Centroid may be inaccurate.")
    
    #Derive foa lengths for FOV
    fx = (0.5 * W) / np.tan(0.5 * fovx)
    fy = (0.5 * H) / np.tan(0.5 * fovy)
    cx = W / 2.0
    cy = H / 2.0

    # Negate because 2DGS uses OpenGL projection with COLMAP W2C,
    # which flips X,Y in the projection pipeline
    x_cam = (x - cx) / fx
    y_cam = (y - cy) / fy

    X_c = np.array([x_cam * z_depth, y_cam * z_depth, z_depth, 1.0], dtype=np.float32)
    

    # --- Extract R and t from W2C ---
    R = pose_matrix[:3, :3]
    t = pose_matrix[:3, 3]

    #print(f"Inside project_to_3D_gs: pose_matrix={pose_matrix} R={R} t={t}")
    

    # Final world point
    c2w = np.linalg.inv(pose_matrix)

    #world_point = R.T @ X_c - R.T @ t
    world_point = c2w @ X_c
   
    #print(f'world_point {world_point}')

    return world_point[:3][None, :], z_depth

#patch_fraction=0.25, fill_fraction=0.3,
def compute_neighborhood(gaussians, target_3d, z_depth, fovX, fovY, rot,                                                         
                           anchor_w2c, W, H, patch_fraction=0.25, fill_fraction=0.3,                                            
                           min_opacity=0.1):
    """
    Strategy 1: Compute the local Gaussian neighborhood for a 2D prompt.

    The physical search radius is derived from the 2D patch the prompt is
    expected to cover: R = patch_fraction * z_depth * tan(fov_min / 2)

    Returns:
        target_indices (torch.Tensor): indices into gaussians.get_xyz
        r_initial (float): initial centroid view radius (Strategy 1)
        anchor_bbox_pixels (np.ndarray): [4,] [x_min, y_min, x_max, y_max]
                                        of projected neighborhood in anchor view
        R_physical (float): the physical sphere radius used
    """

    # 1. Physical radius from 2D patch at clicked depth
    #fov_min = min(fovX, fovY)
    R_physical = patch_fraction * z_depth * np.tan(fovX / 2.0)

    # 2. Gather Gaussians within the sphere (density-independent)
    xyz = gaussians.get_xyz.detach()
    opacities = gaussians.get_opacity.detach().squeeze()
    target_t = torch.tensor(target_3d, device=xyz.device, dtype=xyz.dtype)
    dists = torch.norm(xyz - target_t, dim=1)
    target_mask = (dists < R_physical) & (opacities > min_opacity)
    target_indices = torch.where(target_mask)[0]

    print(f"[Strategy1] R_physical={R_physical:.3f}, K_actual={target_indices.shape[0]}")

    if target_indices.shape[0] < 5:
        # Fallback: too sparse _ use z_depth directly for r_initial
        # No bbox since we can't define a meaningful  neighborhood
        r_initial = z_depth * patch_fraction
        print(f"[Strategy1] Fallback: too few Gaussians, r_initial={r_initial:.3f}")
        return target_indices, r_initial, None, R_physical
    
    nearby_xyz = xyz[target_indices].cpu().numpy()

    # 3. Lateral extent perpendicular to view direction
    view_dir = rot.as_matrix()[:3, 2]
    view_dir = view_dir / np.linalg.norm(view_dir)
    rel = nearby_xyz - target_3d
    lateral = rel - np.outer(rel @ view_dir, view_dir)
    R_local = np.percentile(np.linalg.norm(lateral, axis=1), 90)

    # 4. Project neighborhood to anchor view for bbox feedback
    R_w2c = anchor_w2c[:3, :3]
    t_w2c = anchor_w2c[:3, 3]
    pts_cam = (R_w2c @ nearby_xyz.T).T + t_w2c   # [K, 3]
    fx = (0.5 * W) / np.tan(0.5 * fovX)
    fy = (0.5 * H) / np.tan(0.5 * fovY)
    cx, cy = W / 2.0, H / 2.0
    u = pts_cam[:, 0] / pts_cam[:, 2] * fx + cx
    v = pts_cam[:, 1] / pts_cam[:, 2] * fy + cy
    valid = pts_cam[:, 2] > 0
    
    if valid.sum() < 5:
        #projection failed _ no bbox, but r_initial is still valid from R_local
        anchor_bbox_pixels = None
    else:
        x_min = int(np.clip(u[valid].min(), 0, W - 1))
        y_min = int(np.clip(v[valid].min(), 0, H - 1))
        x_max = int(np.clip(u[valid].max(), 0, W - 1))
        y_max = int(np.clip(v[valid].max(), 0, H - 1))
        anchor_bbox_pixels = np.array([x_min, y_min, x_max, y_max])

    # 5. Centroid view radius from perspective equation
    r_initial = (2.0 * R_local) / (fill_fraction * 2.0 * np.tan(fovX / 2.0))

    return target_indices, r_initial, anchor_bbox_pixels, R_physical

def generate_centroid_views(rois_with_pos3d, render_fn, build_pos_fn, gaussians, fovX, fovY, W, H, fill_fraction=0.5, n_candidates=5,
                            low_res_scale=0.25, occlusion_thresh=0.1):
    """
    Strategy 2:Iterative  occlusion-aware readius refinement
    Args:
    rois_with_pos3d : list of roi dicts, each must have 'pos3d', 'quat',
                     'r_initial', 'target_indices' (from Strategy 1). 
    render_fn       : callable(w2c [4,4], W_int, H int) -> rae_depth[H, W, 7]
    build_pose_fn   : callable(rot, target_3d [3, ], zoom_radius float) -> w2c [4,4]
    gaussians       : GaussiamModel with .get_xyz
    fovX, fovY      : camrea FOV in radians
    W, H            : full render resolution
    fill_fraction   : central patch fraction (same as Strategy 1)
    n_candidates    : number of probe radii per centroid
    low_res_scale   : scale factor for probe renders (e.g 0.25, ~250x187)
    occlusion_thresh: max allowed occluded fraction in central patch
    
    Returns:
    list of dicts with 'chosen_w2c', 'chosen_radius', 'r_initial', 'roi'
    
    """

    W_low = max(int(W * low_res_scale), 64)
    H_low = max(int(H * low_res_scale), 64)
    ph = max(int(fill_fraction * H_low / 2), 1)
    pw = max(int(fill_fraction * W_low / 2), 1)
    cy_low, cx_low = H_low // 2, W_low // 2

    results = []
    for roi in rois_with_pos3d:
        target_3d  = roi.get('pos3d')
        r_initial = roi.get('r_initial')
        if target_3d is None or r_initial is None:
            print(f"[Strategy2] Skipping roi {roi.get('pos2d')}: missing pos3d or r_initial")
            continue
        
        rot = ScipyRotation.from_quat(list(roi['quat']))
        target_indices = roi.get('target_indices')

        #Pre-fetch target Gaussians positions once (outside radius loop)
        target_xyz = None
        if target_indices is not None and len(target_indices) > 0:
            target_xyz = gaussians.get_xyz[target_indices].detach().cpu().numpy()
        
        #Fixed _ linear steps from r_initial down to r_initial*0.3
        r_floor = r_initial * 0.3
        step = (r_initial - r_floor) / max(n_candidates - 1, 1)
        radii = [r_initial - i * step for i in range(n_candidates)]
        print(f"r_initial:{r_initial} radii under consideration: {radii}")

        chosen_radius = radii[-1] # fallback: smallest (most zoomed)

        for r_cand in radii: #larget _ smallest; stop at first occlusion-free
            t_probe = time.time()
            w2c = build_pos_fn(rot, target_3d, r_cand)

            #Low-res depth probe
            raw_depth = render_fn(w2c, W_low, H_low) # [H_low, W_low, 7]
            median_depth_map = raw_depth[..., 6] # channel 6 = median depth

            patch = median_depth_map[cy_low - ph: cy_low + ph,
                                     cx_low - pw: cx_low  +pw]
            valid_patch = patch[patch > 0.01]
            probe_ms = (time.time() - t_probe) * 1000

            if valid_patch.size == 0:
                print(f"[Strategy 2] r={r_cand:.2f}: empty patch _skip")
                continue

            #Expected depth: target Gaussians' Z in the probed camera space
            if target_xyz is not None:
                R_w2c = w2c[:3, :3]
                t_w2c  =w2c[:3, 3]
                target_cam = (R_w2c @ target_xyz.T).T + t_w2c   #[K, 3]
                valid_z = target_cam[:, 2][target_cam[:, 2] > 0]

                #expected_depth = float(np.median(valid_z)) if len(valid_z) > 0 else r_cand

                #Based on how close to the nearest edge
                if len(valid_z) > 0:
                    expected_depth = np.median(valid_z) # Logging reference

                    #DEPTH BAND LOGIC (Dynamic min depth)
                    closest_target_z = float(np.min(valid_z))

                    occlusion_threshold = closest_target_z * 0.85
                else:
                    expected_depth = r_cand
                    occlusion_threshold = r_cand * 0.7
            else:
                expected_depth = r_cand
                occlusion_threshold = r_cand * 0.7
            
            #Pixels with depth < 70% of expected _ non-target Gaussian in front
            #occluded_ratio = (valid_patch < expected_depth * 0.7).sum() / valid_patch.size
            # Pixels with depth < occlusion_threshold are floaters/occluders sitting 
            # in the empty air between the lens and the nearest edge of the object.
            occluded_ratio = (valid_patch < occlusion_threshold ).sum() / valid_patch.size
            print(f"[Strategy2] r={r_cand:.3f} expected_depth={expected_depth:.3f} occlusion_thresh={occlusion_threshold:.3f} occlusion={occluded_ratio:.2f} "
                  " ({probe_ms:.0f}ms)")

            if occluded_ratio < occlusion_thresh:
                chosen_radius = r_cand
                break   #take the LARGEST acceptable radius

        final_w2c = build_pos_fn(rot, target_3d, chosen_radius)
        print(f"[Strategy2] Final radius={chosen_radius:.3f} (Strategy1 initial={r_initial:.3f})")


        results.append({
            'chosen_w2c'   : final_w2c,
            'chosen_radius': chosen_radius,
            'r_initial'    : r_initial,
            'roi'          : roi,
        }) 

    return results

#Debugging functions:
def debug_pixel_to_voxel(px, py, depth_map, w2c, W, H, fovX, fovY, scene_center, bound, grid_size, device, density_grid, density_bitfield):                                                                          
    """                                                                                                                          
    Given a prompt pixel (px, py) in a centroid view, compute:                                                                   
    - The 3D world point at that pixel                                                                                           
    - Its shifted coordinates (voxel grid space)                                                                                 
    - The morton-encoded voxel_idx                                                                                               
    - The density at that voxel                                                                                                  
                                                                                                                                
    This is the GS equivalent of NeRF's ray marching debug trace.                                                                
    """                                                                                                                          
    import raymarching                                                                                                              
                                                                                                                                
    # 1. Get depth at the prompt pixel (use median depth, channel 6)                                                            
    z_depth = depth_map[py, px, 6]  # median depth from 2DGS
    print(f"[DEBUG] Pixel ({px}, {py}): median_depth = {z_depth}")
                                                                                                                                
    if z_depth <= 0:                                                                                                             
        print(f"[DEBUG] Invalid depth at pixel ({px}, {py})")
        return None                                                                                                              
                                                                                                                                
    # 2. Unproject pixel to 3D camera space              
    fx = W / (2.0 * math.tan(fovX / 2.0))
    fy = H / (2.0 * math.tan(fovY / 2.0))
    cx, cy = W / 2.0, H / 2.0   

    # Direction in camera space (COLMAP: +Z forward)                                                                             
    p_cam = np.array([
        (px - cx) / fx * z_depth,                                                                                                
        (py - cy) / fy * z_depth,
        z_depth
    ], dtype=np.float32)

    # 3. Transform to world space using c2w
    c2w = np.linalg.inv(w2c).astype(np.float32)
    p_world = c2w[:3, :3] @ p_cam + c2w[:3, 3]
    print(f"[DEBUG] 3D world point: {p_world}")

    # 4. Shift to voxel grid coordinates (origin = scene_center)
    scene_center_np = scene_center.cpu().numpy()
    p_shifted = p_world - scene_center_np
    print(f"[DEBUG] Shifted point: {p_shifted}")
    print(f"[DEBUG] scene_center: {scene_center_np}")
    print(f"[DEBUG] bound: {bound}, grid_size: {grid_size}")

    # 5. Check if point is inside the voxel grid [-bound, bound]
    if np.any(np.abs(p_shifted) >= bound):
        print(f"[DEBUG] WARNING: Point is OUTSIDE the voxel grid!")
        return None

    # 6. Compute morton index using the same function as build_divas_gs_voxel_grid
    p_tensor = torch.tensor(np.array([p_shifted]), dtype=torch.float32, device=device)
    gs_mip = int(math.ceil(math.log2(bound)))
    mips = torch.full((1,),  gs_mip, dtype=torch.int32, device=device)
    grid_indices = torch.zeros(1, dtype=torch.int32, device=device)
    raymarching.get_morton_indices_batch(
        p_tensor, mips, 1, bound, grid_size, grid_indices
    )
    voxel_idx = grid_indices[0].item()

    # 7. Query density and segmentation state
    density_val = density_grid[voxel_idx].item()

    # Check the bitfield too
    byte_idx = voxel_idx // 8
    bit_shift = voxel_idx % 8
    is_dense = bool(density_bitfield[byte_idx].item() & (1 << bit_shift))

    print(f"[DEBUG] voxel_idx: {voxel_idx}")
    print(f"[DEBUG] density_grid[{voxel_idx}] = {density_val}")
    print(f"[DEBUG] density_bitfield active: {is_dense}")
    print(f"[DEBUG] Would pass density_thresh=10? {density_val >= 10}")
    print(f"[DEBUG] Would pass density_thresh=0.5? {density_val >= 0.5}")

    return voxel_idx