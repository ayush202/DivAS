import math
import trimesh
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import raymarching
import segmentation
from .utils import custom_meshgrid
from torch_efficient_distloss import eff_distloss

from files.code_files.helper import RenderMode

@torch.cuda.amp.autocast(enabled=False)
def sample_pdf_sanerf(bins, weights, T, perturb=False):
    #This implementation is from sanerf
    # bins: [N, T0+1]
    # weights: [N, T0]
    # return: [N, T]

    N, T0 = weights.shape
    weights = weights + 0.01  # prevent NaNs
    weights_sum = torch.sum(weights, -1, keepdim=True)  # [N, 1]
    pdf = weights / weights_sum
    cdf = torch.cumsum(pdf, -1).clamp(max=1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)  # [N, T+1]

    u = torch.linspace(0.5 / T, 1 - 0.5 / T, steps=T).to(weights.device)
    u = u.expand(N, T)

    if perturb:
        u = u + (torch.rand_like(u) - 0.5) / T

    u = u.contiguous()

    inds = torch.searchsorted(cdf, u, right=True)  # [N, t]

    below = torch.clamp(inds - 1, 0, T0)
    above = torch.clamp(inds, 0, T0)

    cdf_g0 = torch.gather(cdf, -1, below)
    cdf_g1 = torch.gather(cdf, -1, above)
    bins_g0 = torch.gather(bins, -1, below)
    bins_g1 = torch.gather(bins, -1, above)

    bins_t = torch.clamp(torch.nan_to_num(
        (u - cdf_g0) / (cdf_g1 - cdf_g0)), 0, 1)  # [N, t]
    bins = bins_g0 + bins_t * (bins_g1 - bins_g0)  # [N, t]

    return bins



def sample_pdf(bins, weights, n_samples, det=False):
    # This implementation is from NeRF
    # bins: [B, T], old_z_vals
    # weights: [B, T - 1], bin weights.
    # return: [B, n_samples], new_z_vals

    # Get pdf
    weights = weights + 1e-5  # prevent nans
    pdf = weights / torch.sum(weights, -1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    # Take uniform samples
    if det:
        u = torch.linspace(0. + 0.5 / n_samples, 1. - 0.5 / n_samples, steps=n_samples).to(weights.device)
        u = u.expand(list(cdf.shape[:-1]) + [n_samples])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [n_samples]).to(weights.device)

    # Invert CDF
    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], -1)  # (B, n_samples, 2)

    matched_shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, inds_g)

    denom = (cdf_g[..., 1] - cdf_g[..., 0])
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])

    return samples


def plot_pointcloud(pc, color=None):
    # pc: [N, 3]
    # color: [N, 3/4]
    print('[visualize points]', pc.shape, pc.dtype, pc.min(0), pc.max(0))
    pc = trimesh.PointCloud(pc, color)
    # axis
    axes = trimesh.creation.axis(axis_length=4)
    # sphere
    sphere = trimesh.creation.icosphere(radius=1)
    trimesh.Scene([pc, axes, sphere]).show()

@torch.cuda.amp.autocast(enabled=False)
def contract(x):
    # x:[..., C]
    shape, C = x.shape[:-1], x.shape[-1]
    x = x.view(-1, C)
    mag, idx = x.abs().max(1, keepdim=True) # [N,1], [N,1]
    scale = 1 / mag.repeat(1, C)
    scale.scatter_(1, idx, (2 - 1 / mag) / mag)
    z = torch.where(mag < 1, x, x*scale)
    return z.view(*shape, C)

def spacing_fn(x):
    return torch.where(x < 1, x / 2, 1 - 1 / (2 * x))

def spacing_fn_inv(x):
    return torch.where(x < 0.5, 2 * x, 1 / (2 - 2 * x))

@torch.cuda.amp.autocast(enabled=False)
def proposal_loss(all_bins, all_weights):
    # all_bins: list of [N, T+1]
    # all_weights: list of [N, T]

    def loss_interlevel(t0, w0, t1, w1):
        # t0, t1: [N, T+1]
        # w0, w1: [N, T]
        cw1 = torch.cat([torch.zeros_like(w1[..., :1]),
                        torch.cumsum(w1, dim=-1)], dim=-1)
        inds_lo = (torch.searchsorted(
            t1[..., :-1].contiguous(), t0[..., :-1].contiguous(), right=True) - 1).clamp(0, w1.shape[-1] - 1)
        inds_hi = torch.searchsorted(t1[..., 1:].contiguous(
        ), t0[..., 1:].contiguous(), right=True).clamp(0, w1.shape[-1] - 1)

        cw1_lo = torch.take_along_dim(cw1[..., :-1], inds_lo, dim=-1)
        cw1_hi = torch.take_along_dim(cw1[..., 1:], inds_hi, dim=-1)
        w = cw1_hi - cw1_lo

        return (w0.detach() - w).clamp(min=0) ** 2 / (w0.detach() + 1e-5)

    bins_ref = all_bins[-1].detach()
    weights_ref = all_weights[-1].detach()
    loss = 0
    for bins, weights in zip(all_bins[:-1], all_weights[:-1]):
        loss += loss_interlevel(bins_ref, weights_ref, bins, weights).mean()

    return loss

@torch.cuda.amp.autocast(enabled=False)
def distort_loss(bins, weights):
    # bins: [N, T+1]
    # weights: [N, T]

    intervals = bins[..., 1:] - bins[..., :-1]
    mid_points = bins[..., :-1] + intervals / 2

    loss = eff_distloss(weights, mid_points, intervals)

    return loss


@torch.cuda.amp.autocast(enabled=False)
def near_far_from_aabb(rays_o, rays_d, aabb, min_near=0.05):
    # rays: [N, 3], [N, 3]
    # bound: int, radius for ball or half-edge-length for cube
    # return near [N, 1], far [N, 1]

    tmin = (aabb[:3] - rays_o) / (rays_d + 1e-15)  # [N, 3]
    tmax = (aabb[3:] - rays_o) / (rays_d + 1e-15)
    near = torch.where(tmin < tmax, tmin, tmax).amax(dim=-1, keepdim=True)
    far = torch.where(tmin > tmax, tmin, tmax).amin(dim=-1, keepdim=True)
    # if far < near, means no intersection, set both near and far to inf (1e9 here)
    mask = far < near
    near[mask] = 1e9
    far[mask] = 1e9
    # restrict near to a minimal value
    near = torch.clamp(near, min=min_near)

    return near, far

def collect_metadata_maps(weights, sigmas, xyzs, rays_o, cam_fwd, cumulative_weight):
    # --- START OF METADATA CALCULATION ---
    max_weight_indices = torch.argmax(weights, dim=-1, keepdim=True)
    #max_weight = torch.gather(weights, -1, max_weight_indices).squeeze(-1)
    density_max_weight = torch.gather(sigmas, -1, max_weight_indices).squeeze(-1)
    

    # 1. Calculate depth_min: depth of the *first* sample with weight > 1e-4
    vec_to_pos = xyzs - rays_o.unsqueeze(1) 

    # Project the vector onto the forward axis to get Z-depth for every sample
    z_depths = torch.abs(torch.sum(vec_to_pos * cam_fwd, dim=-1))
    significant_samples_mask = weights > 1e-4
    #Replace non-significant depths with infinity, then find the minimum
    masked_z_depths = torch.where(significant_samples_mask, z_depths, torch.inf)
    depth_min = torch.min(masked_z_depths, dim=-1).values
    depth_min[torch.isinf(depth_min)] = 0 # Handle rays with no significant samples

    # 2. Calculate depth_max: depth of the *first* sample with weights_sum >= cumulative_weight
    weights_sum_cumulative = torch.cumsum(weights, dim=-1)
    threshold_mask = weights_sum_cumulative >= cumulative_weight
    #Replace non-qualifying depths with infinity, then find the minimum
    masked_z_depths_max = torch.where(threshold_mask, z_depths, torch.inf)
    depth_max = torch.min(masked_z_depths_max, dim=-1).values
    depth_max[torch.isinf(depth_max)] = 0 #Handle rays that never reach the threshold

    #depth_max_weight = torch.gather(z_depths, -1, max_weight_indices).squeeze(-1)
    #==============DEPTH-max-weight replaced with Expected_Depth =====================
    numerator = torch.sum(weights * z_depths, dim=-1)
    denominator = torch.sum(weights, dim=-1)
    depth_max_weight = numerator / (denominator + 1e-6)  # ← 100% weighted average

    depth_max_weight = torch.where(
        torch.isinf(depth_max_weight) | torch.isnan(depth_max_weight),
        depth_max,
        depth_max_weight
    )
    #====================Finished fixing the max-weight depth =======================

    #3. Calculate num_samples: count of samples where (weight > 1e-4) AND (previous_weight_sum < cumulative_weight)
    #get the cumulative sum *before* the current sample by padding and shifting
    prev_weight_sum_cumulative = torch.nn.functional.pad(weights_sum_cumulative, (1, -1))
    num_samples_mask = (weights > 1e-4) & (prev_weight_sum_cumulative <= cumulative_weight)
    num_samples = torch.sum(num_samples_mask, dim=-1).to(torch.int32)

    #4. Calculate the depth_expected for the accumulation of 75% of the samples
    end_indices = torch.argmax(threshold_mask.to(torch.int), dim=-1)
    n_rays, n_samples = weights.shape
    sample_indices_grid = torch.arange(n_samples, device=weights.device).expand(n_rays, -1)
    #Compare the grid to the end index for each ray
    expected_depth_mask = sample_indices_grid <= end_indices.unsqueeze(-1)
    # For rays that never cross the threshold, argmax returns 0. If weight[0] < cumulative_weight, this is wrong.
    # So, we also check if the total sum for that ray ever reached cumulative_weight.
    never_reached_mask = weights_sum_cumulative.max(dim=-1).values < cumulative_weight
    # If a ray never reached the threshold, its mask should be all False (discard all samples).
    expected_depth_mask[never_reached_mask, :] = False

    # Use this mask to get only the relevant weights
    relevant_weights = torch.where(expected_depth_mask, weights, 0.0)

    # Calculate the weighted average of depths using only these relevant weights
    numerator = torch.sum(relevant_weights * z_depths, dim=-1) # This is the weighted sum what CUDA kernel kernel_rays_composite also computed earlier
    denominator = torch.sum(relevant_weights, dim=-1) 
    depth_expected = numerator / (denominator + 1e-6) #This is weighted average
    #depth_expected = numerator

    return torch.stack([depth_min, depth_max, depth_max_weight , depth_expected, num_samples], dim=-1), density_max_weight, z_depths
    # --- END OF METADATA CALCULATION ---

#Debugging functions
def print_pixel_logs(ray_indices, weights, rays_t, sigmas, rays_o, rays_d, xyzs, cam_fwd, cascade, bound, grid_size ,**kwargs):

    for key, val in ray_indices.items():
        weight_sum_debug = 0
        weighted_depth_debug = 0
        weighted_z_depth_debug = 0
        ray_id = key
        W = kwargs['W']
        debug_x = int(val % W)
        debug_y = int(val / W)

        all_rays_t = rays_t[ray_id, :]
        all_xyzs = rays_o[ray_id].unsqueeze(0) + rays_d[ray_id].unsqueeze(0) * all_rays_t.unsqueeze(1)
        all_xyzs = all_xyzs.contiguous()
        voxel_indices_tensor = torch.empty(all_xyzs.shape[0], dtype=torch.int32, device=all_xyzs.device).contiguous()
        voxel_pos_tensor = torch.empty((all_xyzs.shape[0], 3), dtype=torch.float32, device=all_xyzs.device).contiguous()
        print(f'ray_indices {ray_indices} xyzs:{all_xyzs.shape} bound {bound} cascade {cascade}')

        raymarching.get_voxel_indices_batch(
            all_xyzs,
            cascade,
            bound,
            grid_size,
            voxel_indices_tensor,
            voxel_pos_tensor
        )    

        start_acc = False
        for j in range(weights.shape[-1]):
            t = rays_t[ray_id, j]
            sigma = sigmas[ray_id, j]
            weight = weights[ray_id, j]
            transmittance = weights[ray_id, j]
            ray_d = rays_d[ray_id]

            pos = rays_o[ray_id] + t * ray_d
            voxel_pos = voxel_pos_tensor[j]
            
            vec_to_pos = pos - rays_o[ray_id]
            vec_to_voxel = voxel_pos - rays_o[ray_id]
            closest_depth_on_ray = torch.dot(vec_to_voxel, ray_d)

            z_depth = torch.sum(vec_to_pos * cam_fwd, dim=-1)
            depth = weight * t

            if j == 7:
                print(f'cam_fwd {cam_fwd} rays_o[ray_id {rays_o[ray_id]}]\n\n')

            voxel_idx = voxel_indices_tensor[j].item()

            if not start_acc and weight > 1e-4:
                start_acc = True

            if start_acc:
                weighted_depth_debug += depth 
                weighted_z_depth_debug += weight * z_depth
            
            weight_sum_debug += weight
            #current_avg_weight_depth = weighted_expected_depth_debug / (weight_sum_debug + 1e-6)


            print(f"\n[Pixel:[{debug_x}, {debug_y}] | Sample {j:03d}] delta={t:.4f} | voxel_idx {voxel_idx} | pos=[{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] | "
                f"sigma={sigma:.4f} | weight={weight:.4f} | voxel_pos=[{voxel_pos[0]:.4f}, {voxel_pos[1]:.4f}, {voxel_pos[2]:.4f}]"
                f"T={transmittance:.4f} | weight_sum={weight_sum_debug:.4f} | depth={depth:.4f} | z_depth={z_depth:.4f}|"
                f"expected_depth={weighted_depth_debug:.4f} | expected_z_depth={weighted_z_depth_debug:.4f}| "
                f" ray_d=[{ray_d[0]:.4f}, {ray_d[1]:.4f}, {ray_d[2]:.4f}] | vec_to_voxel=[{vec_to_voxel[0]:.4f}, "
                f"{vec_to_voxel[1]:.4f}, {vec_to_voxel[2]:.4f}] closest_depth_on_ray {closest_depth_on_ray}| \n")

def print_segment_pixel_logs(ray_indices, weights, sigmas, xyzs, rays_o, is_segment_mask, voxel_indices, cam_fwd, cascade, bound ,**kwargs):

    for key, val in ray_indices.items():
        weight_sum_debug = 0
        weighted_z_depth_debug = 0
        ray_id = key
        W = kwargs['W']
        debug_x = int(val % W)
        debug_y = int(val / W)

        all_xyzs = xyzs.contiguous()
        print(f'ray_indices in segment pixel {ray_indices} xyzs{all_xyzs.shape} bound {bound} cascade {cascade}')    

        start_acc = False
        for j in range(weights.shape[-1]):
            sigma = sigmas[ray_id, j]
            weight = weights[ray_id, j]
            transmittance = weights[ray_id, j]

            pos = xyzs[ray_id, j]
            vec_to_pos = pos - rays_o[ray_id]
            z_depth = torch.sum(vec_to_pos * cam_fwd, dim=-1)

            voxel_idx = voxel_indices[ray_id, j].item()

            if not start_acc and weight > 1e-4:
                start_acc = True

            if start_acc:
                weighted_z_depth_debug += weight * z_depth
            
            weight_sum_debug += weight
            current_avg_z_depth = weighted_z_depth_debug / (weight_sum_debug + 1e-6)


            print(f"[Pixel:[{debug_x}, {debug_y}] | Sample {j:03d}]| voxel_idx {voxel_idx} | pos=[{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] | "
                f"sigma={sigma:.4f} | weight={weight:.4f} | T={transmittance:.4f} is_segmented={is_segment_mask[ray_id, j]} | "
                f"weight_sum={weight_sum_debug:.4f} | depth={z_depth:.4f} | expected_z_depth={current_avg_z_depth:.4f}")

class NeRFRenderer(nn.Module):
    def __init__(self,
                 opt=None,
                 bound=1,
                 cuda_ray=False,
                 density_scale=1, # scale up deltas (or sigmas), to make the density grid more sharp. larger value than 1 usually improves performance.
                 min_near=0.2,
                 density_thresh=0.01,
                 bg_radius=-1
                 ):
        super().__init__()
        self.opt = opt
        
        #The world-space bound for ray marching
        self.real_bound = opt.bound

        # The grid-space bound foe network querying
        if hasattr(self.opt, 'contract') and self.opt.contract:
            self.bound = 2
            self.grid_size = 256
        else:
            self.bound = opt.bound
            self.grid_size = 128
        
        print(f'NERF GRID SIZE SET TO {self.grid_size}')

        #Hyperparam
        self.cumulative_weight = opt.cumulative_weight #This weight is used for inference step for colelcting different depth values
        print(f'cumulative_weight set to {self.cumulative_weight}')

        #print(f'Inside renderer file self.bound {self.bound} opt.bound {opt.bound} self.real_bound {self.real_bound}')
        self.cascade = 1 + math.ceil(math.log2(self.bound)) # Use teh grid bound for cascade calculation
        self.density_scale = density_scale
        self.min_near = min_near
        self.density_thresh = density_thresh
        self.bg_radius = bg_radius # radius of the background sphere.

        self.render_mode = RenderMode.RGB # default render mode
        self.depth_scale = 1.0 / bound

        self.m_render_segment = False # whether to render segmentation or not
        self.render_alpha = 0.0 #How much transparency for the non-segmented voxels
        self.overlay_alpha = 0.7  # Blending factor for the overlay (0 = full overlay, 1 = full NeRF)
        self.overlay_color_init = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

        # prepare aabb with a 6D tensor (xmin, ymin, zmin, xmax, ymax, zmax)
        # NOTE: aabb (can be rectangular) is only used to generate points, we still rely on bound (always cubic) to calculate density grid and hashing.
        aabb_train = torch.FloatTensor([-self.real_bound, -self.real_bound, -self.real_bound, self.real_bound, self.real_bound, self.real_bound])
        aabb_infer = aabb_train.clone()
        self.register_buffer('aabb_train', aabb_train)
        self.register_buffer('aabb_infer', aabb_infer)

        # extra state for cuda raymarching
        self.cuda_ray = cuda_ray
    
        # density grid
        density_grid = torch.zeros([self.cascade, self.grid_size ** 3]) # [CAS, H * H * H]
        density_bitfield = torch.zeros(self.cascade * self.grid_size ** 3 // 8, dtype=torch.uint8) # [CAS * H * H * H // 8]
        self.register_buffer('density_grid', density_grid)
        self.register_buffer('density_bitfield', density_bitfield)
        self.mean_density = 0
        self.density_grid_decay = 0.95
        self.iter_density = 0
        
        if cuda_ray:
            # step counter
            step_counter = torch.zeros(16, 2, dtype=torch.int32) # 16 is hardcoded for averaging...
            self.register_buffer('step_counter', step_counter)
            self.mean_count = 0
            self.local_step = 0
        
        self.NERF_SCALE = 0.33 #Taken based on raymarching.h
    
    def forward(self, x, d):
        raise NotImplementedError()

    # separated density and color query (can accelerate non-cuda-ray mode.)
    def density(self, x):
        raise NotImplementedError()

    def color(self, x, d, mask=None, **kwargs):
        raise NotImplementedError()

    def reset_extra_state(self):
        if not self.cuda_ray:
            return 
        # density grid
        self.density_grid.zero_()
        self.mean_density = 0
        self.iter_density = 0
        # step counter
        self.step_counter.zero_()
        self.mean_count = 0
        self.local_step = 0
    
    def run(self, rays_o, rays_d, num_steps=128, upsample_steps=128, bg_color=None, perturb=False, gui_mode=False,
            update_proposal=False, ray_indices=None, render_mode=RenderMode.RGB, pose=None, **kwargs):
        # rays_o, rays_d: [B, N, 3], assumes B == 1
        # bg_color: [3] in range [0, 1]
        #gui_mode: bool, iftrue, use a faster 2-pass render path for real-time interactivity
        # return: image: [B, N, 3], depth: [B, N]


        prefix = rays_o.shape[:-1]
        rays_o = rays_o.contiguous().view(-1, 3)
        rays_d = rays_d.contiguous().view(-1, 3)
        

        N = rays_o.shape[0] # N = B * N, in fact
        device = rays_o.device

        # choose aabb
        aabb = self.aabb_train if self.training else self.aabb_infer

        # sample steps
        nears, fars = near_far_from_aabb(rays_o, rays_d, aabb, self.min_near)
                      #raymarching.near_far_from_aabb(rays_o, rays_d, aabb, self.min_near, self.opt.contract) misses sharp colors
        #nears.unsqueeze_(-1)  use when CUDA variant applied
        #fars.unsqueeze_(-1) use when CUDA variant applied


        if bg_color is None:
            bg_color = 1 if self.render_mode != RenderMode.BINARY_MASK else 0
        
        results = {}
        
        if not self.training and gui_mode:
           
            if self.opt.contract:
                # UNBOUNDED SCENE: Use linear-in-disparity sampling

                # Remap to disparity space for more efficient sampling
                s_nears = spacing_fn(nears)
                s_fars = spacing_fn(fars)

                # Sample linearly in this new warped space
                bins = torch.linspace(0.0, 1.0, num_steps, device=device).unsqueeze(0)
                bins = bins.expand((N, num_steps))
                
                # Perturb samples in the warped space
                if perturb:
                    bins = bins + (torch.rand_like(bins) - 0.5) / num_steps
                    bins = bins.clamp(0, 1)

                # Invert back to real depth values (z_vals)
                z_vals = spacing_fn_inv(s_nears * (1 - bins) + s_fars * bins)
            
            else:
                # BOUNDED SCENE: Use original linear-in-depth sampling
                #print(f'nears = {nears.min().item()} ~ {nears.max().item()}, fars = {fars.min().item()} ~ {fars.max().item()}')

                z_vals = torch.linspace(0.0, 1.0, num_steps, device=device).unsqueeze(0) # [1, T]
                z_vals = z_vals.expand((N, num_steps)) # [N, T]
                z_vals = nears + (fars - nears) * z_vals # [N, T], in [nears, fars]

                # perturb z_vals
            
                if perturb:
                    sample_dist = (fars - nears) / num_steps
                    z_vals = z_vals + (torch.rand(z_vals.shape, device=device) - 0.5) * sample_dist
                    #z_vals = z_vals.clamp(nears, fars) # avoid out of bounds xyzs.

            sample_dist = (fars - nears) / num_steps
            # generate xyzs
            xyzs = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * z_vals.unsqueeze(-1) # [N, 1, 3] * [N, T, 1] -> [N, T, 3]
            xyzs = torch.min(torch.max(xyzs, aabb[:3]), aabb[3:]) # a manual clip.

            if self.opt.contract:
                xyzs = contract(xyzs)

            #plot_pointcloud(xyzs.reshape(-1, 3).detach().cpu().numpy())

            # query SDF and RGB
            density_outputs = self.density(xyzs.reshape(-1, 3))

            #sigmas = density_outputs['sigma'].view(N, num_steps) # [N, T]
            for k, v in density_outputs.items():
                density_outputs[k] = v.view(N, num_steps, -1)

            #print(f'\nInside run() function upsample_step {upsample_steps}')

            # upsample z_vals (nerf-like)
            if upsample_steps > 0:
                with torch.no_grad():

                    deltas = z_vals[..., 1:] - z_vals[..., :-1] # [N, T-1]
                    deltas = torch.cat([deltas, sample_dist * torch.ones_like(deltas[..., :1])], dim=-1)

                    alphas = 1 - torch.exp(-deltas * self.density_scale * density_outputs['sigma'].squeeze(-1)) # [N, T]
                    alphas_shifted = torch.cat([torch.ones_like(alphas[..., :1]), 1 - alphas + 1e-15], dim=-1) # [N, T+1]
                    weights = alphas * torch.cumprod(alphas_shifted, dim=-1)[..., :-1] # [N, T]

                    # sample new z_vals
                    z_vals_mid = (z_vals[..., :-1] + 0.5 * deltas[..., :-1]) # [N, T-1]
                    new_z_vals = sample_pdf(z_vals_mid, weights[:, 1:-1], upsample_steps, det=not self.training).detach() # [N, t]

                    new_xyzs = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * new_z_vals.unsqueeze(-1) # [N, 1, 3] * [N, t, 1] -> [N, t, 3]
                    new_xyzs = torch.min(torch.max(new_xyzs, aabb[:3]), aabb[3:]) # a manual clip.

                    if self.opt.contract:
                        new_xyzs = contract(new_xyzs)

                # only forward new points to save computation
                new_density_outputs = self.density(new_xyzs.reshape(-1, 3))
                #new_sigmas = new_density_outputs['sigma'].view(N, upsample_steps) # [N, t]
                for k, v in new_density_outputs.items():
                    new_density_outputs[k] = v.view(N, upsample_steps, -1)

                # re-order
                z_vals = torch.cat([z_vals, new_z_vals], dim=1) # [N, T+t]
                z_vals, z_index = torch.sort(z_vals, dim=1)

                xyzs = torch.cat([xyzs, new_xyzs], dim=1) # [N, T+t, 3]
                xyzs = torch.gather(xyzs, dim=1, index=z_index.unsqueeze(-1).expand_as(xyzs))

                for k in density_outputs:
                    tmp_output = torch.cat([density_outputs[k], new_density_outputs[k]], dim=1)
                    density_outputs[k] = torch.gather(tmp_output, dim=1, index=z_index.unsqueeze(-1).expand_as(tmp_output))

            deltas = z_vals[..., 1:] - z_vals[..., :-1] # [N, T+t-1]
            deltas = torch.cat([deltas, sample_dist * torch.ones_like(deltas[..., :1])], dim=-1)
            alphas = 1 - torch.exp(-deltas * self.density_scale * density_outputs['sigma'].squeeze(-1)) # [N, T+t]
            alphas_shifted = torch.cat([torch.ones_like(alphas[..., :1]), 1 - alphas + 1e-15], dim=-1) # [N, T+t+1]
            weights = alphas * torch.cumprod(alphas_shifted, dim=-1)[..., :-1] # [N, T+t]

            dirs = rays_d.view(-1, 1, 3).expand_as(xyzs)
            for k, v in density_outputs.items():
                density_outputs[k] = v.view(-1, v.shape[-1])

            mask = weights > 1e-4 # hard coded
            rgbs = self.color(xyzs.reshape(-1, 3), dirs.reshape(-1, 3), mask=mask.reshape(-1), **density_outputs)
            rgbs = rgbs.view(N, -1, 3) # [N, T+t, 3]

            #print(xyzs.shape, 'valid_rgb:', mask.sum().item())
            # calculate weight_sum (mask)
            weights_sum = weights.sum(dim=-1) # [N]
            
            # calculate depth 
            ori_z_vals = ((z_vals - nears) / (fars - nears)).clamp(0, 1)
            depth = torch.sum(weights * ori_z_vals, dim=-1)

            # calculate color
            image = torch.sum(weights.unsqueeze(-1) * rgbs, dim=-2) # [N, 3], in [0, 1]

            # mix background color
            if self.bg_radius > 0:
                # use the bg model to calculate bg_color
                sph = raymarching.sph_from_ray(rays_o, rays_d, self.bg_radius) # [N, 2] in [-1, 1]
                bg_color = self.background(sph, rays_d.reshape(-1, 3)) # [N, 3]
            elif bg_color is None:
                bg_color = 0
                
            image = image + (1 - weights_sum).unsqueeze(-1) * bg_color

            image = image.view(*prefix, 3)
            depth = depth.view(*prefix)

            # tmp: reg loss in mip-nerf 360
            # z_vals_shifted = torch.cat([z_vals[..., 1:], sample_dist * torch.ones_like(z_vals[..., :1])], dim=-1)
            # mid_zs = (z_vals + z_vals_shifted) / 2 # [N, T]
            # loss_dist = (torch.abs(mid_zs.unsqueeze(1) - mid_zs.unsqueeze(2)) * (weights.unsqueeze(1) * weights.unsqueeze(2))).sum() + 1/3 * ((z_vals_shifted - z_vals_shifted) * (weights ** 2)).sum()

            results =  {
                'depth': depth,
                'image': image,
                'weights_sum': weights_sum,
            }
            results['depth_range_max'] = None
            results['density'] = None
        
        else:
            # --- FULL PROPOSAL Network render path
            if self.training: all_bins, all_weights = [], []
            if self.opt.contract: s_nears, s_fars = spacing_fn(nears), spacing_fn(fars)

            bins, weights = None, None
            overlay_alpha = self.overlay_alpha
            overlay_color_init = self.overlay_color_init.to(device)

            for prop_iter in range(len(self.opt.num_steps_list)):
                if prop_iter == 0:
                    bins = torch.linspace(0, 1, self.opt.num_steps_list[prop_iter] + 1, device=device).unsqueeze(0)
                    bins = bins.expand(N, -1)
                    
                    if perturb:
                        bins = bins + (torch.rand_like(bins) - 0.5) / (self.opt.num_steps_list[prop_iter])
                        bins = bins.clamp(0,1)
                
                else:
                    bins = sample_pdf_sanerf(bins, weights, self.opt.num_steps_list[prop_iter] + 1, perturb).detach()
                
                real_bins = spacing_fn_inv(s_nears * (1 - bins) + s_fars * bins)

                rays_t = (real_bins[..., 1:] + real_bins[..., :-1]) / 2
                xyzs = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * rays_t.unsqueeze(2)

                if self.opt.contract:
                    xyzs = contract(xyzs)

                if prop_iter != len(self.opt.num_steps_list) - 1:
                    with torch.set_grad_enabled(update_proposal):
                        sigmas = self.density(xyzs, proposal=prop_iter)['sigma']
                else:
                    dirs = rays_d.view(-1, 1 , 3).expand_as(xyzs)
                    dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True)
                    outputs = self(xyzs, dirs)
                    sigmas = outputs['sigma']
                    colors = outputs['color']
                    geo_feat = outputs['geo_feat']
                
                    #generate based on different RenderMode
                    sample_values = colors

                    if self.render_mode == RenderMode.SEGMENT or self.render_mode == RenderMode.OVERLAY_MASK or self.render_mode == RenderMode.BINARY_MASK:
                         #Segmentation related variables
                        is_segment_mask = torch.empty_like(sigmas, dtype=torch.bool, device=device).contiguous()
                        voxel_indices = torch.zeros_like(sigmas, dtype=torch.int32, device=device).contiguous()
                        
                        raymarching.is_voxel_segmented_batch(xyzs, self.segmentation_bitfield, self.cascade, self.bound, self.grid_size, is_segment_mask, voxel_indices)
                        
                    elif self.render_mode == RenderMode.DEPTH:
                        #Calculate the Z-depth (distabce from camera plane)
                        cam_fwd = pose[0, :3, 2].to(torch.float32).to(device).contiguous()

                        vec_to_pos = xyzs - rays_o.unsqueeze(1)
                        z_depth = torch.sum(vec_to_pos * cam_fwd, dim=-1, keepdim=True)
                        depth_scale = 1.0 / self.NERF_SCALE

                        #Make it a grayscale color by repeating the depth value across RGB channels
                        sample_values = (z_depth * depth_scale).expand(-1, -1, 3)
                    

                deltas = (real_bins[..., 1:] - real_bins[..., :-1])
                deltas_sigmas = deltas * sigmas

                # opaque background
                if self.opt.background == 'last_sample':
                    deltas_sigmas = torch.cat(
                        [deltas_sigmas[..., :-1], torch.full_like(deltas_sigmas[..., -1:], torch.inf)], dim=-1)

                alphas = 1 - torch.exp(-deltas_sigmas)
                if prop_iter == len(self.opt.num_steps_list) - 1 and self.render_mode == RenderMode.SEGMENT:
                    alphas = torch.where(
                        is_segment_mask,
                        alphas,
                        torch.full_like(alphas, self.render_alpha)
                    )
                        


                transmittance = torch.cumsum(deltas_sigmas[...,:-1], dim=-1)
                transmittance = torch.cat([torch.zeros_like(transmittance[..., :1]), transmittance], dim=-1)
                transmittance = torch.exp(-transmittance)
                weights = alphas * transmittance

                
                weights.nan_to_num_(0)

                if self.training:
                    all_bins.append(bins)
                    all_weights.append(weights)
            
            if not self.training:
                
                dtype=torch.float32
                cam_fwd = torch.empty(0, dtype=dtype, device=device)
                if pose is None:
                    raise ValueError("'pose' matrix is required for true depth at inference.")
                else:
                    cam_fwd = pose[0, :3, 2].to(dtype).to(device).contiguous() # [3] forward vector of the camera, in world space

                #Debugging purposes
                red_pixel = kwargs.get('red_pixel', False)
                if len(ray_indices) > 0:
                    debug_kwargs = kwargs.copy()
                    debug_kwargs.pop('bound', None)
                    
                    if self.render_mode == RenderMode.SEGMENT or self.render_mode == RenderMode.OVERLAY_MASK:
                        xyzs = xyzs.contiguous()
                        #print(f'xyzs {xyzs.shape} in debugging')
                        print_segment_pixel_logs(ray_indices, weights, sigmas, xyzs, rays_o, is_segment_mask, voxel_indices, cam_fwd, self.cascade, self.bound, **debug_kwargs)
                    else:
                        print_pixel_logs(ray_indices, weights, rays_t, sigmas, rays_o, rays_d, xyzs, cam_fwd, self.cascade, self.bound, self.grid_size, **debug_kwargs)
                            
                
                depth_range_max, density_max_weight, z_depths = collect_metadata_maps(weights, sigmas, xyzs, rays_o, cam_fwd, \
                                                                                      self.cumulative_weight)

            
            
            weights_sum = torch.sum(weights, dim=-1)
            if self.training:
                depth = torch.sum(weights * rays_t, dim=-1)
            else:
                depth = torch.sum(weights * z_depths, dim=-1)

            '''print(f'weights {weights.shape} rays_t {rays_t.shape} {sigmas.shape} depth {depth.shape} weights_sum {weights_sum.shape}')
            print(f'min {weights_sum.min()} max {weights_sum.max()} {weights_sum.mean()}')
            print(f'depth_min {depth_min.shape} depth_expected {depth_expected.shape} num_samples {num_samples.shape}')
            print(f'depth_range_max {depth_range_max.shape} prefix {prefix}')'''

            # Composite the intermediate features, then pass through view_mlp
            f_image = torch.sum(weights.unsqueeze(-1) * sample_values, dim=-2)
            if self.render_mode != RenderMode.DEPTH:
                image = torch.sigmoid(self.view_mlp(f_image))
            else:
                image = f_image


            if self.training:
                update_density_grid = kwargs.get('update_density_grid', False)
                if update_density_grid:
                    self._update_density_grid_from_samples(xyzs, sigmas, device)
                    if self.iter_density % 100 == 0:
                        self.packet_density_bitfield()

                results['num_points'] = xyzs.shape[0] * xyzs.shape[1]
                results['weights'] = weights
                
                if self.opt.lambda_proposal > 0 and update_proposal:
                    results['proposal_loss'] = proposal_loss(all_bins, all_weights)
                
                if self.opt.lambda_distort > 0:
                    results['distort_loss'] = distort_loss(bins, weights)
            
            if not self.training and self.render_mode == RenderMode.OVERLAY_MASK:
                # Overlay segmentation mask on image
                significant_segmented_samples = (weights > 1e-4) & is_segment_mask
                pixel_is_segmented = torch.any(significant_segmented_samples, dim=-1).to(device) #Shape [N]
                
                
                '''# Apply alpha blending where the pixel is segmented
                image = torch.where(
                    pixel_is_segmented.unsqueeze(-1), # Expand shape to [N, 1] for broadcasting
                    image * overlay_alpha + (1 - overlay_alpha) * overlay_color_init.to(image.dtype), # Blend if True
                    image  # Keep original NeRF color if False
                )'''
                binary_mask = torch.where(
                    pixel_is_segmented.unsqueeze(-1),
                    torch.ones_like(image), #White segmented
                    torch.zeros_like(image)
                )

            elif not self.training and self.render_mode == RenderMode.BINARY_MASK:
                # Create binary mask image
                significant_segmented_samples = (weights > 1e-4) & is_segment_mask
                pixel_is_segmented = torch.any(significant_segmented_samples, dim=-1).to(device) #Shape [N]
                
                # Set segmented pixels to white and non-segmented to black
                image = torch.where(
                    pixel_is_segmented.unsqueeze(-1), # Expand shape to [N, 1] for broadcasting
                    torch.ones_like(image),  # White for segmented pixels
                    torch.zeros_like(image)  # Black for non-segmented pixels
                )
                binary_mask = torch.empty_like(image, dtype=depth.dtype, device=image.device)
            else:
                binary_mask = torch.empty_like(image, dtype=depth.dtype, device=image.device)
            
            image = image + (1 - weights_sum).unsqueeze(-1) * bg_color
            
            if self.render_mode == RenderMode.SEGMENT:
                # Use a small epsilon for float comparison safety
                zero_weight_mask = weights_sum < 1e-4
                image[zero_weight_mask] = 1

            if not self.training and red_pixel and len(ray_indices) > 0:
                print(f'images {image.shape} min {image.min()} max {image.max()} ray_indices {ray_indices}')
                for key, val in ray_indices.items():
                    #if self.render_mode != RenderMode.SEGMENT:
                    image[key, 0] = 1
                    image[key, 1] = 0
                    image[key, 2] = 0
                    #else:
                    #print(f'red_pixel logs : key {key} {image[key]} {weights_sum[key]} {is_segment_mask[key]} voxel_idx {voxel_indices[key]} \n')


            image = image.view(*prefix, 3)
            depth = depth.view(*prefix)
            depth_range_max = depth_range_max.view(*prefix, 5) if not self.training else None
            density = density_max_weight.view(*prefix) if not self.training else None

            if binary_mask is not None:
                mask_reshaped = binary_mask.view(*prefix, 3) #reshape to spatial dim
                results['mask'] = mask_reshaped[..., 0]
            else:
                results['mask'] = binary_mask.view(*prefix)
             
            results['weights_sum'] = weights_sum
            results['depth'] = depth
            results['image'] = image
            results['depth_range_max'] = depth_range_max
            results['density'] = density

        return results

    def run_cuda(self, rays_o, rays_d, pose=None, dt_gamma=0, bg_color=None, perturb=False, force_all_rays=False, max_steps=1024, T_thresh=1e-4, **kwargs):
        # rays_o, rays_d: [B, N, 3], assumes B == 1
        # return: image: [B, N, 3], depth: [B, N]

        prefix = rays_o.shape[:-1]
        rays_o = rays_o.contiguous().view(-1, 3)
        rays_d = rays_d.contiguous().view(-1, 3)

        N = rays_o.shape[0] # N = B * N, in fact
        device = rays_o.device

        # pre-calculate near far
        nears, fars = raymarching.near_far_from_aabb(rays_o, rays_d, self.aabb_train if self.training else self.aabb_infer, self.min_near, self.opt.contract)

        # mix background color
        if self.bg_radius > 0:
            # use the bg model to calculate bg_color
            sph = raymarching.sph_from_ray(rays_o, rays_d, self.bg_radius) # [N, 2] in [-1, 1]
            bg_color = self.background(sph, rays_d) # [N, 3]
        elif bg_color is None:
            bg_color = 1

        results = {}

        if self.training:
            # setup counter
            counter = self.step_counter[self.local_step % 16]
            counter.zero_() # set to 0
            self.local_step += 1

            xyzs, dirs, deltas, rays = raymarching.march_rays_train(rays_o, rays_d, self.real_bound, self.density_bitfield, self.cascade, self.grid_size, nears, fars, counter, self.mean_count, perturb, 128, force_all_rays, dt_gamma, max_steps)
            #plot_pointcloud(xyzs.reshape(-1, 3).detach().cpu().numpy())

            
            sigmas, rgbs = self(xyzs, dirs)
            # density_outputs = self.density(xyzs) # [M,], use a dict since it may include extra things, like geo_feat for rgb.
            # sigmas = density_outputs['sigma']
            # rgbs = self.color(xyzs, dirs, **density_outputs)
            sigmas = self.density_scale * sigmas

            # special case for CCNeRF's residual learning
            if len(sigmas.shape) == 2:
                K = sigmas.shape[0]
                depths = []
                images = []
                for k in range(K):
                    weights_sum, depth, image = raymarching.composite_rays_train(sigmas[k], rgbs[k], deltas, rays, T_thresh)
                    image = image + (1 - weights_sum).unsqueeze(-1) * bg_color
                    depth = torch.clamp(depth - nears, min=0) / (fars - nears)
                    images.append(image.view(*prefix, 3))
                    depths.append(depth.view(*prefix))
            
                depth = torch.stack(depths, axis=0) # [K, B, N]
                image = torch.stack(images, axis=0) # [K, B, N, 3]

            else:

                weights_sum, depth, image = raymarching.composite_rays_train(sigmas, rgbs, deltas, rays, T_thresh)
                image = image + (1 - weights_sum).unsqueeze(-1) * bg_color
                depth = torch.clamp(depth - nears, min=0) / (fars - nears)
                image = image.view(*prefix, 3)
                depth = depth.view(*prefix)
                depth_range_max = torch.empty((*prefix, 4), dtype=torch.float32, device=device) # Required only at inference
                binary_mask = torch.empty(*prefix)
                density = torch.empty(*prefix, dtype=torch.float32, device=device) # Required only at inference
            
            results['weights_sum'] = weights_sum

        else:
           
            # allocate outputs 
            # if use autocast, must init as half so it won't be autocasted and lose reference.
            #dtype = torch.half if torch.is_autocast_enabled() else torch.float32
            # output should always be float32! only network inference uses half.
            dtype = torch.float32

            #print('Inside else part of run_cuda() function')
            
            weights_sum = torch.zeros(N, dtype=dtype, device=device)
            image = torch.zeros(N, 3, dtype=dtype, device=device).contiguous()
            depth = torch.zeros(N, dtype=dtype, device=device).contiguous()
            depth_range_max = torch.zeros(N, 6, dtype=dtype, device=device).contiguous() # (min depth, max_depth, max_weight_depth, expected_depth, num_samples, max_weight) for each ray i.e where sample resides
            density = torch.zeros(N, dtype=dtype, device=device).contiguous()
            binary_mask = torch.zeros(N, dtype=dtype, device=device).contiguous()

            cam_fwd = torch.empty(0, dtype=dtype, device=device)
            if pose is None:
                raise ValueError("'pose' matrix is required for true depth at inference.")
            else:
                cam_fwd = pose[0, :3, 2].to(dtype).to(device).contiguous() # [3] forward vector of the camera, in world space

            n_alive = N
            rays_alive = torch.arange(n_alive, dtype=torch.int32, device=device) # [N]
            rays_t = nears.clone() # [N]

            step = 0
            
            while step < max_steps:

                # count alive rays 
                n_alive = rays_alive.shape[0]
                
                # exit loop
                if n_alive <= 0:
                    break

                # decide compact_steps
                n_step = max(min(N // n_alive, 16 if not self.training else 8), 1) #Changed for faster inference

                xyzs, dirs, deltas = raymarching.march_rays(n_alive, n_step, rays_alive, rays_t, rays_o, rays_d, self.real_bound, self.density_bitfield, self.cascade, self.grid_size, nears, fars, 128, perturb if step == 0 else False, dt_gamma, max_steps)


                sigmas, rgbs = self(xyzs, dirs)
                # density_outputs = self.density(xyzs) # [M,], use a dict since it may include extra things, like geo_feat for rgb.
                # sigmas = density_outputs['sigma']
                # rgbs = self.color(xyzs, dirs, **density_outputs)
                sigmas = self.density_scale * sigmas
                
                raymarching.composite_rays(n_alive, n_step, self.grid_size, rays_alive, rays_t, sigmas, rgbs, deltas, weights_sum, depth, image, depth_range_max, density, binary_mask, self.render_mode, cam_fwd, rays_o, rays_d,
                                           self.m_render_segment, self.cascade, self.bound, self.render_alpha, self.mean_density, self.cumulative_weight,
                                        self.segmentation_bitfield if self.m_render_segment else None, T_thresh)
                

                rays_alive = rays_alive[rays_alive >= 0]
                step += n_step

            if self.render_mode == RenderMode.RGB:
                image = image + (1 - weights_sum).unsqueeze(-1) * bg_color 
            elif self.render_mode == RenderMode.DEPTH:
                image = torch.clamp(image - nears.unsqueeze(-1), min=0) / (fars - nears).unsqueeze(-1) 
            
            depth = torch.clamp(depth - nears, min=0) / (fars - nears)
            image = image.view(*prefix, 3)
            depth = depth.view(*prefix)
            binary_mask = binary_mask.view(*prefix)
            depth_range_max = depth_range_max.view(*prefix, 6)[..., :5] #Contains the (depth_min, depth_max, max_weight_depth, expected_depth, num_samples) for a pixel and removing the max-weight
            density = density.view(*prefix)
        
        results['depth'] = depth
        results['image'] = image
        results['mask'] = binary_mask
        results['depth_range_max'] = depth_range_max
        results['density'] = density

        return results

    @torch.no_grad()
    def mark_untrained_grid(self, poses, intrinsic, S=64):
        # poses: [B, 4, 4]
        # intrinsic: [3, 3]

        if not self.cuda_ray:
            return
        
        if isinstance(poses, np.ndarray):
            poses = torch.from_numpy(poses)

        B = poses.shape[0]
        
        fx, fy, cx, cy = intrinsic
        
        X = torch.arange(self.grid_size, dtype=torch.int32, device=self.density_bitfield.device).split(S)
        Y = torch.arange(self.grid_size, dtype=torch.int32, device=self.density_bitfield.device).split(S)
        Z = torch.arange(self.grid_size, dtype=torch.int32, device=self.density_bitfield.device).split(S)

        count = torch.zeros_like(self.density_grid)
        poses = poses.to(count.device)

        # 5-level loop, forgive me...

        for xs in X:
            for ys in Y:
                for zs in Z:
                    
                    # construct points
                    xx, yy, zz = custom_meshgrid(xs, ys, zs)
                    coords = torch.cat([xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)], dim=-1) # [N, 3], in [0, 128)
                    indices = raymarching.morton3D(coords).long() # [N]
                    world_xyzs = (2 * coords.float() / (self.grid_size - 1) - 1).unsqueeze(0) # [1, N, 3] in [-1, 1]

                    # cascading
                    for cas in range(self.cascade):
                        bound = min(2 ** cas, self.bound)
                        half_grid_size = bound / self.grid_size
                        # scale to current cascade's resolution
                        cas_world_xyzs = world_xyzs * (bound - half_grid_size)

                        # split batch to avoid OOM
                        head = 0
                        while head < B:
                            tail = min(head + S, B)

                            # world2cam transform (poses is c2w, so we need to transpose it. Another transpose is needed for batched matmul, so the final form is without transpose.)
                            cam_xyzs = cas_world_xyzs - poses[head:tail, :3, 3].unsqueeze(1)
                            cam_xyzs = cam_xyzs @ poses[head:tail, :3, :3] # [S, N, 3]
                            
                            # query if point is covered by any camera
                            mask_z = cam_xyzs[:, :, 2] > 0 # [S, N]
                            mask_x = torch.abs(cam_xyzs[:, :, 0]) < cx / fx * cam_xyzs[:, :, 2] + half_grid_size * 2
                            mask_y = torch.abs(cam_xyzs[:, :, 1]) < cy / fy * cam_xyzs[:, :, 2] + half_grid_size * 2
                            mask = (mask_z & mask_x & mask_y).sum(0).reshape(-1) # [N]

                            # update count 
                            count[cas, indices] += mask
                            head += S
    
        # mark untrained grid as -1
        self.density_grid[count == 0] = -1

        print(f'[mark untrained grid] {(count == 0).sum()} from {self.grid_size ** 3 * self.cascade}')

    @torch.no_grad()
    def update_extra_state(self, decay=0.95, S=128):
        # call before each epoch to update extra states.

        if not self.cuda_ray:
            return 
        
        ### update density grid

        tmp_grid = - torch.ones_like(self.density_grid)
        
        # full update.
        if self.iter_density < 16:
        #if True:
            X = torch.arange(self.grid_size, dtype=torch.int32, device=self.density_bitfield.device).split(S)
            Y = torch.arange(self.grid_size, dtype=torch.int32, device=self.density_bitfield.device).split(S)
            Z = torch.arange(self.grid_size, dtype=torch.int32, device=self.density_bitfield.device).split(S)

            for xs in X:
                for ys in Y:
                    for zs in Z:
                        
                        # construct points
                        xx, yy, zz = custom_meshgrid(xs, ys, zs)
                        coords = torch.cat([xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)], dim=-1) # [N, 3], in [0, 128)
                        indices = raymarching.morton3D(coords).long() # [N]
                        xyzs = 2 * coords.float() / (self.grid_size - 1) - 1 # [N, 3] in [-1, 1]

                        # cascading
                        for cas in range(self.cascade):
                            bound = min(2 ** cas, self.bound)
                            half_grid_size = bound / self.grid_size
                            # scale to current cascade's resolution
                            cas_xyzs = xyzs * (bound - half_grid_size)
                            # add noise in [-hgs, hgs]
                            cas_xyzs += (torch.rand_like(cas_xyzs) * 2 - 1) * half_grid_size
                            # query density
                            sigmas = self.density(cas_xyzs)['sigma'].reshape(-1).detach()
                            sigmas *= self.density_scale
                            # assign 
                            tmp_grid[cas, indices] = sigmas

        # partial update (half the computation)
        # TODO: why no need of maxpool ?
        else:
            N = self.grid_size ** 3 // 4 # H * H * H / 4
            for cas in range(self.cascade):
                # random sample some positions
                coords = torch.randint(0, self.grid_size, (N, 3), device=self.density_bitfield.device) # [N, 3], in [0, 128)
                indices = raymarching.morton3D(coords).long() # [N]
                # random sample occupied positions
                occ_indices = torch.nonzero(self.density_grid[cas] > 0).squeeze(-1) # [Nz]
                rand_mask = torch.randint(0, occ_indices.shape[0], [N], dtype=torch.long, device=self.density_bitfield.device)
                occ_indices = occ_indices[rand_mask] # [Nz] --> [N], allow for duplication
                occ_coords = raymarching.morton3D_invert(occ_indices) # [N, 3]
                # concat
                indices = torch.cat([indices, occ_indices], dim=0)
                coords = torch.cat([coords, occ_coords], dim=0)
                # same below
                xyzs = 2 * coords.float() / (self.grid_size - 1) - 1 # [N, 3] in [-1, 1]
                bound = min(2 ** cas, self.bound)
                half_grid_size = bound / self.grid_size
                # scale to current cascade's resolution
                cas_xyzs = xyzs * (bound - half_grid_size)
                # add noise in [-hgs, hgs]
                cas_xyzs += (torch.rand_like(cas_xyzs) * 2 - 1) * half_grid_size
                # query density
                sigmas = self.density(cas_xyzs)['sigma'].reshape(-1).detach()
                sigmas *= self.density_scale
                # assign 
                tmp_grid[cas, indices] = sigmas

        ## max-pool on tmp_grid for less aggressive culling [No significant improvement...]
        # invalid_mask = tmp_grid < 0
        # tmp_grid = F.max_pool3d(tmp_grid.view(self.cascade, 1, self.grid_size, self.grid_size, self.grid_size), kernel_size=3, stride=1, padding=1).view(self.cascade, -1)
        # tmp_grid[invalid_mask] = -1

        # ema update
        valid_mask = (self.density_grid >= 0) & (tmp_grid >= 0)
        self.density_grid[valid_mask] = torch.maximum(self.density_grid[valid_mask] * decay, tmp_grid[valid_mask])
        self.mean_density = torch.mean(self.density_grid.clamp(min=0)).item() # -1 regions are viewed as 0 density.
        #self.mean_density = torch.mean(self.density_grid[self.density_grid > 0]).item() # do not count -1 regions
        self.iter_density += 1

        # convert to bitfield
        density_thresh = min(self.mean_density, self.density_thresh)
        self.density_bitfield = raymarching.packbits(self.density_grid, density_thresh, self.density_bitfield)

        ### update step counter
        total_step = min(16, self.local_step)
        if total_step > 0:
            self.mean_count = int(self.step_counter[:total_step, 0].sum().item() / total_step)
        self.local_step = 0

        #print(f'[density grid] min={self.density_grid.min().item():.4f}, max={self.density_grid.max().item():.4f}, mean={self.mean_density:.4f}, occ_rate={(self.density_grid > 0.01).sum() / (128**3 * self.cascade):.3f} | [step counter] mean={self.mean_count}')

    @torch.no_grad()
    def _update_density_grid_from_samples(self, xyzs, sigmas, device):
        """
            Update the density grid usingsmapls from the rendering path.
            xyzs: [N, S, 3] sample locations in world space
            sigmas: [N, S, 1] corresponding densities
        """

        xyzs = xyzs.view(-1, 3)
        sigmas = sigmas.view(-1)

        #Determine the cascade level for each sample pint
        mips = torch.empty(xyzs.shape[0], dtype=torch.int32, device=device)
        raymarching.get_mip_from_pos_batch(xyzs, self.cascade, mips)

        #Iterate through cascades and update the grid
        for cas in range(self.cascade):
            #Select points nad sigmas belonging to the current cascade
            mask = (mips == cas)

            if not mask.any():
                continue
            
            points_in_cascade = xyzs[mask]
            sigmas_in_cascade = sigmas[mask]
            mips_in_cacade = mips[mask]

            #Convert world coordinates to grid indices for this cascade
            grid_indices = torch.empty(points_in_cascade.shape[0], dtype=torch.int32, device=device)
            bound = min(2 ** cas, self.bound)

            raymarching.get_morton_indices_batch(
                points_in_cascade,
                mips_in_cacade,
                self.cascade,
                bound,
                self.grid_size,
                grid_indices
            )

            grid_indices = grid_indices.long()

            #Perform EMA update on the density grid
            current_density = self.density_grid[cas, grid_indices]
            new_density = sigmas_in_cascade * self.density_scale

            #Update only where he grid has a valid previous value
            valid_mask = current_density >= 0
            self.density_grid[cas, grid_indices[valid_mask]] = torch.maximum(
                current_density[valid_mask] * self.density_grid_decay,
                new_density[valid_mask] 
            )
            #For newly seen voxels, just assign the new values
            self.density_grid[cas, grid_indices[~valid_mask]] = new_density[~valid_mask] 
        
        self.iter_density += 1
        #print(f'self.iter_density {self.iter_density}')
    
    @torch.no_grad()
    def packet_density_bitfield(self):
        """
        Packes the density grid into the bitfield
        """
        density_thresh = min(self.mean_density, self.density_thresh)
        self.density_bitfield = raymarching.packbits(self.density_grid, density_thresh, self.density_bitfield)
    
    def render(self, rays_o, rays_d, staged=False, max_ray_batch=8192, render_mode=RenderMode.RGB, update_proposal=False, pose=None,**kwargs):
        # rays_o, rays_d: [B, N, 3], assumes B == 1
        # render_mode: RenderMode, either RGB or DEPTH
        # return: pred_rgb: [B, N, 3]
        assert render_mode in RenderMode, f'Invalid render mode: {render_mode}'
        self.render_mode = render_mode

        # Check if the input is 2D (N, 3) and unsqueeze to 3D (1, N, 3)
        was_2d = False
        if rays_o.ndim == 2:
            was_2d = True
            rays_o = rays_o.unsqueeze(0)
            rays_d = rays_d.unsqueeze(0)
        
        if self.cuda_ray:
            _run = self.run_cuda
        else:
            _run = self.run

        B, N = rays_o.shape[:2]
        device = rays_o.device

        #print(f'pose {pose}\n')
   

        # never stage when cuda_ray
        if staged and not self.cuda_ray:
            depth = torch.empty((B, N), device=device)
            image = torch.empty((B, N, 3), device=device)
            depth_range_max = torch.empty((B, N, 5), device=device)
            density = torch.empty((B, N), device=device)
            mask = torch.empty((B, N), device=device)

            
            if not self.training:
                debug_flag = kwargs.get('debug_flag', False)
                if debug_flag:
                    red_pixel= kwargs.get('red_pixel', False)
                    debug_x, debug_y = kwargs['debug_x'], kwargs['debug_y']#409, 230
                
                INFERENCE_RAY_BATCH = 65536
                if max_ray_batch < INFERENCE_RAY_BATCH:
                    max_ray_batch = INFERENCE_RAY_BATCH
                #print(f"[render] inference mode: batching {N} rays with max_ray_batch={INFERENCE_RAY_BATCH}")

           
            debug_ray_indices = []
            if debug_flag:
                H = kwargs['H']
                W = kwargs['W']
                if red_pixel:
                    for j in range(1):#(-3, 4):
                        for i in range(1):#(-3, 4):
                            if (debug_x+i) >= W or (debug_x+i) < 0 or (debug_y+j) >= H or (debug_y+j) < 0:
                                continue
                            else:
                                debug_ray_indices.append((debug_y+j) * W + (debug_x+i))
                else:
                    debug_ray_indices.append(debug_y * W + debug_x)

            for b in range(B):
                head = 0
                while head < N:
                    ray_indices = {}
                    tail = min(head + max_ray_batch, N)
                    #Setting the ray_indices for whom debugging is enabled
                    if debug_flag:
                        for idx in range(len(debug_ray_indices)):
                            ray_id = debug_ray_indices[idx]
                            if ray_id >= head and ray_id < tail:
                                ray_indices[ray_id - head] = ray_id

                    results_ = _run(rays_o[b:b+1, head:tail], rays_d[b:b+1, head:tail], update_proposal=update_proposal, ray_indices=ray_indices, pose=pose, **kwargs)
                    depth[b:b+1, head:tail] = results_['depth']
                    image[b:b+1, head:tail] = results_['image']
                    mask[b:b+1, head:tail] = results_['mask']
                    depth_range_max[b:b+1, head:tail] = results_['depth_range_max']
                    density[b:b+1, head:tail] = results_['density']

                    head += max_ray_batch
            
            results = {}
            results['depth'] = depth
            results['image'] = image
            results['depth_range_max'] = depth_range_max
            results['density'] = density
            results['mask'] = mask

        else:
            results = _run(rays_o, rays_d, update_proposal=update_proposal, pose=pose,  **kwargs)

        if was_2d:
            for k, v in results.items():
                if torch.is_tensor(v) and k in ['image', 'depth', 'mask']:
                    results[k] = v.squeeze(0)


        return results
    
    #------Segmentation stuff----------------
    def set_render_segment(self, value, device):
        if self.m_render_segment and value:
            return
        self.m_render_segment = value
        
        if self.m_render_segment:
            segmentation_grid = torch.zeros([self.cascade, self.grid_size ** 3], device=device) # [CAS, H * H * H]
            segmentation_bitfield = torch.zeros(self.cascade * (self.grid_size ** 3) // 8, 
                                                dtype=torch.uint8, device=device) # [CAS * H * H * H // 8]
            self.register_buffer('segmentation_grid', segmentation_grid)
            self.register_buffer('segmentation_bitfield', segmentation_bitfield)


    def build_intrinsics_from_params(self, camera_params, simple_norm):
        # camera_params: [B, 5], where B is the number of cameras
        # H, W: height and width of the image

        m_cameras = []
        scales = []
        
        for i in range(camera_params.shape[0]):
            yaw = camera_params[i, 0]
            pitch = camera_params[i, 1]
            scale = camera_params[i, 2]
            center = camera_params[i, 3:6]

            phi = yaw * np.pi / 180.0
            theta = pitch * np.pi / 180.0

            if simple_norm:
                up = np.array([0, 1, 0])

                cam_pos = center + scale * np.array([
                    np.cos(theta) * np.sin(phi),
                    np.sin(theta),
                    np.cos(theta) * np.cos(phi)
                ], np.float32)

                forward = center - cam_pos
                forward /= np.linalg.norm(forward)

                right = np.cross(up, forward)
                right /= np.linalg.norm(right)

                up    = np.cross(forward, right)

                c2w = np.eye(4, dtype=np.float32)
                c2w[:3, 0] = -right
                c2w[:3, 1] = -up
                c2w[:3, 2] = forward
                c2w[:3, 3] = cam_pos

                #print(f'\nCamera {i}: yaw={yaw}, pitch={pitch}, scale={scale}, center={center}, c2w=\n{c2w}')

                m_cameras.append(c2w)
                scales.append(scale)
            
            else: #follow Mip-NeRF 360 convention

                cam_pos = center + scale * np.array([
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

                m_cameras.append(c2w)
                scales.append(scale)

        scales = np.array(scales, dtype=np.float32)
        m_cameras = np.stack(m_cameras, axis=0) # [B, 4, 4]
        return m_cameras, scales
        

    def render_segment_multi(
            self,
            masks_array, # [N, H, W], N is the number of masks
            bg_masks_array, # [N, H, W], N is the number of centroid view masks
            thresholds_array, # [N], thresholds for each mask
            depth_maps,       # [N, H, W, 4], depth maps for each mask
            camera_params,    
            focal_lengths, # [2]
            screen_centers,  # [2]
            spp,
            resolution, # [2]
            simple_norm,
            hyperparams=None,
            device=None
        ):

        n_masks = masks_array.shape[0]
        m_masks = bg_masks_array.shape[0]
        height, width = masks_array.shape[1:3]
        num_camera_params = camera_params.shape[0]

        depth_all_gpu = torch.from_numpy(depth_maps).to(device).contiguous()
        masks_all_gpu = torch.from_numpy(masks_array).to(device).contiguous()
        bg_masks_all_gpu = torch.from_numpy(bg_masks_array).to(device).contiguous()
        #thresholds_gpu = torch.from_numpy(thresholds_array).to(device).contiguous()

        # Compute per-mask intrinsics and call CUDA
        cams, scales = self.build_intrinsics_from_params(camera_params, simple_norm)
        scales_gpu = torch.from_numpy(scales).cuda().contiguous()
        cams_gpu = torch.from_numpy(cams).cuda().contiguous()
        resolution_gpu = torch.from_numpy(resolution).to(device)
        focal_lengths_gpu = torch.from_numpy(focal_lengths).to(device)
        screen_centers_gpu = torch.from_numpy(screen_centers).to(device)
        n_elements = self.segmentation_grid.shape[0] * self.segmentation_grid.shape[1]
        consensus_threshold = np.float32(0.5)
        num_voxels_set = torch.zeros(1, dtype=torch.int32, device=device) # to count how many voxels are set
        max_dist_found = torch.zeros(2, dtype=torch.float32, device=device) # find the maximum dist to consider a voxel
       
        segmentation.mark_segmentation_grid_multi_scale_depth_range(
            n_elements,
            n_masks,
            m_masks,
            spp,
            self.bound,
            self.grid_size,
            masks_all_gpu,
            bg_masks_all_gpu,
            depth_all_gpu,
            self.segmentation_grid,
            self.density_grid,
            scales_gpu,
            resolution_gpu,
            cams_gpu,
            simple_norm,
            self.min_near,
            focal_lengths_gpu,
            screen_centers_gpu,
            num_voxels_set,
            max_dist_found,
            hyperparams,
            self.density_thresh,
            consensus_threshold
        )
        print(f'num_voxels_set = {num_voxels_set.cpu().item()}')
        #print(f'max_dis_found = {max_dist_found[0].cpu().item()}')

        # Convert segmentation grid to bitfield
        segmentation.segmentation_grid_to_bitfield(
            self.segmentation_grid,
            self.segmentation_bitfield,
            self.cascade * (self.grid_size ** 3) // 8,
            consensus_threshold
        )
        print(f'segmentation_grid_to_bitfield finished!')

        #Propagating the bits to higher levels
        segmentation.segmentation_bitfield_max_pool(
            self.segmentation_bitfield,
            (self.grid_size ** 3) // 64,
            self.grid_size,
            self.cascade
        )
        print(f'segmentation_bitfield_max_pool finished!')

        #Syncing the both bitfields for better rendering
        '''segmentation.sync_bitfields(
            self.segmentation_bitfield,
            self.density_bitfield,
            *self.segmentation_bitfield.shape
        )'''
        self.density_bitfield.bitwise_or_(self.segmentation_bitfield)
        #print('segmentation_bitfield size', *self.segmentation_bitfield.shape,'\n')
        voxel_idx = 130638
        grid_idx_first = voxel_idx // (self.grid_size ** 3)
        grid_idx_second = voxel_idx % (self.grid_size ** 3)

        print(f'\nsegmentation_grid {self.segmentation_grid.shape} density_grid {self.density_grid.shape}\n')
        print(f'\nsegmentation value for voxel {voxel_idx} {self.segmentation_grid[grid_idx_first, grid_idx_second]} \
              density value {self.density_grid[grid_idx_first, grid_idx_second]}\n')
        print(f'\n segmentation {self.segmentation_grid.min()} {self.segmentation_grid.max()} density {self.density_grid.min()} \
              {self.density_grid.max()} density_thresh {self.density_thresh} mean_density {self.density_grid.mean()}\n')
        print(f"\nBitfields values for voxel {voxel_idx} density {(self.density_bitfield[voxel_idx // 8] >> (voxel_idx % 8)) & 1} \
              segmentation {(self.segmentation_bitfield[voxel_idx // 8] >> (voxel_idx % 8)) & 1}\n")