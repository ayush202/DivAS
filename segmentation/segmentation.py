import numpy as np
import time

import torch
import torch.nn as nn
from torch.autograd import Function
from torch.cuda.amp import custom_bwd, custom_fwd

from files.code_files.helper import RenderMode

try:
    import _segmentation as _backend
except ImportError:
    from .backend import _backend


# ----------------------------------------
# segmentation functions
# ----------------------------------------

class _mark_segmentation_grid_multi_scale(Function):
    @staticmethod
    def forward(ctx, n_elements, n_masks, spp, bound, grid_size, masks, depths, segmentation_grid, density_grid, scales, resolution, cams, min_near, focal_lengths, screen_centers, num_voxels_set, 
                max_dist_found, density_thresh, threshold_distance, consensus_threshold):
        ''' mark_segmentation_grid_multi_scale, CUDA implementation
        Mark the segmentation grid with multiple masks.
        Args:
            n_elements: int, number of elements in the segmentation grid
            n_masks: int, number of masks
            spp: int, samples per pixel
            grid_size: int, the size of the segmentation grid
            masks: float, [n_masks, H, W], the masks to be marked
            depths: float, [n_masks, H, W, 2], the depth range maps corresponding to the masks
            segmentation_grid: float, [C, H * H * H], the segmentation grid
            density_grid: float, [C, H * H * H], the density grid
            scales: float, [n_masks] the scale for each mask
            resolution: int, [2], the resolution of the masks 
            cams: float, [n_masks, 4, 4], the camera parameters for each mask
            min_near: float, the minimum near distance for the camera
            focal_lengths: float, [2], the focal lengths for the camera
            screen_centers: float, [2], the screen centers for the camera
            num_voxels_set: int [1,], the number of voxels set in the segmentation grid
            density_thresh: float, the density threshold for considering a voxel for segmentation
            threshold_distance: float, the threshold distance for marking the segmentation grid
            consensus_threshold: float, the consensus threshold for marking the segmentation grid
        Inplace Outputs:
            segmentation_grid: float, [C, H * H * H], the marked segmentation grid
            num_voxels_set: int, the number of voxels set in the segmentation grid
        '''
        cams_ngp = cams[:, :3, :].transpose(-1, -2).contiguous()  # Convert to NGP format (4x3)

        #print(f'n_elements {type(n_elements)} n_masks {type(n_masks)} spp {type(spp)} bound {type(bound)}')
        print(f'masks {masks.shape} depths {depths.shape}')
        print(f'\n\nsegmentation_grid {segmentation_grid.dtype} resolution {resolution} num_voxels_set {num_voxels_set.dtype}')
        print(f'scales {scales} cams_ngp {cams_ngp} min_near {min_near} focal_lengths {focal_lengths}')
        print(f'screen_centers {screen_centers}  threshold_distance {threshold_distance}')
        #print(f'consensus threshold {consensus_threshold}')

        debug_x, debug_y = 515, 340#406, 555

        _backend.mark_segmentation_grid_multi_scale(
            n_elements, n_masks, spp, bound, grid_size,
            masks, depths,
            segmentation_grid,
            density_grid,
            scales, resolution, cams_ngp,
            min_near, focal_lengths, screen_centers,
            debug_x, debug_y,
            num_voxels_set, max_dist_found, density_thresh, threshold_distance, consensus_threshold
        )

        return tuple()

mark_segmentation_grid_multi_scale = _mark_segmentation_grid_multi_scale.apply

class _mark_segmentation_grid_multi_scale_depth_range(Function):
    @staticmethod
    def forward(ctx, n_elements, n_masks, m_masks, spp, bound, grid_size, masks, bg_masks, depths, segmentation_grid, density_grid, scales, resolution, cams, simple_norm, min_near, focal_lengths, screen_centers, num_voxels_set, 
                max_dist_found, hyperparams, density_thresh, consensus_threshold):
        ''' mark_segmentation_grid_multi_scale_depth_range, CUDA implementation
        Mark the segmentation grid with multiple masks.
        Args:
            n_elements: int, number of elements in the segmentation grid
            n_masks: int, number of masks
            spp: int, samples per pixel
            grid_size: int, the size of the segmentation grid
            masks: float, [n_masks, H, W], the masks to be marked
            bg_masks: float, [m_masks, H, W], the background masks to be used for clearing background voxels
            depths: float, [n_masks, H, W, 4], the depth range maps corresponding to the masks
            segmentation_grid: float, [C, H * H * H], the segmentation grid
            density_grid: float, [C, H * H * H], the density grid
            scales: float, [n_masks] the scale for each mask
            resolution: int, [2], the resolution of the masks 
            cams: float, [n_masks, 4, 4], the camera parameters for each mask
            simple_norm: bool, if True, follow LLFF convention else MIP-NeRF 360 convention 
            min_near: float, the minimum near distance for the camera
            focal_lengths: float, [2], the focal lengths for the camera
            screen_centers: float, [2], the screen centers for the camera
            num_voxels_set: int [1,], the number of voxels set in the segmentation grid
            hyperparams: dict, Different hyperparameters for segmentation
            density_thresh: float, the density threshold for considering a voxel for segmentation
            consensus_threshold: float, the consensus threshold for marking the segmentation grid
        Inplace Outputs:
            segmentation_grid: float, [C, H * H * H], the marked segmentation grid
            num_voxels_set: int, the number of voxels set in the segmentation grid
        '''
        cams_ngp = cams[:, :3, :].transpose(-1, -2).contiguous()  # Convert to NGP format (4x3)
        depth_dim = depths.shape[-1]
        '''base_tolerance_multiplier = np.float32(0.5)#np.float32(4.0) # The minimum tolerance for hard surfaces
        per_sample_bonus = np.float32(0.05)#np.float32(0.2) # how much relax the tolerance per contributing sample
        max_bonus = np.float32(1.0)#np.float32(10.0)  # cap to prevent the bonus from becoming huge
        percent_covered_threshold = np.float32(0.3) # 0.2 # what percent of the pixel footprint should be covered to consider it for thin structure check
        depth_range_factor = np.float32(5)#np.float32(0.01)#np.float32(0.05) # checks how far a pixel is from voxel center low for LLFF and high for Mip-NeRF
        density_thresh = np.float32(5.0)#np.float32(10.0)
        thin_structure_density_thresh = np.float32(30.0)#np.float32(50.0)'''

        '''base_tolerance_multiplier = np.float32(4.0)#np.float32(4.0) # The minimum tolerance for hard surfaces
        per_sample_bonus = np.float32(0.2)#np.float32(0.2) # how much relax the tolerance per contributing sample
        max_bonus = np.float32(10.0)#np.float32(10.0)  # cap to prevent the bonus from becoming huge
        percent_covered_threshold = np.float32(0.2) # 0.2 # what percent of the pixel footprint should be covered to consider it for thin structure check
        depth_range_factor = np.float32(0.01)#np.float32(0.01)#np.float32(0.05) # checks how far a pixel is from voxel center low for LLFF and high for Mip-NeRF
        density_thresh = np.float32(10.0)#np.float32(10.0)
        thin_structure_density_thresh = np.float32(50.0)#np.float32(50.0)'''

        base_tolerance_multiplier = hyperparams['base_tolerance_multiplier']
        per_sample_bonus = hyperparams['per_sample_bonus']
        max_bonus =  hyperparams['max_bonus']
        percent_covered_threshold = hyperparams['percent_covered_threshold']
        depth_range_factor = hyperparams['depth_range_factor']
        density_thresh = hyperparams['density_thresh']
        thin_structure_density_thresh = hyperparams['thin_structure_density_thresh']

        print(f'n_elements {type(n_elements)} n_masks {type(n_masks)} spp {type(spp)} bound {type(bound)}')
        print(f'masks {masks.shape} bg_masks {bg_masks.shape} depths {depths.shape} depth_dim {depth_dim}')
        print(f'\n\nsegmentation_grid {segmentation_grid.dtype} resolution {resolution} num_voxels_set {num_voxels_set.dtype}')
        print(f'scales {scales} cams_ngp {cams_ngp} simple_norm {simple_norm} min_near {min_near} focal_lengths {focal_lengths}')
        print(f'screen_centers {screen_centers}')
        #print(f'consensus threshold {consensus_threshold}')

        debug_x, debug_y = 423, 326#400, 276#439, 289 #550, 344#348, 443#515, 357#686, 368#406, 555

        _backend.mark_segmentation_grid_multi_scale_depth_range(
            n_elements, n_masks, m_masks, spp, bound, grid_size,
            masks, bg_masks, depths, depth_dim,
            segmentation_grid,
            density_grid,
            scales, resolution, cams_ngp, simple_norm,
            min_near, focal_lengths, screen_centers,
            debug_x, debug_y,
            num_voxels_set, max_dist_found, density_thresh, thin_structure_density_thresh, consensus_threshold,
            base_tolerance_multiplier, per_sample_bonus, max_bonus, percent_covered_threshold, depth_range_factor
        )

        return tuple()

mark_segmentation_grid_multi_scale_depth_range = _mark_segmentation_grid_multi_scale_depth_range.apply


class _segmentation_grid_to_bitfield(Function):
    @staticmethod
    def forward(ctx, segmentation_grid, segmentation_bitfield, nonzero_elements, consensus_threshold):
        ''' segmentation_grid_to_bitfield, CUDA implementation
        convert the segmentation grid to a bitfield. This will be used to accelerate ray marching while segmentation is active.
        Args:
            segmentation_grid: float, [C, H * H * H], the segmentation grid
            segmentation_bitfield: uint8_t, [C, H * H * H / 8], the segmentation bitfield
            nonzero_elements: int, the number of non-zero elements in the segmentation grid
            consensus_threshold: float, the consensus threshold for marking the segmentation bitfield
        Inplace Outputs:
            segmentation_bitfield: uint8_t, [C, H * H * H / 8], the marked segmentation bitfield
        '''
        if not segmentation_grid.is_cuda: segmentation_grid = segmentation_grid.cuda().contiguous()
        if not segmentation_bitfield.is_cuda: segmentation_bitfield = segmentation_bitfield.cuda().contiguous()

        _backend.segmentation_grid_to_bitfield(segmentation_grid, segmentation_bitfield, nonzero_elements, consensus_threshold)

        return tuple()

segmentation_grid_to_bitfield = _segmentation_grid_to_bitfield.apply

class _active_to_bitfield(Function):                            
    @staticmethod              
    def forward(ctx, active_idx, active_values, threshold, bitfield):
        if not active_idx.is_cuda:    active_idx    = active_idx.cuda().contiguous()
        if not active_values.is_cuda: active_values = active_values.cuda().contiguous()
        if not bitfield.is_cuda:      bitfield      = bitfield.cuda().contiguous()
        bitfield.zero_()
        _backend.active_to_bitfield(active_idx, active_values, float(threshold), bitfield)
        return tuple()

active_to_bitfield = _active_to_bitfield.apply

class _segmentation_bitfield_max_pool(Function):
    @staticmethod
    def forward(ctx,segmentation_bitfield, nonzero_elements,  grid_size,num_levels):
        ''' segmentation_grid_to_bitfield, CUDA implementation
        convert the segmentation grid to a bitfield. This will be used to accelerate ray marching while segmentation is active.
        Args:
            segmentation_bitfield: uint8_t, [C, H * H * H / 8], the segmentation bitfield
            nonzero_elements: int, the number of non-zero elements to be considered in segmentation bitfield
            grid_size: int, the size of the segmentation grid
            num_levels: int, the number of levels to be considered in segmentation bitfield
        Inplace Outputs:
            segmentation_bitfield: uint8_t, [C, H * H * H / 8], the marked segmentation bitfield
        '''
        if not segmentation_bitfield.is_cuda: segmentation_bitfield = segmentation_bitfield.cuda().contiguous()
        #print(f"non_zero_elements {nonzero_elements}, num_levels {num_levels}")


        _backend.segmentation_bitfield_max_pool(segmentation_bitfield, nonzero_elements, grid_size, num_levels)

        return tuple()

segmentation_bitfield_max_pool = _segmentation_bitfield_max_pool.apply

class _sync_bitfields(Function):
    @staticmethod
    def forward(ctx,segmentation_bitfield, density_bitfield, n_elements):
        ''' sync density_bitfield with segmentation_bitfield, CUDA implementation
        
        Args:
            segmentation_bitfield: uint8_t, [C, H * H * H / 8], the segmentation bitfield
            density_bitfield: uint8_t, [C, H * H * H / 8], the density bitfield
            n_elements: uint32_t, the number of elements to be considered in segmentation bitfield
        Inplace Outputs:
            density_bitfield: uint8_t, [C, H * H * H / 8], the marked density bitfield with OR operation with segmentation bitfield
        '''
        if not segmentation_bitfield.is_cuda: segmentation_bitfield = segmentation_bitfield.cuda().contiguous()
        if not density_bitfield.is_cuda: density_bitfield = density_bitfield.cuda().contiguous()
        print(f"\n n_elements {n_elements}\n")
        
        _backend.sync_bitfields(segmentation_bitfield, density_bitfield, n_elements)

        return tuple()

sync_bitfields = _sync_bitfields.apply

class _mark_segmentation_grid_gs(Function):
    @staticmethod
    def forward(ctx, n_elements, n_active, active_idx, n_masks, m_masks, spp, bound, grid_size, masks, bg_masks, depths, click_depths, segmentation_grid_active, 
                density_grid_active, scales, resolution, cams, min_near, focal_lengths, screen_centers, num_voxels_set, max_dist_found, hyperparams, consensus_threshold, 
                integral_num_samples, integral_num_samples_sq, voxel_view_mask, use_thin_dist_gate):
        ''' mark_segmentation_grid_gs, CUDA wrapper for GS backbone.
        Args:
            n_elements: int, grid_size^3 (single cascade)
            n_masks: int, number of foreground SAM masks
            m_masks: int, number of background masks
            spp: int, samples per pixel (1)
            bound: int, scene half-extent
            grid_size: int, grid resolution per axis
            masks: float, [n_masks, H, W], SAM confidence maps
            bg_masks: float, [m_masks, H, W], background masks
            depths: float, [n_masks, H, W, D], 2DGS depth maps
            click_depths: float, [n_masks, 3], user clicks depth ranges, orbital radius from the centroid view's look-at
            segmentation_grid_active: float, [n_active], output (modified in-place)
            density_grid_active: float, [n_active], from build_divas_gs_voxel_grid
            scales: float, [n_masks], orbital radius per view
            resolution: int, [2], {W, H}
            cams: float, [n_masks + m_masks, 4, 4], c2w matrices
                (MUST be pre-shifted by -scene_center)
            min_near: float, minimum near plane
            focal_lengths: float, [2], {fx, fy} in pixels
            screen_centers: float, [2], {0.5, 0.5} normalized
            num_voxels_set: int, [1], atomic counter (modified in-place)

            max_dist_found: float, [2], debug stats
            hyperparams: dict, segmentation tuning parameters
            consensus_threshold: float, min vote ratio for segmentation
            integral_num_samples: int64 [n_masks, H+1, W+1] prefix sums of num_samples
            integral_num_samples_sq: float64 [n_masks, H+1, W+1] prefix sums of num_samples^2
                                       Used to compute footprint-local σ for the adaptive depth_min gate.
            voxel_view_mask: int32, [grid_size^3]
            use_thin_dist_gate: bool, flag to handle thin structure voxel distance check
        '''
        # Convert c2w [N, 4, 4] to transposed NGP format [N, 4, 3]
        # This is the SAME transpose as the NeRF wrapper (segmentation.py:107).
        # Takes top 3 rows of c2w [N, 3, 4] then transposes to [N, 4, 3].
        # Result stored in mat4x3: row0=cam_X, row1=cam_Y, row2=cam_Z, row3=cam_pos
        cams_ngp = cams[:, :3, :].transpose(-1, -2).contiguous()

        depth_dim = depths.shape[-1]

        #Extract hyperparameters
        base_tolerance_multiplier = hyperparams['base_tolerance_multiplier']
        per_sample_bonus = hyperparams['per_sample_bonus']
        max_bonus = hyperparams['max_bonus']
        percent_covered_threshold = hyperparams['percent_covered_threshold']
        depth_range_factor = hyperparams['depth_range_factor']
        density_thresh_hp = hyperparams['density_thresh']
        thin_structure_density_thresh = hyperparams['thin_structure_density_thresh']
        SEE_THROUGH_GAP = hyperparams['SEE_THROUGH_GAP']

        debug_x, debug_y = 579, 433  # Default debug pixel, adjust as needed

        print(f'[GS] n_elements {n_elements} n_active {n_active} ({100.0*n_active/max(n_elements,1):.3f}%) n_masks {n_masks} m_masks {m_masks}')
        print(f'[GS] masks {masks.shape} bg_masks {bg_masks.shape} depths {depths.shape} click_depths {click_depths.shape} depth_dim {depth_dim}')
        print(f'[GS] bound {bound} grid_size {grid_size} scales {scales}')

        _backend.mark_segmentation_grid_gs(
            n_elements, int(n_active), active_idx.contiguous(),
            n_masks, m_masks, spp, bound, grid_size,
            masks, bg_masks, depths, integral_num_samples, integral_num_samples_sq, click_depths, depth_dim,
            segmentation_grid_active, 
            density_grid_active,
            scales, resolution, cams_ngp,
            min_near, focal_lengths, screen_centers,
            debug_x, debug_y,
            num_voxels_set, max_dist_found,
            density_thresh_hp, thin_structure_density_thresh, consensus_threshold,SEE_THROUGH_GAP,
            base_tolerance_multiplier, per_sample_bonus, max_bonus,
            percent_covered_threshold, depth_range_factor, use_thin_dist_gate,
            voxel_view_mask
        )

        return tuple()

mark_segmentation_grid_gs = _mark_segmentation_grid_gs.apply

class _surfel_footprint_coverage(Function):
    @staticmethod
    def forward(ctx, n_segmented, n_masks, positions, scales, quaternions,
                masks, depths, depth_dim, cams, resolution, focal_lengths,
                screen_centers, coverage_scores, mask_threshold, gaussians_view_2, global_indices, voxel_view_mask, voxel_indices):
        '''
        surfel_footprint_coverage, CUDA implementation.
        Computes per-surfel SAM mask coverage fraction by projecting each
        segmented Gaussian's disc footprint to SAM mask views.

        Args:
            n_segmented: int, number of segmented Gaussians
            n_masks: int, number of SAM mask views
            positions: float, [N_seg, 3], world coords (shifted by scene_center)
            scales: float, [N_seg, 2], activated surfel scales
            quaternions: float, [N_seg, 4], rotation quaternions
            masks: float, [n_masks, H, W], SAM confidence maps
            depths: float, [n_masks, H, W, D], depth maps
            depth_dim: int, number of depth channels (7)
            cams: float, [n_masks, 4, 4], c2w matrices (pre-shifted by scene_center)
            resolution: int, [2], {W, H}
            focal_lengths: float, [2], {fx, fy}
            screen_centers: float, [2], {cx, cy} normalized
            coverage_scores: float, [N_seg], output (modified in-place)
            mask_threshold: float, SAM confidence threshold
            voxel_view_mask: int32, [grid_size^3]
            voxel_indices: int32, [N_seg] morton index per surfel
        '''
        # Convert c2w [N, 4, 4] NGP format [N, 4, 3] (same as other wrappers)
        cams_ngp = cams[:, :3, :].transpose(-1, -2).contiguous()

        print(f'[SURFEL-COV] n_segmented={n_segmented}, n_masks={n_masks}, '
            f'mask_thresh={mask_threshold} resolution={resolution} focal_lengths={focal_lengths} screen_centers={screen_centers}')
        
        _backend.surfel_footprint_coverage(
            n_segmented, n_masks,
            positions.contiguous(),
            scales.contiguous(),
            quaternions.contiguous(),
            masks.contiguous(),
            depths.contiguous(),
            depth_dim,
            cams_ngp,
            resolution.contiguous(),
            focal_lengths.contiguous(),
            screen_centers.contiguous(),
            mask_threshold,
            coverage_scores,
            gaussians_view_2,
            global_indices,
            voxel_view_mask,
            voxel_indices
        )

        return tuple()

surfel_footprint_coverage = _surfel_footprint_coverage.apply

class _surfel_footprint_coverage_gather(Function):
    @staticmethod
    def forward(ctx, n_segmented, n_masks, positions, scales, quaternions, masks, depths, depth_dim, depth_min, depth_median, max_axis_align, cams, resolution, 
                focal_lengths,screen_centers, coverage_scores, mask_threshold, max_seg_radius_sq, gaussians_view_2, surfel_extents, global_indices, voxel_view_mask,
                voxel_indices):
        '''
        Gathering-based surfel footprint coverage with tile sorting.
        Pixel-centric approach (like renderCUDA) instead of surfel-centric.

        Additional output vs old version:
            max_seg_radius_sq: float, [N_seg] - max r² (sigma-space) where mask is on
        '''
    
        cams_ngp = cams[:, :3, :].transpose(-1, -2).contiguous()

        print(f'[GATHER-COV] n_segmented={n_segmented}, n_masks={n_masks}, '
                f'mask_thresh={mask_threshold} resolution={resolution}, depth_min={depth_min.shape}, depth_median={depth_median.shape}, max_axis_align={max_axis_align} '
                f' focal_lengths={focal_lengths.shape} ')
       
        _backend.surfel_footprint_coverage_gather(
            n_segmented, n_masks,
            positions.contiguous(),
            scales.contiguous(),
            quaternions.contiguous(),
            masks.contiguous(),
            depths.contiguous(),
            depth_dim,
            depth_min, depth_median, max_axis_align,
            cams_ngp,
            resolution.contiguous(),
            focal_lengths.contiguous(),
            screen_centers.contiguous(),
            mask_threshold,
            coverage_scores,
            max_seg_radius_sq,
            gaussians_view_2,
            surfel_extents,
            global_indices,
            voxel_view_mask,
            voxel_indices
        )

        return tuple()
    

surfel_footprint_coverage_gather = _surfel_footprint_coverage_gather.apply

class _build_background_candidates(Function):
    @staticmethod
    def forward(ctx, n_elements, n_masks, bound, grid_size, density_grid, segmentation_grid, normalized_depth, cams, resolution, focal_lengths, screen_centers,
                density_thresh, consensus_threshold, nd_low, nd_high, cand_voxel_idx, cand_view_mask, cand_counter):
        '''
        compact list of active non-segmented voxels whose projected pixel has normalized_depth in [nd_low, nd_high] in at least one view.
        Args mirror mark_segmentation_grid_gs where applicable:
            cams: [n_masks, 4, 4] c2w — will be transposed to (4x3) here                                                         
            normalized_depth: [n_masks, H, W] float from       
                helper.multi_click_anchored_bbox_depth_weight()
            cand_voxel_idx:  [capacity] int32, preallocated    
            cand_view_mask:  [capacity] int32, preallocated (read as uint32)                                                     
            cand_counter:    [1] int32, zero-initialized
        '''
        cams_ngp = cams[:, :3, :].transpose(-1, -2).contiguous()

        _backend.build_background_candidates(                  
              n_elements, n_masks, bound, grid_size,             
              density_grid, segmentation_grid, normalized_depth, 
              cams_ngp, resolution, focal_lengths, screen_centers,                                                                 
              density_thresh, consensus_threshold, nd_low, nd_high,                   
              cand_voxel_idx, cand_view_mask, cand_counter
        )
        
        return tuple()

build_background_candidates = _build_background_candidates.apply

def build_background_candidate_list(density_grid, segmentation_grid, normalized_depth, cams, resolution, focal_lengths, screen_centers, bound, grid_size, 
                                density_thresh, consensus_threshold, nd_low=0.0, nd_high=0.2, capacity=200000):
    
    '''Convenience helper: allocates outputs and returns a trimmed view.
                                               
    Returns:                  
        cand_idx:       int32 [N]  Morton voxel indices        
        cand_view_mask: int32 [N]  per-voxel view bitmask (reinterpret as uint32)                                                
        N:              int        number of candidates (<= capacity)                                                            
    ''' 
    device = density_grid.device
    n_elements = int(density_grid.numel())
    n_masks = int(cams.shape[0])

    cand_idx = torch.zeros(capacity, dtype=torch.int32, device=device)
    cand_view_mask = torch.zeros(capacity, dtype=torch.int32, device=device)
    cand_counter = torch.zeros(1, dtype=torch.int32, device=device)

    build_background_candidates(
        n_elements, n_masks, int(bound), int(grid_size), density_grid, segmentation_grid, normalized_depth, cams, resolution, focal_lengths, screen_centers,
        float(density_thresh), float(consensus_threshold), float(nd_low), float(nd_high), cand_idx, cand_view_mask, cand_counter
    )

    n = int(cand_counter.item())
    assert n <= capacity, (   
          f"[BG-CAND] overflow: n={n} > capacity={capacity}. "
          f"Increase capacity.")
    
    return cand_idx[:n].contiguous(), cand_view_mask[:n].contiguous(), n

class _add_background_splats(Function):
    @staticmethod
    def forward(ctx, n_splats, n_elements, bound, grid_size, positions, scales, quaternions, voxel_indices,cand_voxel_idx, seg_bitfield, voxel_size, global_indices,
                out_splat_mask, cand_bf_scratch):
        
        print(f'add_background_splats n_splats:{n_splats} n_elements:{n_elements}')
        
        _backend.add_background_splats(
            int(n_splats), int(n_elements), int(bound), int(grid_size),
            positions, scales, quaternions, voxel_indices,
            cand_voxel_idx, seg_bitfield, float(voxel_size), global_indices,
            out_splat_mask, cand_bf_scratch
        )
        return tuple()
    
add_background_splats =  _add_background_splats.apply

def mark_background_splats(positions, scales, quaternions, voxel_indices, cand_voxel_idx, seg_bitfield, bound, grid_size, voxel_size, global_indices):
    '''                                              
    positions:     [N, 3] shifted world (xyz - scene_center)                                                                 
    scales:        [N, 2] TANGENT sigmas (2DGS surfel disc semi-axes)                                                        
    quaternions:   [N, 4] (w, x, y, z), normalized         
    voxel_indices: [N]    int32, parent Morton idx (from get_morton_indices_batch)                                           
    cand_voxel_idx:[M]    int32, from build_background_candidate_list()                                                      
    seg_bitfield:  uint8 packed, from segmentation_grid_to_bitfield()                                                        

    Returns: uint8 [N] splat mask (1 if splat should be added to segment).                                                       
    '''
    device = positions.device
    n_splats = int(positions.shape[0])
    n_elements = int(grid_size) ** 3

    assert scales.shape[-1] == 2, f"2DGS expects [N,2] tangent scales, got {tuple(scales.shape)}"

    out_splat_mask = torch.zeros(n_splats, dtype=torch.uint8, device=device)
    cand_bf_scratch = torch.zeros((n_elements + 31) // 32, dtype=torch.int32, device=device)

    add_background_splats(
        n_splats, n_elements, bound, grid_size, positions.contiguous(), scales.contiguous(), quaternions.contiguous(), voxel_indices.contiguous(),
        cand_voxel_idx.contiguous(), seg_bitfield.contiguous(), voxel_size, global_indices, out_splat_mask, cand_bf_scratch
    )
    return out_splat_mask