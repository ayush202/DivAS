#include <cuda.h>
#include <cuda_fp16.h>

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include <cstdio>
#include <stdint.h>
#include <stdexcept>
#include <limits>
#include "segmentation.h"

//2DGS-related imports
#include <cub/cub.cuh>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be a contiguous tensor")
#define CHECK_IS_INT(x) TORCH_CHECK(x.scalar_type() == at::ScalarType::Int, #x " must be an int tensor")
#define CHECK_IS_FLOATING(x) TORCH_CHECK(x.scalar_type() == at::ScalarType::Float || x.scalar_type() == at::ScalarType::Half || x.scalar_type() == at::ScalarType::Double, #x " must be a floating tensor")

#define NO_DEPTH_VOTING 0

inline constexpr __device__ float SQRT3() { return 1.7320508075688772f; }
inline constexpr __device__ float RSQRT3() { return 0.5773502691896258f; }
inline constexpr __device__ float PI() { return 3.141592653589793f; }
inline constexpr __device__ float RPI() { return 0.3183098861837907f; }

inline constexpr __device__ uint32_t NERF_GRID_N_CELLS(const uint32_t size) { return size * size * size; }

inline __host__ __device__ uint32_t grid_mip_offset(uint32_t mip, const uint32_t size) {
	return NERF_GRID_N_CELLS(size) * mip;
}

template <typename T>
inline __host__ __device__ T div_round_up(T val, T divisor) {
    return (val + divisor - 1) / divisor;
}

inline __host__ __device__ float clamp(const float x, const float min, const float max) {
    return fminf(max, fmaxf(min, x));
}

// Define a dot product function for our vec3 struct
template <typename T>
inline __device__ T dot(const vec3<T>& a, const vec3<T>& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename T>
inline __device__ T distance(const vec3<T>& a, const vec3<T>& b) {
    return sqrtf(dot(a - b, a - b));
}

inline __device__ int mip_from_pos(const float x, const float y, const float z, const float max_cascade) {
    const float mx = fmaxf(fabsf(x), fmaxf(fabs(y), fabs(z)));
    int exponent;
    frexpf(mx, &exponent); // [0, 0.5) --> -1, [0.5, 1) --> 0, [1, 2) --> 1, [2, 4) --> 2, ...
    return fminf(max_cascade - 1, fmaxf(0, exponent));
}

inline __host__ __device__ uint32_t __expand_bits(uint32_t v)
{
	v = (v * 0x00010001u) & 0xFF0000FFu;
	v = (v * 0x00000101u) & 0x0F00F00Fu;
	v = (v * 0x00000011u) & 0xC30C30C3u;
	v = (v * 0x00000005u) & 0x49249249u;
	return v;
}

inline __host__ __device__ uint32_t __morton3D(uint32_t x, uint32_t y, uint32_t z)
{
	uint32_t xx = __expand_bits(x);
	uint32_t yy = __expand_bits(y);
	uint32_t zz = __expand_bits(z);
	return xx | (yy << 1) | (zz << 2);
}

inline __host__ __device__ uint32_t __morton3D_invert(uint32_t x)
{
	x = x & 0x49249249;
	x = (x | (x >> 2)) & 0xc30c30c3;
	x = (x | (x >> 4)) & 0x0f00f00f;
	x = (x | (x >> 8)) & 0xff0000ff;
	x = (x | (x >> 16)) & 0x0000ffff;
	return x;
}

inline __device__  float dot(const vec3<float>& a, const vec3<float>& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline __device__ vec3<float> normalize(const vec3<float>& v) {
    float len = sqrtf(dot(v, v));
    if (len == 0) return vec3<float>(0, 0, 0); // Avoid division by zero
    return vec3<float>{v.x / len, v.y / len, v.z / len};
}

template<typename scalar_t>
inline __device__ vec3<scalar_t> float_to_scalar(const vec3<float>& vec)
{
    vec3<scalar_t> vec_to_s = {
        static_cast<scalar_t>(vec.x),
        static_cast<scalar_t>(vec.y),
        static_cast<scalar_t>(vec.z)
    };
    return vec_to_s;
}

template <typename scalar_t>
__device__ vec3<scalar_t> contract(const vec3<scalar_t>& pos)
{
    scalar_t max_abs = fmaxf(fabsf(pos.x), fmaxf(fabsf(pos.y), fabsf(pos.z)));
    if(max_abs <= 1.0f){
        return pos;
    }

    scalar_t x = pos.x;
    scalar_t y = pos.y;
    scalar_t z = pos.z;

    if(fabsf(x) == max_abs){
        x = (2.0f - 1.0f / fabsf(x)) * (x > 0.0f ? 1.0f : -1.0f);
        y = y / fabsf(pos.x);
        z = z / fabsf(pos.x);
    }
    else if(fabsf(y) == max_abs){
        x = x / fabsf(pos.y);
        y = (2.0f - 1.0f / fabsf(y)) * (y > 0.0f ? 1.0f : -1.0f);
        z = z / fabsf(pos.y);
    }
    else
    {
        x = x / fabsf(pos.z);
        y = y / fabsf(pos.z);
        z = (2.0f - 1.0f / fabsf(z)) * (z > 0.0f ? 1.0f : -1.0f);
    }

    return vec3<scalar_t>{x, y, z};

}

template<typename scalar_t>
__device__ scalar_t get_depth_gradient_factor_depth_range(
    uint32_t x, uint32_t y, int s,
    const scalar_t* depths,
    const int depth_dim,
    const ivec2<int>& resolution
)
{
    uint32_t n_mask_points = s * (resolution.x * resolution.y);

    //- Helper lambda to get the center depth for a given pixel
    auto get_center_depth = [&](uint32_t px, uint32_t py) -> scalar_t{
        uint32_t pixel_base_idx = n_mask_points + py * resolution.x + px;
        uint32_t depth_range_idx = pixel_base_idx * depth_dim;

        scalar_t d_min = depths[depth_range_idx];
        scalar_t d_max = depths[depth_range_idx + 1];

        if(d_min < 0 || d_max < 0) return 1000.f; //Range is invalid (may be background)

        return (d_min + d_max) * 0.5f;

    };
    

    //Sample neighboring pixels for central differences (with boundary checks)
    scalar_t d_right = get_center_depth(min(x + 1, (uint32_t)resolution.x - 1), y);
    scalar_t d_left = get_center_depth(max((int)x - 1, 0), y);
    scalar_t d_up = get_center_depth(x,  min(y + 1, (uint32_t)resolution.y - 1));
    scalar_t d_down = get_center_depth(x, max((int)y - 1, 0));

    //Calculate depth differences (gradient)
    scalar_t gx = d_right - d_left;
    scalar_t gy = d_up - d_down;


    // Use squared magnitude to avoid costly sqrt()
    scalar_t grad_mag_sq = gx * gx + gy * gy;

    // A tuning parameter. Higher values make the tolerance shrink faster with gradients. Start with 100.0f
    const float k = 100.0f;

    // Exponential decay factor. Returns 1.0 for flat areas (grad=0), and drops towards 0.0 for sharp edges.
    return __expf(-k * grad_mag_sq);

}

template <typename scalar_t>
__device__ scalar_t compute_voxel_depth(
    const vec3<scalar_t>& voxel_pos_in,
    const mat4x3& cam_matrix
) {
    
    const vec3<float> voxel_pos = {
        static_cast<float>(voxel_pos_in.x),
        static_cast<float>(voxel_pos_in.y),
        static_cast<float>(voxel_pos_in.z)
    };

    //Find camera origin
    const vec3<float> camera_origin = cam_matrix[3];
    const vec3<float> camera_fwd = cam_matrix[2];
    vec3<float> vec_to_pos = voxel_pos - camera_origin;
    float depth = static_cast<scalar_t>(dot(camera_fwd, vec_to_pos));
    
    return static_cast<scalar_t>(depth);
}

/**                                        
 * Computes mean num_samples in the voxel's projected 2D footprint using              
 * an O(1) summed-area table (integral image) query.                                  
 *                                         
 * Projects all 8 corners of the voxel cube to find the bounding box, then            
 * reads the precomputed prefix-sum buffer for a single-pass area query.              
 *                                         
 * Returns `fallback` when fewer than 2 corners are on-screen (degenerate footprint). 
 */ 

template <typename scalar_t>
__device__ float footprint_mean_std_num_samples(
    const vec3<scalar_t>  voxel_pos,
    const scalar_t voxel_size,
    const ivec2<int> resolution,
    const vec2<scalar_t>  focal_lengths,
    const  mat4x3& cam_matrix,
    const vec2<scalar_t> screen_centers,
    const int s,
    const int64_t* __restrict__ integral_sum,
    const double* __restrict__ integral_sq,
    const float fallback,
    float&      out_mean,
    float&      out_std
)
{
    const int64_t integral_W = (int64_t)(resolution.x + 1);
    scalar_t half_vs = voxel_size * 0.5f;
    uint32_t bb_x0 = (uint32_t)resolution.x, bb_y0 = (uint32_t)resolution.y;
    uint32_t bb_x1=0, bb_y1 = 0;
    int valid_corners = 0;

    #pragma unroll
    for (int c=0; c < 8; c++){
        vec3<scalar_t> cp = {
            voxel_pos.x + ((c & 1) ? half_vs : -half_vs),
            voxel_pos.y + ((c & 2) ? half_vs : -half_vs),
            voxel_pos.z + ((c & 4) ? half_vs : -half_vs)
        };
        vec2<scalar_t> cuv = pos_to_uv(cp, resolution, focal_lengths,
                                        cam_matrix, false, screen_centers, true);
        if (cuv.x >= 0.0f && cuv.y >= 0.0f && cuv.x < 1.0f && cuv.y < 1.0f){
            uint32_t cx = (uint32_t)(resolution.x * cuv.x);
            uint32_t cy = (uint32_t)(resolution.y * cuv.y);
            bb_x0 = min(bb_x0, cx); bb_y0 = min(bb_y0, cy);
            bb_x1 = max(bb_x1, cx); bb_y1 = max(bb_y1, cy);
            valid_corners++;
        }
    }

    if(valid_corners < 2 || bb_x1 < bb_x0 || bb_y1 < bb_y0){
        out_mean = fallback;
        out_std = 0.0f;
        return;
    }
        
    int64_t iH = (int64_t)(resolution.y + 1);
    int64_t view_offset = (int64_t)s * iH * integral_W;
    float area = (float)((bb_x1 - bb_x0 + 1) * (bb_y1 - bb_y0 +1));

    // Mean: from int64 sum-integral
    int64_t sum_val = integral_sum[view_offset + (int64_t)(bb_y1 + 1) * integral_W + (bb_x1 + 1)]
                    -  integral_sum[view_offset + (int64_t)bb_y0       * integral_W + (bb_x1 + 1)]
                    -  integral_sum[view_offset + (int64_t)(bb_y1 + 1) * integral_W + bb_x0      ]
                    +  integral_sum[view_offset + (int64_t)bb_y0       * integral_W + bb_x0 ];
    
    out_mean = (float)sum_val / fmaxf(area, 1.0f);

    // Std dev: from float64 sq-sum-integral  (Var = E[X²] - E[X]²)
    double sum_sq = integral_sq[view_offset + (int64_t)(bb_y1 + 1) * integral_W + (bb_x1 + 1)]
                  - integral_sq[view_offset + (int64_t)bb_y0       * integral_W + (bb_x1 + 1)]
                  - integral_sq[view_offset + (int64_t)(bb_y1 + 1) * integral_W + bb_x0] 
                  + integral_sq[view_offset + (int64_t)bb_y0       * integral_W + bb_x0];
    double mean_sq = sum_sq / fmaxf((double)area, 1.0);
    double var =     mean_sq - (double)out_mean * (double)out_mean;
    out_std = (float)sqrt(fmax(var, 0.0));               
}

template <typename scalar_t>
__device__ scalar_t thin_structure_voxel_mask_val_depth_range(
    const scalar_t voxel_size,
    const vec3<scalar_t>& voxel_pos,
    const ivec2<int>& resolution,
    const vec2<scalar_t>& focal_length,
    const mat4x3& cam_matrix,
    const vec2<scalar_t>& screen_center,
    const bool simple_norm,
    const int s,
    const scalar_t* masks,
    const scalar_t* depths,
    const int depth_dim,
    const float base_tolerance_multiplier,
    const scalar_t mask_val,
    const float per_sample_bonus,
    const float max_bonus,
    const float percent_covered_threshold,
    const bool flag
){
    // First, calculate half the size of the voxel for the offsets.
    scalar_t half_size = voxel_size / 2.0f;
    // The 8 corners are the center position offset by +/- half_size in each dimension.
    vec3<scalar_t> corners[8] = {
        voxel_pos + vec3<scalar_t>{-half_size, -half_size, -half_size}, // Min corner (bottom-left-back)
        voxel_pos + vec3<scalar_t>{ half_size, -half_size, -half_size},
        voxel_pos + vec3<scalar_t>{-half_size,  half_size, -half_size},
        voxel_pos + vec3<scalar_t>{ half_size,  half_size, -half_size},
        voxel_pos + vec3<scalar_t>{-half_size, -half_size,  half_size},
        voxel_pos + vec3<scalar_t>{ half_size, -half_size,  half_size},
        voxel_pos + vec3<scalar_t>{-half_size,  half_size,  half_size},
        voxel_pos + vec3<scalar_t>{ half_size,  half_size,  half_size}  // Max corner (top-right-front)
    };
    //2. Compute the voxel depth for considering depth consistency with the pixels
    scalar_t voxel_depth = compute_voxel_depth(voxel_pos, cam_matrix);

    // 3. Find the 2D bounding box of the projection
    vec2<scalar_t> min_uv = {1.0f, 1.0f}, max_uv = {0.0f, 0.0f};
    for (int i = 0; i < 8; ++i) {
        vec2<scalar_t> uv_corner = pos_to_uv(corners[i], resolution, focal_length, cam_matrix, false, screen_center, simple_norm);
        min_uv.x = fminf(min_uv.x, uv_corner.x); 
        min_uv.y = fminf(min_uv.y, uv_corner.y);
        max_uv.x = fmaxf(max_uv.x, uv_corner.x); 
        max_uv.y = fmaxf(max_uv.y, uv_corner.y);
    }
    // Convert normalized UV bbox to integer pixel coordinates
    int start_x = max(0, (int)(min_uv.x * resolution.x));
    int end_x   = min((int)resolution.x - 1, (int)(max_uv.x * resolution.x));
    int start_y = max(0, (int)(min_uv.y * resolution.y));
    int end_y   = min((int)resolution.y - 1, (int)(max_uv.y * resolution.y));
    
    scalar_t max_mask_in_footprint = 0.0f;
    scalar_t percent_covered = 0.0f;
    uint32_t n_mask_points = s * (resolution.x * resolution.y);
    voxel_depth = abs(voxel_depth); //work on absolute value, -ve is just because of convention change

    int total_pixels = (end_x - start_x  + 1) * (end_y - start_y + 1);
    
    for (int y_fp = start_y; y_fp <= end_y; ++y_fp) {
        for (int x_fp = start_x; x_fp <= end_x; ++x_fp) {
            uint32_t sample_idx = n_mask_points  + y_fp * resolution.x + x_fp;
            scalar_t mask_val = masks[sample_idx];
            uint32_t sample_idx_depth = sample_idx * depth_dim;
            scalar_t depth_expected = depths[sample_idx_depth + 3];
            scalar_t num_samples = depths[sample_idx_depth + 4];
            float bonus = fminf(max_bonus, per_sample_bonus * num_samples);
            float depth_tolerance = (base_tolerance_multiplier*2.0f + bonus) * voxel_size;
            bool valid_voxel_depth = fabsf(voxel_depth - depth_expected) <= depth_tolerance;
            percent_covered += ((mask_val > 0.5f && valid_voxel_depth) ? 1.0f : 0.0f);
            max_mask_in_footprint = fmaxf(max_mask_in_footprint, mask_val);

        }
    }
    
    percent_covered /= (scalar_t)((end_x - start_x + 1) * (end_y - start_y + 1));

    return (percent_covered >= percent_covered_threshold ? max_mask_in_footprint : (scalar_t)0);
}

template <typename scalar_t>
__device__ scalar_t thin_structure_segmentation_grid_gs(
    const uint32_t voxel_idx,
    const scalar_t voxel_size,
    const vec3<scalar_t>& voxel_pos,
    const ivec2<int>& resolution,
    const vec2<scalar_t>& focal_length,
    const mat4x3& cam_matrix,
    const vec2<scalar_t>& screen_center,
    const bool simple_norm,
    const int s,
    const scalar_t* masks,
    const scalar_t* depths,
    const int depth_dim,
    const float base_tolerance_multiplier,
    const scalar_t mask_val,
    const float per_sample_bonus,
    const float max_bonus,
    const float percent_covered_threshold,
    const int64_t* __restrict__ integral_num_samples,
    const double* __restrict__ integral_num_samples_sq
){
    // First, calculate half the size of the voxel for the offsets.
    scalar_t half_size = voxel_size * 0.5f;

    // Compute voxel depth for depth consistency checks
    scalar_t voxel_depth = abs(compute_voxel_depth(voxel_pos, cam_matrix));

    // Find 2D bounding box by projecting the 8 voxel corners
    // The 8 corners are the center position offset by +/- half_size in each dimension.
    vec2<scalar_t> min_uv = {1.0f, 1.0f}, max_uv = {0.0f, 0.0f};
    #pragma unroll
    for(int c= 0; c < 8; c++) {
        vec3<scalar_t> cp = {
            voxel_pos.x + ((c & 1) ? half_size : -half_size),
            voxel_pos.y + ((c & 2) ? half_size : -half_size),
            voxel_pos.z + ((c & 4) ? half_size : -half_size)
        };

        vec2<scalar_t> uv_corner = pos_to_uv(cp, resolution, focal_length, cam_matrix, false, screen_center, simple_norm);
        min_uv.x = fminf(min_uv.x, uv_corner.x); 
        min_uv.y = fminf(min_uv.y, uv_corner.y);
        max_uv.x = fmaxf(max_uv.x, uv_corner.x); 
        max_uv.y = fmaxf(max_uv.y, uv_corner.y);
    }

    // Convert normalized UV bbox to integer pixel coordinates
    int start_x = max(0, (int)(min_uv.x * resolution.x));
    int end_x   = min((int)resolution.x - 1, (int)(max_uv.x * resolution.x));
    int start_y = max(0, (int)(min_uv.y * resolution.y));
    int end_y   = min((int)resolution.y - 1, (int)(max_uv.y * resolution.y));

    const int A_bbox = (end_x - start_x + 1) * (end_y - start_y + 1);
    const int n_min_depth = max(N_ABS_FLOOR, (int)ceilf(RHO_OCC * (float)A_bbox));

    // Compute footprint-local μ and σ of num_samples ONCE before the pixel loop.     
    // Fallback 0.0 → if BB fails, all pixels are classified as layered (conservative).
    float local_mean_samples, local_std_samples;
    footprint_mean_std_num_samples(
        voxel_pos, voxel_size, resolution, focal_length, cam_matrix, screen_center, s, 
        integral_num_samples, integral_num_samples_sq,
        0.0f, local_mean_samples, local_std_samples
    );
    float adaptive_threshold = local_mean_samples + local_std_samples;
    
    scalar_t max_mask_in_footprint = 0.0f;
    uint32_t n_mask_points = s * (resolution.x * resolution.y);
    voxel_depth = abs(voxel_depth); //work on absolute value, -ve is just because of convention change

    int total_pixels = (end_x - start_x  + 1) * (end_y - start_y + 1);
    //Precompute unprojection helpers (z-space)
    const vec3<float> cam_r0 = cam_matrix.get_col(0);   // row 0 of R_c2w
    const vec3<float> cam_r1 = cam_matrix.get_col(1);
    const vec3<float> cam_r2 = cam_matrix.get_col(2);
    const vec3<float> cam_origin = cam_matrix.get_translation();
    const float inv_fx_res_x = (float)resolution.x / (float)focal_length.x;
    const float inv_fy_res_y = (float)resolution.y / (float)focal_length.y;
    const float gate_3d = 1.5f * (float)voxel_size;
    const float gate_3d_sq = gate_3d * gate_3d;

    float min_d2_to_surface = FLT_MAX;
    int n_within_gate = 0;
    int n_depth_valid=0;
    int n_mask_and_depth_valid = 0;
    
    for (int y_fp = start_y; y_fp <= end_y; ++y_fp) {
        for (int x_fp = start_x; x_fp <= end_x; ++x_fp) {
            uint32_t sample_idx = n_mask_points  + y_fp * resolution.x + x_fp;
            scalar_t mask_val = masks[sample_idx];
            uint32_t sample_idx_depth = sample_idx * depth_dim;
            scalar_t depth_min = depths[sample_idx_depth];
            scalar_t num_samples = depths[sample_idx_depth + 2];
            scalar_t depth_median = depths[sample_idx_depth + 3];
        
        #if !NO_DEPTH_VOTING
            if(depth_median < 1e-5)
                continue;
        #endif

            // Stricter depth check: tightening + layered-pixel depth_min gate
            float excess = fmaxf((float)num_samples - local_mean_samples , 0.0f);
            float tightening = 1.0f / (1.0f + per_sample_bonus * excess);
            float depth_tolerance = base_tolerance_multiplier * voxel_size * tightening;

            bool layered_pixel = ((float)num_samples > adaptive_threshold);
            bool valid_voxel_depth;
            if(layered_pixel){
                valid_voxel_depth = (voxel_depth - depth_min) <= depth_tolerance;
            }
            else{
                valid_voxel_depth = fabsf(voxel_depth - depth_median) <= depth_tolerance;
            }
        #if NO_DEPTH_VOTING
            if(true){
        #else    
            if(valid_voxel_depth){
        #endif
                n_depth_valid += 1;
                
                if(mask_val > 0.5f){
                    n_mask_and_depth_valid += 1;
                    max_mask_in_footprint = fmaxf(max_mask_in_footprint, mask_val);

                    // --- Unproject pixel (x_fp, y_fp) to 3D (z-space) ---                       
                    // Depth convention must match compute_voxel_depth(): z-space.
                    float d_px = (float)(layered_pixel ? depth_min : depth_median);

                    float u = ((float)x_fp + 0.5f) / (float)resolution.x;
                    float v = ((float)y_fp + 0.5f) / (float)resolution.y;
                    
                    float x_cam = (u - (float)screen_center.x) * inv_fx_res_x * d_px;
                    float y_cam = (v - (float)screen_center.y) * inv_fy_res_y * d_px;
                    float z_cam = d_px;
                    vec3<float> p_cam = {x_cam, y_cam, z_cam};

                    vec3<float> p_world = {
                        dot(cam_r0, p_cam) + cam_origin.x,
                        dot(cam_r1, p_cam) + cam_origin.y,
                        dot(cam_r2, p_cam) + cam_origin.z,
                    };
                    
                    float dx = p_world.x - (float)voxel_pos.x;
                    float dy = p_world.y - (float)voxel_pos.y;
                    float dz = p_world.z - (float)voxel_pos.z;
                    float d2 = dx*dx + dy*dy + dz*dz;
                    if(d2 < min_d2_to_surface) min_d2_to_surface = d2;
                }
            }
        }
    }

    // --- Degeneracy floor: insufficient depth-consistent samples in footprint ---
#if NO_DEPTH_VOTING
    if(false) {
#else
    if (n_depth_valid < n_min_depth) {
#endif
        return (scalar_t)0;
    }
    
    scalar_t percent_covered = (n_depth_valid > 0) ? (scalar_t)n_mask_and_depth_valid / (scalar_t)n_depth_valid : (scalar_t)0;
    
#if NO_DEPTH_VOTING
    const bool dist_gate_pass = true;
#else
    const bool dist_gate_pass = (min_d2_to_surface <= gate_3d_sq);
#endif

    return (dist_gate_pass && percent_covered >= percent_covered_threshold) ? max_mask_in_footprint : (scalar_t)0;
}

template <typename scalar_t>
__device__ vec2<scalar_t> pos_to_uv(
    const vec3<scalar_t>& pos,
    const ivec2<int>& resolution,
    const vec2<scalar_t>& focal_length,
    const mat4x3& camera_matrix,
    const bool flag,
    const vec2<scalar_t>& screen_center,
    const bool simple_norm
){
    //Transform the position to camera space
    const vec3<float> camera_pos = camera_matrix.get_translation();
    vec3<float> pos_float = vec3<float>{(float)pos.x, (float)pos.y, (float)pos.z};
    vec3<float> dir = vec3<float>(pos_float - camera_pos);
    

    // Apply camera rotation (camera is already inverted by transposing in segmentation.py)
    vec3<float> cam_x = camera_matrix[0];
    vec3<float> cam_y = camera_matrix[1];
    vec3<float> cam_z = camera_matrix[2];

    vec3<float> cam_dir = vec3<float>(
        dot(dir, cam_x),
        dot(dir, cam_y),
        dot(dir, cam_z)
    );
    
    float proj_x, proj_y;
    // Perspective projection
    if(simple_norm){
        if (cam_dir.z <= 0) {
            return vec2<scalar_t>{-1.0f, -1.0f}; // Behind camera
        }
        proj_x = cam_dir.x / cam_dir.z;
        proj_y = cam_dir.y / cam_dir.z;
    }
    else{
        if (cam_dir.z >= 0) { //Following mip-nerf convention
            return vec2<scalar_t>{-1.0f, -1.0f}; // Behind camera
        }
        proj_x = cam_dir.x / -cam_dir.z;
        proj_y = cam_dir.y / -cam_dir.z;
    }

    // Convert to UV coordinates
    vec2<scalar_t> uv;
    uv.x = proj_x * focal_length.x / resolution.x + screen_center.x;
    if(simple_norm)
        uv.y = proj_y * focal_length.y / resolution.y + screen_center.y; // Invert y-axis
    else
        uv.y = -proj_y * focal_length.y / resolution.y + screen_center.y;

    return uv;
}

template <typename scalar_t>
inline __device__ Ray uv_to_ray(
	uint32_t spp,
	const vec2<scalar_t>& uv,
	const ivec2<int>& resolution,
	const vec2<scalar_t>& focal_length,
	const mat4x3& camera_matrix,
	const vec2<scalar_t>& screen_center,
    const bool simple_norm,
	const float near_distance = 0.0f
) {
	vec3<float> dir_cam;
    dir_cam.x = (float)(uv.x - screen_center.x) * resolution.x / (float)focal_length.x;
    if(simple_norm){
            dir_cam.y = (float)(uv.y - screen_center.y) * resolution.y / (float)focal_length.y;
    }
    else{
        dir_cam.y = -(float)(uv.y - screen_center.y) * resolution.y / (float)focal_length.y;
    }
    dir_cam.z = simple_norm  ? 1.0f: -1.0f;

    // Transform the ray direction from camera space to world space, Considering get_col() as matrix is transposed in segmentation.py
    vec3<float> cam_x = camera_matrix.get_col(0);
    vec3<float> cam_y = camera_matrix.get_col(1);
    vec3<float> cam_z = camera_matrix.get_col(2);

    vec3<float> world_ray_dir = vec3<float>{
        dot(dir_cam, cam_x),
        dot(dir_cam, cam_y),
        dot(dir_cam, cam_z)
    };
    //World ray direction is normalized later in backproject_uv_to_pos

	vec3<float> origin = camera_matrix[3];
	
	return {origin, world_ray_dir};
}

__device__ float lerp_segmentation(float a, float b, float t) {
    return a + t * (b - a);
}

template <typename scalar_t>
__device__ scalar_t sample_mask(const scalar_t* mask, int mask_idx, const ivec2<int>& mask_resolution, const vec2<scalar_t>& uv) {
    // Check if UV is within valid range
    if (uv.x < 0.0f || uv.y < 0.0f || uv.x >= 1.0f || uv.y >= 1.0f) {
        return 0.0f;
    }
    
    // Convert UV to pixel coordinates
    float x = (float)uv.x * mask_resolution.x;
    float y = (float)uv.y * mask_resolution.y;

	int n_pixels = mask_resolution.x * mask_resolution.y;
    
    // Bilinear interpolation
    int x0 = floorf(x);
    int y0 = floorf(y);
    int x1 = min(x0 + 1, mask_resolution.x - 1);
    int y1 = min(y0 + 1, mask_resolution.y - 1);
    
    float wx = x - x0;
    float wy = y - y0;

	int idx1 = y0 * mask_resolution.x + x0;
	int idx2 = y0 * mask_resolution.x + x1;
	int idx3 = y1 * mask_resolution.x + x0;
	int idx4 = y1 * mask_resolution.x + x1;

	if(idx1 >=n_pixels || idx2>=n_pixels || idx3>=n_pixels || idx4>=n_pixels)
		return 0.0f;

    
    float v00 = (float)mask[mask_idx * n_pixels + idx1];
    float v01 = (float)mask[mask_idx * n_pixels + idx2];
    float v10 = (float)mask[mask_idx * n_pixels + idx3];
    float v11 = (float)mask[mask_idx * n_pixels + idx4];
    
    float v0 = lerp_segmentation(v00, v01, wx);
    float v1 = lerp_segmentation(v10, v11, wx);
    
    return (scalar_t)lerp_segmentation(v0, v1, wy);
}

__device__ void quat_to_tangent_axes(
    const float4& q,  //(x, y, z, w)  sclar last-order by default is followed
    float3& t0,       // first tangent axis (scaled by s0)
    float3& t1       // second tangent axis (scaled by s1)
)
{
    float x = q.x, y = q.y, z = q.z, w = q.w;

    //First column of rotation matrix (local X axis)
    t0.x = 1.0f - 2.0f * (y*y + z*z);
    t0.y = 2.0f * (x*y + w * z);
    t0.z = 2.0f * (x*z - w*y);

    //Second column of rotation matrix (local Y axis)
    t1.x = 2.0f * (x*y - w*z);
    t1.y = 1.0f - 2.0f * (x*x + z*z);
    t1.z = 2.0f * (x*z + w*y);
}

////////////////////////////////////////////////////
/////////////          Segmentation        /////////////
////////////////////////////////////////////////////

template <typename scalar_t>
__global__ void kernel_mark_segmentation_grid_multi_scale_depth_range(
    const uint32_t n_elements,
    const uint32_t n_masks,
    const uint32_t m_masks,
    const uint32_t spp,
    const uint32_t bound,
    const uint32_t grid_size,
    const scalar_t *__restrict__ masks,
    const scalar_t *__restrict__ bg_masks,
    const scalar_t *__restrict__ depths,
    const int depth_dim,
    scalar_t *__restrict__ segmentation_grid,
    const scalar_t *__restrict__ density_grid,
    const scalar_t *__restrict__ scales,
    const ivec2<int> *__restrict__ resolution,
    const scalar_t *__restrict__ cams,
    const bool simple_norm,
    const float min_near,
    const vec2<scalar_t> *__restrict__ focal_lengths,
    const vec2<scalar_t> *__restrict__ screen_centers,
    uint32_t *num_voxels_set,
    const float density_thresh,
    const float thin_structure_density_thresh,
    const float consensus_threshold,
    const float base_tolerance_multiplier,
    const float per_sample_bonus,
    const float max_bonus,
    const float percent_covered_threshold,
    const float depth_range_factor    
)
{
    // Get voxel position
    uint32_t voxel_idx = threadIdx.x + blockIdx.x * blockDim.x;
    bool flag = false;
    
    if (voxel_idx >= n_elements) return;

	uint32_t level = voxel_idx / NERF_GRID_N_CELLS(grid_size);
	uint32_t pos_idx = voxel_idx % NERF_GRID_N_CELLS(grid_size);

	uint32_t x = __morton3D_invert(pos_idx>>0);
	uint32_t y = __morton3D_invert(pos_idx>>1);
	uint32_t z = __morton3D_invert(pos_idx>>2);

    scalar_t cascade_bound = fminf(scalbnf(1.0f, level), bound);

	scalar_t voxel_size = cascade_bound * 2.0f / grid_size;//scalbnf((2.0f * bound)/ NERF_GRIDSIZE(), level);
	vec3<scalar_t> voxel_pos = vec3<scalar_t>{
        ((scalar_t)x + 0.5f) / grid_size, 
        ((scalar_t)y + 0.5f) / grid_size, 
        ((scalar_t)z + 0.5f) / grid_size 
    }; // Normalized to [0,1] centered on voxel

    // Map to world coordinates in [-bound, bound]
    voxel_pos.x = (voxel_pos.x * 2.0f - 1.0f) * cascade_bound;//bound * scalbnf(1.0f, level);
    voxel_pos.y = (voxel_pos.y * 2.0f - 1.0f) * cascade_bound;//bound * scalbnf(1.0f, level);
    voxel_pos.z = (voxel_pos.z * 2.0f - 1.0f) * cascade_bound;//bound * scalbnf(1.0f, level);
    
    // Calculate voxel position in 3D space
    uint32_t mip = mip_from_pos(voxel_pos.x, voxel_pos.y, voxel_pos.z, n_elements / NERF_GRID_N_CELLS(grid_size));//level;
    
    // Track votes across all scales
    scalar_t weighted_votes = 0.0f;
    scalar_t total_weight = 0.0f;
	//trial code
	uint32_t n_mask_points = resolution[0].x * resolution[0].y;
	bool index_set = false;
	scalar_t min_distance = FLT_MAX;
    bool check_further;
    const float max_absolute_dist = 0.04f;
    bool apply_check;

    // For each scale/mask
    for (int s = 0; s < n_masks; s++) {

        check_further = true;
        
        //Get camera parameters for this mask
        mat4x3 cam_matrix;
        for(uint32_t i = 0; i < 12; ++i) {
            cam_matrix.m[i] = static_cast<float>(cams[s * 12 + i]);
        }

        // Project voxel to 2D mask
		
		vec2<scalar_t> uv = pos_to_uv(voxel_pos, resolution[0], focal_lengths[0], cam_matrix, false, 
            screen_centers[0], simple_norm);

        if (uv.x >= 0.0f && uv.y >= 0.0f && uv.x < 1.0f && uv.y < 1.0f) {
            
			
			//ivec2 pixel_2d = ivec2{(int)(resolution.x * uv.x), (int)(resolution.y * uv.y)};
			uint32_t x_coord = static_cast<uint32_t>(resolution[0].x * uv.x);
			uint32_t y_coord = static_cast<uint32_t>(resolution[0].y * uv.y);
            uint32_t sample_idx = s * n_mask_points + y_coord * resolution[0].x + x_coord;
            
            // Sample mask value at projection
            scalar_t mask_val = masks[sample_idx]; //sample_mask(masks, s, resolution[0], uv);
            scalar_t voxel_depth = compute_voxel_depth(voxel_pos, cam_matrix);
           
            voxel_depth = abs(voxel_depth); //work on absolute value, -ve is just because of convention change

            if(mask_val >= 0.5f)
            {
                if(density_grid[voxel_idx] < density_thresh)
                {
                    continue;
                }
                // --- THICK STRUCTURE PATH: Use Standard Distance Check ---

                //Get the ray for the current pixel
                Ray ray = uv_to_ray(
                    spp,
                    uv,
                    resolution[0],
                    focal_lengths[0],
                    cam_matrix,
                    screen_centers[0],
                    simple_norm,
                    min_near
                );
                vec3<float> norm_d = normalize(ray.d);

                //Find the closest pt on the ray's line to our voxel
                //Explicitly cast the float vector (ray.o) to the scalar_t type
                vec3<scalar_t> ray_o_s = float_to_scalar<scalar_t>(ray.o);
                //Explicitly cast the float vector (ray.o) to the scalar_t type
                vec3<scalar_t> norm_d_s = float_to_scalar<scalar_t>(norm_d);

                vec3<scalar_t> vec_to_voxel;
                vec_to_voxel = voxel_pos - ray_o_s; 

                scalar_t closest_depth_on_ray = dot(vec_to_voxel, norm_d_s);

                // Get depth from depth map
                uint32_t sample_idx_depth = sample_idx * (uint32_t)depth_dim;
                scalar_t depth_min = depths[sample_idx_depth];
                scalar_t depth_max = depths[sample_idx_depth + 1];
                scalar_t depth_expected = depths[sample_idx_depth + 3];
                scalar_t num_samples = depths[sample_idx_depth + 4];

                //Clamp the projection depth to lie in valid segment
                scalar_t clamped_depth = clamp(closest_depth_on_ray, depth_min, depth_max);

                vec3<scalar_t> closest_pt_on_segment = ray_o_s + norm_d_s * clamped_depth;
                
                scalar_t  dist;
                if(!simple_norm){ //Only for unbounded scene
                    vec3<scalar_t> closest_pt_on_segment_after_contract = contract(closest_pt_on_segment);
                    dist = distance(voxel_pos, closest_pt_on_segment_after_contract);
                }
                else{
                    dist = distance(voxel_pos, closest_pt_on_segment);
                }
                    
                
                //Define the tolerance, penalizing it with sharp edges
                float depth_gradient_factor = get_depth_gradient_factor_depth_range(x_coord, y_coord, s, depths, depth_dim, resolution[0]);
                float spatial_tolerance = voxel_size * depth_gradient_factor;
                float dist_tolerance = spatial_tolerance + depth_range_factor * (depth_max - depth_min);
                
                //Adaptive depth tolerance based on the number of samples
                
                float bonus = fminf(per_sample_bonus * num_samples, max_bonus);
                float depth_tolerance = (base_tolerance_multiplier + bonus) * voxel_size;                
                
                //Check if the voxel is within the valid depth interval
                if(dist <= dist_tolerance && fabsf(voxel_depth - depth_expected) <= depth_tolerance)
                {
                    scalar_t depth_range_center = (depth_min + depth_max) * 0.5f;
                    scalar_t depth_range_half_width = (depth_max - depth_min) * 0.5f;

                    // Use a small epsilon to avoid division by zero by very thin ranges
                    depth_range_half_width = fmaxf(depth_range_half_width, 1e-5f);

                    scalar_t normalized_dist = fabsf(clamped_depth - depth_range_center) / depth_range_half_width;
                    // Apply distance penalty (reduces probability with distance)
                    // A voxel at the center has weight 1.0, falls to ~0.6 at the edges
                    scalar_t depth_weight = __expf(-0.8f * normalized_dist * normalized_dist);
                    
                    // Scale-specific weight
                    scalar_t scale_weight = 1.0f;
                    if (scales[s] > 1.4f) scale_weight = 0.9f;      // Far view
                    else if (scales[s] < 0.8f) scale_weight = 0.7f; // Close view
                    
                    scalar_t weight = scale_weight * depth_weight;
                    
                    // Only count if it's close enough to the surface
                    
                    weighted_votes += mask_val * weight;
                    total_weight += weight;
                    check_further = false; // This voxel center is closely mapped to a SAM mask based pixel
                }
            }
            if(check_further && scales[s] < 0.8f && mask_val > 0.1)
            {
                bool is_potential_thin_structure = density_grid[voxel_idx] >= thin_structure_density_thresh;
                if(is_potential_thin_structure)
                {
                    // If it's a potential thin structure, use the voxel mask value
                    scalar_t thin_voxel_mask_val = thin_structure_voxel_mask_val_depth_range(voxel_size, voxel_pos, resolution[0], focal_lengths[0], 
                        cam_matrix, screen_centers[0], simple_norm, s, masks, depths, depth_dim, base_tolerance_multiplier, mask_val,
                        per_sample_bonus, max_bonus, percent_covered_threshold, flag
                    );

                    if(thin_voxel_mask_val >= 0.6f)
                    {
                        // Scale-specific weight
                        scalar_t scale_weight = 1.0f; //Close view
                        weighted_votes += thin_voxel_mask_val * scale_weight;
                        total_weight += scale_weight;
                        check_further = false;
                    }
                }
            }
            
        }
    }

    //----- Iterate through the background masks to clean up -----
    for(int b=0; b < m_masks; b++)
    {
        //Get camera parameters for this mask
        mat4x3 bg_cam_matrix;
        for(uint32_t i = 0; i < 12; ++i) {
            bg_cam_matrix.m[i] = static_cast<float>(cams[(n_masks + b) * 12 + i]); //Camera after all the normal foreground masks
        }
        vec2<scalar_t> uv = pos_to_uv(voxel_pos, resolution[0], focal_lengths[0], bg_cam_matrix, false, 
            screen_centers[0],simple_norm);
        
        if (uv.x >= 0.0f && uv.y >= 0.0f && uv.x < 1.0f && uv.y < 1.0f) 
        {
            uint32_t x_coord = static_cast<uint32_t>(resolution[0].x * uv.x);
            uint32_t y_coord = static_cast<uint32_t>(resolution[0].y * uv.y);
            uint32_t sample_idx = b * n_mask_points + y_coord * resolution[0].x + x_coord;
            scalar_t bg_mask_val = bg_masks[sample_idx];

            //If the voxel projects to a background area in ANY of the background masks, set it to 0 and return
            if(bg_mask_val < 0.1f)
            {
                segmentation_grid[voxel_idx] = 0.0f;
                return;
            }
        }
    }

	//total_weight = 0;
	if(total_weight > 1e-4)
	{
		
		scalar_t val = weighted_votes / total_weight;
		
		segmentation_grid[voxel_idx] = val;

		if(segmentation_grid[voxel_idx] >= consensus_threshold){
            atomicAdd(num_voxels_set, 1);
        }
			
	}
	else{
        segmentation_grid[voxel_idx] = 0.0f;
    }
}

void mark_segmentation_grid_multi_scale_depth_range(
    const uint32_t n_elements,
    const uint32_t n_masks, 
    const uint32_t m_masks,
    const uint32_t  spp, 
    const uint32_t bound,
    const uint32_t grid_size,
    const at::Tensor& masks,
    const at::Tensor& bg_masks, 
    const at::Tensor& depths, 
    const int depth_dim,
    at::Tensor& segmentation_grid, 
    const at::Tensor& density_grid,
    const at::Tensor& scales, 
    const at::Tensor& resolution, 
    const at::Tensor& cams, 
    const bool simple_norm,
    const float min_near, 
    const at::Tensor& focal_lengths, 
    const at::Tensor& screen_centers,
    at::Tensor& num_voxels_set,
    const float density_thresh,
    const float thin_structure_density_thresh,
    const float consensus_threshold,
    const float base_tolerance_multiplier, const float per_sample_bonus, const float max_bonus,
    const float percent_covered_threshold,
    const float depth_range_factor)
{
    
    static constexpr uint32_t N_THREAD = 256;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    masks.scalar_type(), "mark_segmentation_grid_multi_scale_depth_range", ([&] {
        kernel_mark_segmentation_grid_multi_scale_depth_range<<<div_round_up(n_elements, N_THREAD), N_THREAD>>>(n_elements, 
            n_masks, m_masks, spp, bound, grid_size, masks.data_ptr<scalar_t>(), bg_masks.data_ptr<scalar_t>(), depths.data_ptr<scalar_t>(), 
            depth_dim,
            segmentation_grid.data_ptr<scalar_t>(),
            density_grid.data_ptr<scalar_t>(),
            scales.data_ptr<scalar_t>(), 
            (const ivec2<int>*)resolution.data_ptr<int>(),
            cams.data_ptr<scalar_t>(), 
            simple_norm,
            min_near,
            (const vec2<scalar_t>*)focal_lengths.data_ptr<scalar_t>(), 
            (const vec2<scalar_t>*)screen_centers.data_ptr<scalar_t>(),
            (uint32_t*)num_voxels_set.data_ptr<int>(),
            density_thresh,
            thin_structure_density_thresh,
            consensus_threshold,
            base_tolerance_multiplier, 
            per_sample_bonus, 
            max_bonus,
            percent_covered_threshold,
            depth_range_factor
        );
    }));

}

template <typename scalar_t>
__global__ void kernel_segmentation_grid_to_bitfield(
    const scalar_t* __restrict__ segmentation_grid,
    uint8_t* __restrict__ segmentation_bitfield,
    const uint32_t nonzero_elements,
    const float consensus_threshold ) 
{
    const uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= nonzero_elements) {
        segmentation_bitfield[idx] = 0;
        return;
    }
    segmentation_grid += idx * 8; // Each bitfield corresponds to 8 elements in the grid
    uint8_t bits = 0;

    #pragma unroll
    for (uint8_t j = 0; j < 8; j++) {
        bits |= (segmentation_grid[j] >= consensus_threshold) ? ((uint8_t)1 << j) : 0; //Only difference with kernel_packbits is '=' condition
    }
    segmentation_bitfield[idx] = bits;

}

void segmentation_grid_to_bitfield(
    const at::Tensor& segmentation_grid, 
    at::Tensor& segmentation_bitfield, 
    const uint32_t nonzero_elements,
    const float consensus_threshold
)
{
    static constexpr uint32_t N_THREAD = 256;
    
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    segmentation_grid.scalar_type(), "segmentation_grid_to_bitfield", ([&] {
        kernel_segmentation_grid_to_bitfield<<<div_round_up(nonzero_elements, N_THREAD), N_THREAD>>>(
            segmentation_grid.data_ptr<scalar_t>(), 
            segmentation_bitfield.data_ptr<uint8_t>(), 
            nonzero_elements, consensus_threshold
        );
    }));
}

// ============================================================================       
// Sparse variant of segmentation_grid_to_bitfield.
// Reads from the compact [n_active] grid and ORs bits into the dense bitfield.
// Caller must zero `bitfield` before invocation.
// ============================================================================
template <typename scalar_t>
__global__ void kernel_active_to_bitfield(
    const uint32_t n_active,
    const int32_t* __restrict__ active_idx,      // [n_active] Morton codes
    const scalar_t* __restrict__ active_values,  // [n_active] segmentation prob
    const float threshold,
    uint32_t* __restrict__ bitfield_words        // word-addressed view of uint8 bitfield
)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    if ((float)active_values[i] < threshold) return;
    const uint32_t v = (uint32_t)active_idx[i];
    atomicOr(&bitfield_words[v >> 5], 1u << (v & 31u));
}

void active_to_bitfield(                                        
    const at::Tensor& active_idx,        // int32 [n_active]
    const at::Tensor& active_values,     // float [n_active]
    const float threshold,
    at::Tensor& bitfield                 // uint8 [n_elements / 8] — caller must zero
)
{
    const uint32_t n_active = (uint32_t)active_idx.numel();     
    if (n_active == 0) return; 
    static constexpr uint32_t N_THREAD = 256;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
        active_values.scalar_type(), "active_to_bitfield", ([&] {
            kernel_active_to_bitfield<scalar_t><<<div_round_up(n_active, N_THREAD), N_THREAD>>>(
                n_active,
                active_idx.data_ptr<int32_t>(),                 
                active_values.data_ptr<scalar_t>(),
                threshold,                                      
                (uint32_t*)bitfield.data_ptr<uint8_t>()
            );       
        }));
}

uint8_t* get_segmentation_grid_bitfield_mip(uint8_t* segmentation_grid_bitfield, uint32_t mip, const uint32_t grid_size) {
	return segmentation_grid_bitfield + grid_mip_offset(mip, grid_size)/8;
}

__global__ void kernel_segmentation_bitfield_max_pool(
    const uint32_t n_elements,
    const uint32_t grid_size,
	const uint8_t* __restrict__ prev_level,
	uint8_t* __restrict__ next_level
) {
	const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n_elements) return;

	uint8_t bits = 0;

	#pragma unroll
	for (uint8_t j = 0; j < 8; ++j) {
		// If any bit is set in the previous level, set this
		// level's bit. (Max pooling.)
		bits |= prev_level[i*8+j] > 0 ? ((uint8_t)1 << j) : 0;
	}

	uint32_t x = __morton3D_invert(i>>0) + grid_size/8;
	uint32_t y = __morton3D_invert(i>>1) + grid_size/8;
	uint32_t z = __morton3D_invert(i>>2) + grid_size/8;

	next_level[__morton3D(x, y, z)] |= bits;
}


void segmentation_bitfield_max_pool(
    at::Tensor& segmentation_bitfield,
    const uint32_t nonzero_elements,
    const uint32_t grid_size,
    const uint32_t num_levels
)
{
    static constexpr uint32_t N_THREAD = 256;

    for(uint32_t i = 1; i < num_levels; i++) {
        kernel_segmentation_bitfield_max_pool<<<div_round_up(nonzero_elements, N_THREAD), N_THREAD>>>(
            nonzero_elements,
            grid_size, 
            get_segmentation_grid_bitfield_mip(segmentation_bitfield.data_ptr<uint8_t>(), i-1, grid_size),
            get_segmentation_grid_bitfield_mip(segmentation_bitfield.data_ptr<uint8_t>(), i, grid_size)
        );
    }
    
}

// ============================================================================
// GS Segmentation Kernel: kernel_mark_segmentation_grid_gs
// Marks the segmentation grid using SAM masks + 2DGS depth maps.
// Mirrors the NeRF kernel logic but simplified for GS:
//   - Single cascade (C=1), no mip levels
//   - Early density culling before morton decode
//   - simple_norm always true (COLMAP convention)
//   - No contraction (bounded scenes only)
//   - Camera matrices must be pre-shifted by -scene_center in Python
// ============================================================================
template <typename scalar_t>
__global__ void kernel_mark_segmentation_grid_gs(
    const uint32_t n_elements,                          // grid_size^3 (single cascade)
    const uint32_t n_active,                            //  number of active voxels
    const int32_t* __restrict__ active_idx,             // [n_active] Morton indices of active voxels
    const uint32_t n_masks,                             // Number of foreground SAM masks
    const uint32_t m_masks,                             // Number of background masks
    const uint32_t spp,                                 // Samples per pixel (always 1 for GS)
    const uint32_t bound,                               // Scene half-extent in voxel grid coords
    const uint32_t grid_size,                           // Grid resolution per axis (e.g. 256, 512)
    const scalar_t* __restrict__ masks,                 // [n_masks, H, W] SAM confidence scores
    const scalar_t* __restrict__ bg_masks,              // [m_masks, H, W] background masks
    const scalar_t* __restrict__ depths,                // [n_masks, H, W, depth_dim] 2DGS depth maps
    const int64_t* __restrict__ integral_num_samples,   // [n_masks, H+1, W+1]
    const double* __restrict__ integral_num_samples_sq, // [n_masks, H+1, W+1] float64
    const scalar_t* __restrict__ click_depths,          // [n_masks, 3] user clicks depth ranges, cam_distance
    const int depth_dim,                                // Channels per pixel in depth_map (4 for 2DGS)
    scalar_t* __restrict__ segmentation_grid_active,    // [n_active] (was [grid_size^3]) output segmentation votes
    const scalar_t* __restrict__ density_grid_active,   // [n_active] (was [grid_size^3]) from build_divas_gs_voxel_grid
    const scalar_t* __restrict__ scales,                // [n_masks] orbital radius per view
    const ivec2<int>* __restrict__ resolution,          // {W, H}
    const scalar_t* __restrict__ cams,                  // [n_masks + m_masks] * 12] c2w transposed (4x3 each)
    const float min_near,                               // Minimum near plane distance (0.01)
    const vec2<scalar_t>* __restrict__ focal_lengths,   // {fx, fy} in pixels 
    const vec2<scalar_t>* __restrict__ screen_centers,  // {0.5, 0.5} normalized
    uint32_t *num_voxels_set,                          // atomic counter of segmented voxels
    const float density_thresh,                        // Min density to consider a voxel (e.g 0.5)
    const float thin_structure_density_thresh,         // Higher threshold for thin structure path
    const float consensus_threshold,                   // Min vote ratio to mark voxel as segmented
    const float SEE_THROUGH_GAP,                       // multiples of cam_distance
    const float base_tolerance_multiplier,             //  Base depth tolerance in multiples of voxel_size  
    const float per_sample_bonus,                      //  Depth tolerance bonus per contributing sample
    const float max_bonus,                             //  Cap on the per-sample bonus
    const float percent_covered_threshold,             //  Min footprint coveragae for thin structures
    const float depth_range_factor,                    //  Tolerance factor for (depth_max - depth-min)
    const bool use_thin_dist_gate,                     // Distance check for voxel to enter thin-structure branch
    uint32_t* __restrict__ voxel_view_mask             // [n_active+1] per-voxel view bitmask
) 
{

    // ========================================================================
    // STEP 1: Thread-to-voxel mapping and bounds check
    // ========================================================================
    // Each CUDA thread handles one voxel. voxel_idx is the linear index into
    // the flat density_grid / segmentation_grid array.
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_active) return;
    uint32_t voxel_idx = (uint32_t)active_idx[idx];

    // ========================================================================
    // STEP 2: Morton decode _ grid coordinates _ world position
    // ========================================================================
    // GS uses a single cascade (C=1), so:
    //   - level = 0 always (no multi-resolution cascades)
    //   - pos_idx = voxel_idx (no offset from higher cascades)
    //   - cascade_bound = bound (full extent, NOT min(1, bound) like NeRF)
    //
    // In NeRF with cascade > 1, level 0 covers [-1,1], level 1 covers [-2,2], etc.
    // For GS with a single cascade, we need ALL voxels to cover [-bound, bound].
    uint32_t pos_idx = voxel_idx;

    // Invert the morton encoding to recover (x, y, z) grid coordinates.
    uint32_t x = __morton3D_invert(pos_idx >> 0);
    uint32_t y = __morton3D_invert(pos_idx >> 1);
    uint32_t z = __morton3D_invert(pos_idx >> 2);

    // For GS single cascade: cascade_bound = bound
    scalar_t cascade_bound = (scalar_t)bound;

    //Voxel side length in world units
    scalar_t voxel_size = cascade_bound * 2.0f / grid_size;

    // Map grid indices [0, grid_size-1] to world positions in [-bound, bound].
    // The +0.5f centers the position within the voxel (not at the corner).
    vec3<scalar_t> voxel_pos = vec3<scalar_t>{
        (((scalar_t)x + 0.5f) / grid_size * 2.0f - 1.0f) * cascade_bound,
        (((scalar_t)y + 0.5f) / grid_size * 2.0f - 1.0f) * cascade_bound,
        (((scalar_t)z + 0.5f) / grid_size * 2.0f - 1.0f) * cascade_bound
    };
    // IMPORTANT: voxel_pos is in the SHIFTED coordinate system where
    // origin = scene_center. The camera matrices passed to this kernel
    // must also be in this shifted system (done in Python by subtracting
    // scene_center from c2w[:3, 3] before the segmentation.py transpose).

    // ========================================================================
    // STEP 3: Multi-view consensus voting
    // ========================================================================
    // For each view, project the voxel to 2D, sample the SAM mask and depth,
    // and accumulate weighted votes if the voxel lies on the segmented surface.

    scalar_t weighted_votes = 0.0f;
    scalar_t total_weight = 0.0f;
    uint32_t n_mask_points = resolution[0].x * resolution[0].y;
    bool check_further;
    uint32_t view_mask = 0u; // bitmsak: bit s set if view s contributed a positive vote

    // --- Iterate through all foreground views ---
    for(int s = 0; s < n_masks; s++) {
        
        check_further = true; // Activate check for thin structures

        // ---- 4a: Load camera matrix for this view ----
        // The camera data is stored as transposed c2w: 4 rows _ 3 cols, 12 floats.
        // After segmentation.py:107 transpose of c2w[:3,:]:
        //   Row 0 = camera X axis in world (right)
        //   Row 1 = camera Y axis in world (up)
        //   Row 2 = camera Z axis in world (forward, +Z into scene for COLMAP)
        //   Row 3 = camera position in world (shifted by -scene_center)
        mat4x3 cam_matrix;
        for(uint32_t i=0; i < 12; i++){
            cam_matrix.m[i] = static_cast<float>(cams[s * 12 + i]);
        }

        // ---- 4b: Project voxel to 2D UV ----                                       
        // pos_to_uv() takes the c2w-transposed mat4x3 and performs:                  
        //   1. dir = voxel_pos - camera_pos  (world-space direction)                 
        //   2. cam_dir = R_c2w^T @ dir       (= R_w2c @ dir, camera-space direction) 
        //   3. Perspective divide by cam_dir.z                                       
        //   4. Scale by focal_length, add screen_center _ UV in [0,1]
        // simple_norm=true: COLMAP convention where +Z is forward, cam_dir.z > 0 in front.
        vec2<scalar_t> uv = pos_to_uv(voxel_pos, resolution[0], focal_lengths[0],
                                        cam_matrix, false, screen_centers[0], true); 
        
        if(uv.x >= 0.0f && uv.y >= 0.0f && uv.x < 1.0f && uv.y < 1.0f){
            uint32_t x_coord = static_cast<uint32_t>(resolution[0].x * uv.x);
            uint32_t y_coord = static_cast<uint32_t>(resolution[0].y * uv.y);
            uint32_t sample_idx = s * n_mask_points + y_coord * resolution[0].x + x_coord;


            // SAM confidence score at the pixel where the voxel projects
            scalar_t mask_val = masks[sample_idx];

            // ---- 4d: Compute voxel planar depth ----
            // For COLMAP (+Z forward), this is positive for voxels in front.
            scalar_t voxel_depth = compute_voxel_depth(voxel_pos, cam_matrix);
            voxel_depth = abs(voxel_depth);
            scalar_t click_depth_min = click_depths[s*3];
            scalar_t click_depth_max = click_depths[s*3 + 1];
            scalar_t cam_distance    = click_depths[s*3 + 2];
            bool voxel_in_band = (static_cast<float>(voxel_depth) >= static_cast<float>(click_depth_min)) && 
                                 (static_cast<float>(voxel_depth) <= static_cast<float>(click_depth_max));

            //============================================================           
            // HOISTED: Ray + depth reading + dist computation                        
            // Needed by BOTH the standard branch (mask_val>=0.5) and                 
            // the thin-structure dist gate. Computed once, used twice.
            // ============================================================
            // ---- Construct the camera ray through this pixel ----
            Ray ray = uv_to_ray(
                spp, uv, resolution[0], focal_lengths[0],
                cam_matrix, screen_centers[0], true, min_near
            );
            vec3<float> norm_d = normalize(ray.d);
            vec3<float> cam_fwd = cam_matrix[2];
            float cos_theta  = dot(cam_fwd, norm_d);
            cos_theta = fmaxf(cos_theta , 1e-6f);

            // Cast ray origin & direction to scalar_t for precision
            vec3<scalar_t> ray_o_s = float_to_scalar<scalar_t>(ray.o);
            vec3<scalar_t> norm_d_s = float_to_scalar<scalar_t>(norm_d);

            // ---- Project voxel center onto the ray ----
            vec3<scalar_t> vec_to_voxel = voxel_pos - ray_o_s;
            scalar_t closest_depth_on_ray = dot(vec_to_voxel, norm_d_s);

            // ---- Read depth range from 2DGS depth map ----
            //depths[pixel_idx_s] = [depth_min, depth_max, num_splats, depth_median] where depth_max is depth where cumulative weight ≥ threshold(0.75)
            uint32_t sample_idx_depth = sample_idx * (uint32_t)depth_dim;
            scalar_t depth_min = depths[sample_idx_depth];
            scalar_t depth_max = depths[sample_idx_depth + 1];
            scalar_t num_samples = depths[sample_idx_depth + 2];
            scalar_t depth_median = depths[sample_idx_depth + 3];

            // Ray-space depths (planar → ray conversion)                             
            scalar_t depth_min_ray = depth_min / cos_theta;                           
            scalar_t depth_median_ray = depth_median / cos_theta;                     
            scalar_t depth_max_ray = depth_max / cos_theta;

            // Simple (non-layered) dist: clamp to [depth_min, depth_median] on ray   
            scalar_t simple_upper = (depth_median_ray > 1e-5f) ? depth_median_ray : depth_max_ray;                               
            scalar_t simple_clamped = clamp(closest_depth_on_ray, depth_min_ray, simple_upper);                                  
            vec3<scalar_t> simple_closest_pt = ray_o_s + norm_d_s * simple_clamped;   
            scalar_t dist = distance(voxel_pos, simple_closest_pt);

            if(mask_val >= 0.5f)
            {
                // ---- PRE-COMPUTE: Footprint stats (needed by both CHECK 1 and CHECK 2) ----
                // Compute local mean and std dev of num_samples over the voxel footprint.
                // When num_samples exceeds μ+σ the pixel is anomalously layered (multiple depth layers). In that case depth_median is 
                // contaminated by behind-surface splats, so we gate against depth_min (front surface) instead.
                float local_mean_samples, local_std_samples;
                footprint_mean_std_num_samples(
                    voxel_pos, voxel_size, resolution[0], focal_lengths[0], cam_matrix, screen_centers[0], s, integral_num_samples, integral_num_samples_sq,
                    (float)num_samples, local_mean_samples, local_std_samples
                );
                float adaptive_threshold = local_mean_samples + local_std_samples;

                // Two independent signals that depth_median is NOT the visible surface:              
                //  (a) layered_pixel  — splat-count anomaly: abnormally many overlapping             
                //      splats at this pixel relative to the local footprint average.                 
                //  (b) see_through    — transmittance gap: the first surface (depth_min)             
                //      and the half-transmittance crossing (depth_median) are separated              
                //      . Captures fern/leaf/glass/translucent             
                //      configurations where a thin foreground sits in front of distant
                //      bulk material.        
                // Scale-invariant Depth Anchor: median depth far behind the centroid look-at
                // implies the ray pierced the target. SEE_THROUGH_GAP is now reinterpreted as
                // gamma in (depth_median > gamma * cam_distance). Default gamma = 1.5.

                //Choose depth reference: depth_min (front surface) for layered pixels, depth_median for normal pixels
                bool layered_pixel = ((float)num_samples > adaptive_threshold);
                bool depth_min_trusted = (depth_min > 1e-5f) && ((float)depth_min <= (float)depth_median);
            
            #if NO_DEPTH_VOTING
                if (true) {
            #else
                if(depth_min_trusted) {
            #endif
                    bool see_through = (depth_min > 1e-5f) && (depth_median > 1e-5f) && depth_min_trusted && (cam_distance > 1e-5f) && ((float)(depth_median) > SEE_THROUGH_GAP * (float)cam_distance);
                    
                    bool use_front_surface  = layered_pixel || see_through;

                    // ---- CHECK 1: Ray-segment distance ----

                    scalar_t upper_clamp, clamped_depth;
                    vec3<scalar_t> closest_pt_on_segment;
                    if(use_front_surface)
                    {
                        // For layered pixels the surface is modelled at depth_min, so the    
                        // "valid segment" on the ray collapses to that single depth.
                        upper_clamp = depth_min_ray;
                        clamped_depth = clamp(closest_depth_on_ray, depth_min_ray, upper_clamp);

                        // Compute the 3D point on the ray at clamped_depth,
                        // then measure Euclidean distance from voxel center to that point.
                        closest_pt_on_segment = ray_o_s + norm_d_s * clamped_depth;
                        dist = distance(voxel_pos, closest_pt_on_segment);
                    }
                    else
                    {
                        upper_clamp = simple_upper;
                        clamped_depth = simple_clamped;
                    }
                        

                    // Spatial tolerance: voxel_size scaled by depth gradient factor.
                    // get_depth_gradient_factor_depth_range() returns ~1.0 for flat depth
                    // regions and drops toward 0 at depth discontinuities (edges),
                    // tightening tolerance at object boundaries.
                    float depth_gradient_factor = get_depth_gradient_factor_depth_range(
                        x_coord, y_coord, s, depths, depth_dim, resolution[0]);
                    float spatial_tolerance = voxel_size * depth_gradient_factor;
                    float dist_tolerance = spatial_tolerance;// + depth_range_factor * (depth_median - depth_min);

                    // ---- CHECK 2: Footprint-adaptive depth tolerance + depth_min gate----
                    float excess = fmaxf((float)num_samples - local_mean_samples , 0.0f);
                    float tightening = 1.0f / (1.0f + per_sample_bonus * excess);
                    float depth_tolerance = base_tolerance_multiplier  * voxel_size * tightening;

                    
                    bool valid_depth;
                    if(use_front_surface){
                        valid_depth = (voxel_depth - depth_min) <= depth_tolerance;
                    }
                    else{
                        valid_depth = fabsf(voxel_depth - depth_median) <= depth_tolerance;
                    }
                #if NO_DEPTH_VOTING
                    if (true)
                    {
                #else
                    if (dist <= dist_tolerance  && valid_depth)
                    {
                #endif
                        // ---- Compute depth-based weight ----
                        // Voxels at the center of the [depth_min, depth_max] range
                        // get weight _ 1.0, voxels near the edges get lower weight.
                        // This Gaussian falloff prevents over-weighting surface boundaries.
                        scalar_t depth_range_center = (depth_min_ray + depth_max_ray) * 0.5f;
                        scalar_t depth_range_half_width = (depth_max_ray - depth_min_ray) * 0.5f;
                        depth_range_half_width = fmaxf(depth_range_half_width, 1e-5f);

                        scalar_t normalized_dist = fabsf(clamped_depth - depth_range_center) / depth_range_half_width;
                        scalar_t depth_weight = __expf(-0.8f * normalized_dist * normalized_dist);
                
                #if NO_DEPTH_VOTING
                        scalar_t weight = 1.0f;
                #else
                        scalar_t weight = depth_weight; //1.0f; //
                #endif
                        
                        // Accumulate weighted vote: SAM confidence _ combined weight
                        weighted_votes += mask_val * weight; //weighted_votes =  fmaxf(weighted_votes, mask_val);//  
                        total_weight += weight; //total_weight = 1.0f; //   
                        check_further = false;
                        view_mask |= (1u << s);
                    }
                }
            }

            // ---- 4g: Thin structure fallback ----
            // If the standard check failed but:
            //   - This is a close/zoomed-in view (scale < 0.8)
            //   - SAM has some confidence (mask_val > 0.1)
            //   - The voxel has high density (potential thin structure)
            // Then try the per-pixel footprint check: project all 8 corners
            // of the voxel, iterate every pixel in the bounding box, and
            // check what percentage have valid depth + SAM confidence.
            // This catches thin objects (wires, branches) that the single-ray
            // center check might miss because the voxel center doesn't
            // perfectly align with any single ray.
            
            // --- Asymmetric far-gate on voxel center pixel (rejects Condition B) ---            
            // NOTE: only rejects if voxel sits BEHIND the surface visible at center pixel.       
            // Voxels in front of a far background pixel (Condition A) are NOT rejected.
            bool behind_surface_gate_fail = false;

            // depth_median at the center pixel: the visible surface depth there
            const float behind_margin = 2.0f * (float)voxel_size;

            bool depth_min_trusted = (depth_min > 1e-5f) && ((float)depth_min <= (float)depth_median);

            bool see_through = depth_min_trusted && (depth_min > 1e-5f) && (depth_median > 1e-5f) && (cam_distance > 1e-5f) && ((float)(depth_median) > SEE_THROUGH_GAP * (float)cam_distance);
            float surface_ref = (!depth_min_trusted) ? (float)depth_median :(see_through ? (float)depth_min : (float)depth_median);


            if (surface_ref > 1e-5f && (float)voxel_depth > surface_ref + behind_margin)
            {
                behind_surface_gate_fail = true;
            }
            
        #if NO_DEPTH_VOTING
    	    behind_surface_gate_fail = false;   // depth-free ablation
        #endif 

            bool eligible_for_footprint = !behind_surface_gate_fail && ((mask_val > 0.1f) ||
                                          density_grid_active[idx] >= thin_structure_density_thresh);//density_grid[voxel_idx] >= thin_structure_density_thresh);

            

            if(check_further && eligible_for_footprint && density_grid_active[idx] >= thin_structure_density_thresh)//density_grid[voxel_idx] >= thin_structure_density_thresh)
            {
                // simple_norm=true for GS.
                scalar_t thin_mask_val = thin_structure_segmentation_grid_gs(voxel_idx,
                    voxel_size, voxel_pos, resolution[0], focal_lengths[0],
                    cam_matrix, screen_centers[0], true, s, masks, depths, depth_dim, base_tolerance_multiplier,
                    mask_val, per_sample_bonus, max_bonus, percent_covered_threshold, integral_num_samples, integral_num_samples_sq
                );
                
                if(thin_mask_val >= 0.6f)
                {
                    weighted_votes += thin_mask_val; //weighted_votes = fmaxf(weighted_votes, thin_mask_val); // 
                    total_weight += 1.0f; //total_weight   = 1.0f;// 
                    check_further = false;
                    view_mask |= (1u << s); 
                }
            }
        

            // ---- 4h: Negative evidence from low-confidence views ----              
            // If neither center check nor thin structure contributed a vote          
            // for this view (check_further is still true), AND the SAM mask          
            // confidence is low (< 0.5), this view actively disagrees with           
            // segmentation. Record the low mask_val as a vote so it dilutes          
            // the average from views that voted positively.   
            //                
            // This is critical for multi-view consistency: without it,               
            // a voxel that gets a high score from ONE view (due to                   
            // see-through depth ambiguity) can never be overruled by                 
            // other views where SAM correctly gives it a low score,                  
            // because those views simply contribute nothing.
        }

    }

    // ========================================================================       
    // STEP 4: Background mask cleanup
    // ========================================================================
    // If the voxel projects into a background region of ANY background mask,
    // clear it immediately. Background masks have value < 0.1 for background
    // and > 0.1 for foreground.

    for (int b = 0; b < m_masks; b++)
    {
        mat4x3 bg_cam_matrix;
        for (uint32_t i = 0; i < 12; ++i) {
            bg_cam_matrix.m[i] = static_cast<float>(cams[(n_masks + b) * 12 + i]);
        }

        vec2<scalar_t> uv = pos_to_uv(voxel_pos, resolution[0], focal_lengths[0],
                                        bg_cam_matrix, false, screen_centers[0], true);

        if (uv.x >= 0.0f && uv.y >= 0.0f && uv.x < 1.0f && uv.y < 1.0f)
        {
            uint32_t x_coord = static_cast<uint32_t>(resolution[0].x * uv.x);
            uint32_t y_coord = static_cast<uint32_t>(resolution[0].y * uv.y);
            uint32_t sample_idx = b * n_mask_points + y_coord * resolution[0].x + x_coord;

            if (bg_masks[sample_idx] < 0.1f)
            {
                segmentation_grid_active[idx] = 0.0f;//segmentation_grid[voxel_idx] = 0.0f;
                return;
            }
        }
    }

    // ========================================================================
    // STEP 5: Final consensus write
    // ========================================================================
    // Compute the average vote across all views that contributed.
    // If no view contributed (total_weight _ 0), mark as empty.

    if (total_weight > 1e-4f)
    {
        scalar_t val = weighted_votes / total_weight;
        segmentation_grid_active[idx] = val;//segmentation_grid[voxel_idx] = val;

        if (val >= consensus_threshold) {
            atomicAdd(num_voxels_set, 1);
            voxel_view_mask[idx] = view_mask;
        }
    }
    else
    {
        segmentation_grid_active[idx] = 0.0f;//segmentation_grid[voxel_idx] = 0.0f;
        voxel_view_mask[idx] = 0u;
    }
}

void mark_segmentation_grid_gs(
    const uint32_t n_elements,
    const uint32_t n_active,
    const at::Tensor& active_idx,
    const uint32_t n_masks,
    const uint32_t m_masks,
    const uint32_t spp,
    const uint32_t bound,
    const uint32_t grid_size,
    const at::Tensor& masks,
    const at::Tensor& bg_masks,
    const at::Tensor& depths,
    const at::Tensor& integral_num_samples,
    const at::Tensor& integral_num_samples_sq,
    const at::Tensor& click_depths,
    const int depth_dim,
    at::Tensor& segmentation_grid_active,
    const at::Tensor& density_grid_active,
    const at::Tensor& scales,
    const at::Tensor& resolution,
    const at::Tensor& cams,
    const float min_near,
    const at::Tensor& focal_lengths,
    const at::Tensor& screen_centers,
    at::Tensor& num_voxels_set,
    const float density_thresh,
    const float thin_structure_density_thresh,
    const float consensus_threshold,
    const float SEE_THROUGH_GAP,
    const float base_tolerance_multiplier,
    const float per_sample_bonus,
    const float max_bonus,
    const float percent_covered_threshold,
    const float depth_range_factor,
    const bool use_thin_dist_gate,
    at::Tensor& voxel_view_mask
)
{
    static constexpr uint32_t N_THREAD = 256;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    masks.scalar_type(), "mark_segmentation_grid_gs", ([&] {
        kernel_mark_segmentation_grid_gs<<<div_round_up(n_active, N_THREAD), N_THREAD>>>(
            n_elements, n_active, active_idx.data_ptr<int32_t>(),
            n_masks, m_masks, spp, bound, grid_size,
            masks.data_ptr<scalar_t>(),
            bg_masks.data_ptr<scalar_t>(),
            depths.data_ptr<scalar_t>(),
            integral_num_samples.data_ptr<int64_t>(),
            integral_num_samples_sq.data_ptr<double>(),
            click_depths.data_ptr<scalar_t>(),
            depth_dim,
            segmentation_grid_active.data_ptr<scalar_t>(),
            density_grid_active.data_ptr<scalar_t>(),
            scales.data_ptr<scalar_t>(),
            (const ivec2<int>*)resolution.data_ptr<int>(),
            cams.data_ptr<scalar_t>(),
            min_near,
            (const vec2<scalar_t>*)focal_lengths.data_ptr<scalar_t>(),
            (const vec2<scalar_t>*)screen_centers.data_ptr<scalar_t>(),
            (uint32_t*)num_voxels_set.data_ptr<int>(),
            density_thresh,
            thin_structure_density_thresh,
            consensus_threshold,
            SEE_THROUGH_GAP,
            base_tolerance_multiplier,
            per_sample_bonus,
            max_bonus,
            percent_covered_threshold,
            depth_range_factor,
            use_thin_dist_gate,
            (uint32_t*)voxel_view_mask.data_ptr<int>()
        );
    }));

    // 3. Synchronize the device to ensure the kernel has finished executing
    cudaDeviceSynchronize();
}

// ============================================================ 
// KERNEL 1: Preprocess — project each gaussian to screen for one view
// ============================================================

template <typename scalar_t>
__global__ void kernel_seg_preprocess_footprint_coverage_efficient(
    const uint32_t N,            // number of segmented gaussians
    const uint32_t view_idx,     // which view we're processing
    const scalar_t* __restrict__ positions,     // [N, 3] world coords
    const scalar_t* __restrict__ scales,        // [N, 2] surfel scales
    const scalar_t* __restrict__ quaternions,   // [N, 4] rotation quaternions
    const scalar_t* __restrict__ cams,          // [n_masks, 12] cam_matrices
    const ivec2<int>* __restrict__ resolution,  // (W, H)
    const vec2<scalar_t>* __restrict__ focal_lengths, 
    const vec2<scalar_t>* __restrict__ screen_centers,
    const uint32_t* __restrict__ voxel_view_mask,
    const int* __restrict__ voxel_indices,
    // outputs (per-gaussian, single view)
    SurfelProj* __restrict__ projections,       //[N]
    int* __restrict__ radii,                    // [N] bounding radius in pixels
    uint32_t* __restrict__ tiles_touched,      // [N] number of tiles overlapped
    const uint32_t n_tiles_x,
    const uint32_t n_tiles_y
)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    //Default: invisible
    radii[idx] = 0;
    tiles_touched[idx] = 0;

    // -- Check voxel_view_mask ---
    int voxel_idx = voxel_indices[idx];
    uint32_t allowed_views = voxel_view_mask[voxel_idx];
    if (!(allowed_views & (1u << view_idx))) return;
    
    int W = resolution[0].x;
    int H = resolution[0].y;
    float fx = (float)focal_lengths[0].x;
    float fy = (float)focal_lengths[0].y;
    float scx = (float)screen_centers[0].x;
    float scy = (float)screen_centers[0].y;

    // --- Load surfel data ---
    float3 pos = {(float)positions[idx*3], (float)positions[idx*3+1], (float)positions[idx*3+2]};
    float s0 = (float)scales[idx*2];
    float s1 = (float)scales[idx*2+1];
    float4 q = {(float)quaternions[idx*4], (float)quaternions[idx*4+1],
                (float)quaternions[idx*4+2], (float)quaternions[idx*4+3]};
    
    // Get tangent axes
    float3 t0_dir, t1_dir;
    quat_to_tangent_axes(q, t0_dir, t1_dir);
    float3 t0 = {s0*t0_dir.x, s0*t0_dir.y, s0*t0_dir.z};
    float3 t1 = {s1*t1_dir.x, s1*t1_dir.y, s1*t1_dir.z};

    // --- Build camera matrix for this view ---
    mat4x3 cam_matrix;
    #pragma unroll
    for(uint32_t i=0; i < 12; i++)
        cam_matrix.m[i] = (float)cams[view_idx * 12 + i];

    // -- Project center and tips using pos-to_uv logic ---
    // Inline the projection to avoid template issues
    auto project_point = [&](float3 p) -> float2{
        vec3<float> camera_pos = cam_matrix.get_translation();
        float3 dir = {p.x - camera_pos.x, p.y - camera_pos.y, p.z - camera_pos.z};
        vec3<float> cam_x = cam_matrix[0];
        vec3<float> cam_y = cam_matrix[1];
        vec3<float> cam_z = cam_matrix[2];
        
        float cam_dir_x = dir.x*cam_x.x + dir.y*cam_x.y + dir.z*cam_x.z;
        float cam_dir_y = dir.x*cam_y.x + dir.y*cam_y.y + dir.z*cam_y.z;
        float cam_dir_z = dir.x*cam_z.x + dir.y*cam_z.y + dir.z*cam_z.z;

        if(cam_dir_z <= 0) return {-1.0f, -1.0f};

        float proj_x = cam_dir_x / cam_dir_z;
        float proj_y = cam_dir_y / cam_dir_z;
        float u = proj_x * fx / W + scx;
        float v = proj_y * fy / H + scy;

        return {u, v};
    };

    float2 uv_c = project_point(pos);
    if (uv_c.x < 0) return; // behind camera

    float2 uv_t0p = project_point({pos.x + t0.x, pos.y + t0.y, pos.z + t0.z});
    float2 uv_t1p = project_point({pos.x + t1.x, pos.y + t1.y, pos.z + t1.z});
    float2 uv_t0n = project_point({pos.x - t0.x, pos.y - t0.y, pos.z - t0.z});
    float2 uv_t1n = project_point({pos.x - t1.x, pos.y - t1.y, pos.z - t1.z});

    //Any tip behind camera -> skip
    if (uv_t0p.x < 0 || uv_t1p.x < 0 || uv_t0n.x < 0 || uv_t1n.x < 0) return ;

    //Convert to pixel coords
    float cx = uv_c.x * W;
    float cy = uv_c.y * H;
    float ax0_x = uv_t0p.x * W - cx;
    float ax0_y = uv_t0p.y * H - cy;
    float ax1_x = uv_t1p.x * W - cx;
    float ax1_y = uv_t1p.y * H - cy;

    float det = ax0_x * ax1_y - ax0_y * ax1_x;
    if (fabsf(det) < 1e-6f) return; // edge-on

    
    // 1σ-tip bbox, the 3σ ellipse test
    // is still applied per-pixel inside the gather kernel, so the 1σ→3σ annulus
   // pixels are *not* visited and *not* counted in total_footprint — the same
   // (deliberate) bias that preserves thin/distal features (e.g. chair legs).

    float extent_x = fmaxf(fabsf(ax0_x), fabsf(ax1_x));
    float extent_y = fmaxf(fabsf(ax0_y) , fabsf(ax1_y));

    int start_x = max(0, (int)floorf(cx - extent_x));
    int end_x  = min(W - 1, (int)ceilf(cx + extent_x));
    int start_y = max(0, (int)floorf(cy - extent_y));
    int end_y = min(H - 1, (int)ceilf(cy + extent_y));

    if(start_x > end_x || start_y > end_y) return;

    //Store projetion data
    SurfelProj proj;
    proj.cx = cx;         proj.cy = cy;
    proj.ax0_x = ax0_x;   proj.ax0_y = ax0_y;
    proj.ax1_x = ax1_x;   proj.ax1_y = ax1_y;
    proj.inv_det = 1.0f / det;
    
    //Store extents data

    proj.start_x = (uint16_t)start_x; proj.end_x = (uint16_t)end_x;
    proj.start_y = (uint16_t)start_y; proj.end_y = (uint16_t)end_y;
    projections[idx] = proj;

    // Compute pixel radius for tile overlap
    int radius_px = max(end_x - start_x, end_y - start_y) / 2 + 1;
    radii[idx] = radius_px;

    //Compute tile range
    uint32_t tile_min_x = (uint32_t)(start_x / SEG_BLOCK_X);
    uint32_t tile_max_x = min(n_tiles_x - 1, (uint32_t)(end_x / SEG_BLOCK_X));
    uint32_t tile_min_y = (uint32_t)(start_y / SEG_BLOCK_Y);
    uint32_t tile_max_y = min(n_tiles_y - 1, (uint32_t)(end_y / SEG_BLOCK_Y));

    tiles_touched[idx] = (tile_max_x - tile_min_x + 1) * (tile_max_y - tile_min_y + 1);
}

// ============================================================ 
// KERNEL 2: Duplicate with keys — emit (tile_id, gaussian_idx) pairs
// ============================================================

__global__ void kernel_seg_duplicate_keys_footprint_coverage_efficient(
    const uint32_t N,
    const SurfelProj* __restrict__ projections,
    const int* __restrict__ radii,
    const uint32_t* __restrict__ point_offsets, //prefix sum of tiles_touched
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ values_unsorted,
    const uint32_t n_tiles_x,
    const uint32_t n_tiles_y,
    const int W, const int H
)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    if (radii[idx] <= 0) return;

    uint32_t off = (idx == 0) ? 0 : point_offsets[idx - 1]; //offset for non-overlapping starting index in the pre-allocated keys_unsorted memory buffer.
    const SurfelProj& p = projections[idx];

    // Recompute tile range from projection
    float extent_x = fmaxf(fabsf(p.ax0_x), fabsf(p.ax1_x));
    float extent_y = fmaxf(fabsf(p.ax0_y), fabsf(p.ax1_y));

    int start_x = max(0, (int)floorf(p.cx - extent_x));
    int end_x = min(W - 1, (int)ceilf(p.cx + extent_x));
    int start_y = max(0, (int)floorf(p.cy - extent_y));
    int end_y = min(H - 1, (int)ceilf(p.cy + extent_y));

    uint32_t tile_min_x = (uint32_t)(start_x / SEG_BLOCK_X);
    uint32_t tile_max_x = min(n_tiles_x - 1, (uint32_t)(end_x / SEG_BLOCK_X));
    uint32_t tile_min_y = (uint32_t)(start_y / SEG_BLOCK_Y);
    uint32_t tile_max_y = min(n_tiles_y - 1, (uint32_t)(end_y / SEG_BLOCK_Y));

    for(uint32_t y = tile_min_y; y <= tile_max_y; y++){
        for(uint32_t x = tile_min_x; x <= tile_max_x; x++){
            uint64_t key = (uint64_t)(y * n_tiles_x + x);
            key <<= 32; // tile_id in upper 32 bits (no depth sort needed)
            keys_unsorted[off] = key;
            values_unsorted[off] = idx;
            off++;
        }
    }
}

// ============================================================ 
// KERNEL 3: Identify tile ranges in sorted list
// ============================================================ 
__global__ void kernel_seg_identify_tile_ranges(
    const uint32_t L,
    const uint64_t* __restrict__ point_list_keys,
    uint2* __restrict__ ranges
)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t currtile = (uint32_t)(point_list_keys[idx] >> 32);
    if (idx == 0)
        ranges[currtile].x = 0;
    else {
        uint32_t prevtile = (uint32_t)(point_list_keys[idx - 1] >> 32);
        if(currtile != prevtile){
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1)
        ranges[currtile].y = L;
}

// ============================================================
// KERNEL 4 (alternate): Efficient pixel-centric coverage kernel
// ------------------------------------------------------------
// 1σ bbox iteration,3σ ellipse test, plain on-mask vs total counting) but uses the same
// pixel-centric tile-sorted dispatch as kernel_pixel_seg_gather:
//   - one batched shared-memory load per tile
//   - each pixel touched once
// Produces only the two atomics (total_footprint, mask_footprint)
// consumed by kernel_seg_per_view_reduce.
// ============================================================

template<typename scalar_t>
__global__ void __launch_bounds__(SEG_BLOCK_SIZE)
kernel_surfel_footprint_coverage_efficient(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const SurfelProj* __restrict__ projections,
    const scalar_t* __restrict__ masks,
    const int* __restrict__ global_indices,
    const int W, const int H,
    const float mask_threshold,
    const uint32_t n_tiles_x,
    uint32_t* __restrict__ total_footprint,
    uint32_t* __restrict__ mask_footprint
)
{
    auto block = cooperative_groups::this_thread_block();
    uint2 pix_min = {blockIdx.x * SEG_BLOCK_X, blockIdx.y * SEG_BLOCK_Y};
    uint2 pix     = {pix_min.x + threadIdx.x, pix_min.y + threadIdx.y};
    bool inside   = (pix.x < (uint32_t)W && pix.y < (uint32_t)H);

    uint2 range      = ranges[blockIdx.y * n_tiles_x + blockIdx.x];
    const int rounds = ((range.y - range.x + SEG_BLOCK_SIZE - 1) / SEG_BLOCK_SIZE);
    int       toDo   = range.y - range.x;

    __shared__ uint32_t   collected_id[SEG_BLOCK_SIZE];
    __shared__ uint32_t   collected_gid[SEG_BLOCK_SIZE];
    __shared__ SurfelProj collected_proj[SEG_BLOCK_SIZE];

    float mask_val = 0.0f;
    if (inside) mask_val = (float)masks[pix.y * W + pix.x];

    float pixf_x = (float)pix.x;
    float pixf_y = (float)pix.y;

    for (int i = 0; i < rounds; i++, toDo -= SEG_BLOCK_SIZE) {
        int progress = i * SEG_BLOCK_SIZE + block.thread_rank();
        if(range.x + progress < range.y){
            int idx = point_list[range.x + progress];
            collected_id[block.thread_rank()] = idx;
            collected_gid[block.thread_rank()]  = (uint32_t)global_indices[idx];
            collected_proj[block.thread_rank()] = projections[idx];
        }
        block.sync();

        int batch_size = min(SEG_BLOCK_SIZE, toDo);
        for (int j = 0; inside && j < batch_size; j++) {
            uint32_t gauss_idx = collected_id[j];
            const SurfelProj& sp = collected_proj[j];

            if (pix.x < sp.start_x || pix.x > sp.end_x || pix.y < sp.start_y || pix.y > sp.end_y) continue; // 1\sigma bounding box
            
            // Cramér: solve [dx, dy] = u*ax0 + v*ax1
            float dx = pixf_x - sp.cx;
            float dy = pixf_y - sp.cy;
            float u  = (dx * sp.ax1_y - dy * sp.ax1_x) * sp.inv_det;
            float v  = (sp.ax0_x * dy - sp.ax0_y * dx) * sp.inv_det;
            float r2 = u*u + v*v;


            if (r2 > 9.0f) continue;  //3\sigma ellipse cutoff (same as original)

            atomicAdd(&total_footprint[gauss_idx], 1u);
            if (mask_val >= mask_threshold)
                atomicAdd(&mask_footprint[gauss_idx], 1u);
        }
        block.sync();
    }
}

// ============================================================                       
// KERNEL 5: Per-view reduction — update running max coverage, reset counters         
// ============================================================

__global__ void kernel_seg_per_view_reduce(
    const uint32_t N,
    const uint32_t* __restrict__ total_footprint,
    const uint32_t* __restrict__ mask_footprint,
    float* __restrict__ max_coverage,              // [N] running max across views
    uint32_t* __restrict__ total_footprint_accum,  // [N] accumulated across views
    // reset these after reading
    uint32_t* __restrict__ total_fp_reset,
    uint32_t* __restrict__ mask_fp_reset
)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    uint32_t total = total_footprint[idx];
    uint32_t on_mask = mask_footprint[idx];

    if(total > 0){
        float coverage = (float)on_mask / (float)total;
        if(coverage > max_coverage[idx])
            max_coverage[idx] = coverage;
        total_footprint_accum[idx] += total;
    }

    // Reset for next view
    total_fp_reset[idx] = 0;
    mask_fp_reset[idx] = 0;
}

// ============================================================                       
// HOST FUNCTION: Orchestrates the full tile-sorted gathering pipeline                
// ============================================================

void surfel_footprint_coverage_gather(
    const uint32_t n_segmented,
    const uint32_t n_masks,
    const at::Tensor& positions,
    const at::Tensor& scales,
    const at::Tensor& quaternions,
    const at::Tensor& masks,
    const at::Tensor& depths,          // unused in gather approach but kept for API compat
    const int depth_dim,               // unused
    const at::Tensor& depth_min,
    const at::Tensor& depth_median,
    const float max_axis_align,
    const at::Tensor& cams,
    const at::Tensor& resolution,
    const at::Tensor& focal_lengths,
    const at::Tensor& screen_centers,
    const float mask_threshold,
    at::Tensor& coverage_scores,       // [N_seg] output
    at::Tensor& max_seg_radius_sq,    // [N_seg] output: max r2 on mask (in sigma-space)
    at::Tensor& gaussians_view_2,    //  [N_seg] total pixels processed
    at::Tensor& surfel_extents,
    const at::Tensor& global_indices,
    const at::Tensor& voxel_view_mask,
    const at::Tensor& voxel_indices
)
{
    static constexpr uint32_t N_THREAD = 256;

    //Get resolution
    int W = resolution[0].item<int>();
    int H = resolution[1].item<int>();
    uint32_t n_tiles_x = (W + SEG_BLOCK_X - 1) / SEG_BLOCK_X;
    uint32_t n_tiles_y = (H + SEG_BLOCK_Y - 1) / SEG_BLOCK_Y;
    uint32_t n_tiles = n_tiles_x * n_tiles_y;
    uint32_t n_mask_pixels = W * H;

    auto opts_f = at::TensorOptions().dtype(at::kFloat).device(positions.device());
    auto opts_u32 = at::TensorOptions().dtype(at::kInt).device(positions.device());

    // --- Allocate persistent buffers (across views) ---
    at::Tensor max_coverage = at::zeros({(long)n_segmented}, opts_f);
    at::Tensor total_fp_accum = at::zeros({(long)n_segmented}, opts_u32);

    // --- Allocate per-view buffers ---
    // --- Per-view scratch ---
    static_assert(sizeof(SurfelProj) == 36, "...");
    at::Tensor proj_buf = at::zeros({(long)n_segmented, 9}, opts_f);   // SurfelProj = 7 floats + 4 2bytes ints i.e 9 floats
    at::Tensor radii_buf = at::zeros({(long)n_segmented}, opts_u32);
    at::Tensor tiles_touched_buf = at::zeros({(long)n_segmented}, opts_u32);
    at::Tensor total_footprint = at::zeros({(long)n_segmented}, opts_u32);
    at::Tensor mask_footprint = at::zeros({(long)n_segmented}, opts_u32);

    // CUB temp storage (compute size once)
    size_t cub_scan_size = 0;
    cub::DeviceScan::InclusiveSum(
        nullptr, cub_scan_size,
        (uint32_t*)tiles_touched_buf.data_ptr<int>(),
        (uint32_t*)tiles_touched_buf.data_ptr<int>(),        //in-place is fine for size query
        n_segmented
    );
    at::Tensor cub_scan_temp = at::empty({(long)cub_scan_size}, at::TensorOptions().dtype(at::kByte).device(positions.device()));

    //Prefix sum output
    at::Tensor point_offsets = at::zeros({(long)n_segmented}, opts_u32);

    // --- Process each view ---
    for(uint32_t v = 0; v < n_masks; v++){
        // Reset per-view buffers
        radii_buf.zero_();
        tiles_touched_buf.zero_();
        total_footprint.zero_();
        mask_footprint.zero_();

        // ---- STEP 1: Preprocess ----
        AT_DISPATCH_FLOATING_TYPES_AND_HALF(                                          
            masks.scalar_type(), "seg_preprocess", ([&] {                             
            kernel_seg_preprocess_footprint_coverage_efficient<<<div_round_up(n_segmented, N_THREAD), N_THREAD>>>( 
                n_segmented, v,            
                positions.data_ptr<scalar_t>(),                                       
                scales.data_ptr<scalar_t>(),                                          
                quaternions.data_ptr<scalar_t>(),                                     
                cams.data_ptr<scalar_t>(), 
                (const ivec2<int>*)resolution.data_ptr<int>(),                        
                (const vec2<scalar_t>*)focal_lengths.data_ptr<scalar_t>(),            
                (const vec2<scalar_t>*)screen_centers.data_ptr<scalar_t>(),           
                (const uint32_t*)voxel_view_mask.data_ptr<int>(),                     
                voxel_indices.data_ptr<int>(),                                        
                (SurfelProj*)proj_buf.data_ptr<float>(),                              
                radii_buf.data_ptr<int>(), 
                (uint32_t*)tiles_touched_buf.data_ptr<int>(),                         
                n_tiles_x, n_tiles_y       
            );                             
        }));                               
        cudaDeviceSynchronize();
        // ---- STEP 2: Prefix sum on tiles_touched ----
        cub::DeviceScan::InclusiveSum(
            cub_scan_temp.data_ptr(),
            cub_scan_size,
            (uint32_t*)tiles_touched_buf.data_ptr<int>(),
            (uint32_t*)point_offsets.data_ptr<int>(),
            n_segmented
        );
        cudaDeviceSynchronize();

        // Get total number of tile-gaussian pairs
        int num_rendered = 0;
        cudaMemcpy(&num_rendered,
                (uint32_t*)point_offsets.data_ptr<int>() + n_segmented - 1,
                sizeof(int), cudaMemcpyDeviceToHost);
        
        if(num_rendered == 0) continue;  // no visible gaussians in this view

        // ---- STEP 3: Allocate binning buffers and duplicate keys ----
        at::Tensor keys_unsorted = at::zeros({(long)num_rendered},
            at::TensorOptions().dtype(at::kLong).device(positions.device()));
        at::Tensor values_unsorted = at::zeros({(long)num_rendered}, opts_u32);
        at::Tensor keys_sorted = at::zeros({(long)num_rendered},
            at::TensorOptions().dtype(at::kLong).device(positions.device()));
        at::Tensor values_sorted = at::zeros({(long)num_rendered}, opts_u32);

        kernel_seg_duplicate_keys_footprint_coverage_efficient<<<div_round_up(n_segmented, N_THREAD), N_THREAD>>>(
            n_segmented,
            (const SurfelProj*)proj_buf.data_ptr<float>(),
            radii_buf.data_ptr<int>(),
            (const uint32_t*)point_offsets.data_ptr<int>(),
            (uint64_t*)keys_unsorted.data_ptr<int64_t>(),
            (uint32_t*)values_unsorted.data_ptr<int>(),
            n_tiles_x, n_tiles_y,
            W, H
        );
        cudaDeviceSynchronize();

        // ---- STEP 4: Radix sort by tile key ----
        // Compute number of bits needed for tile IDs
        int bit = 0;
        uint32_t n_t = n_tiles;
        while(n_t > 0) {bit++; n_t >>= 1;}

        size_t cub_sort_size = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, cub_sort_size,
            (uint64_t*)keys_unsorted.data_ptr<int64_t>(),
            (uint64_t*)keys_sorted.data_ptr<int64_t>(),
            (uint32_t*)values_unsorted.data_ptr<int>(),
            (uint32_t*)values_sorted.data_ptr<int>(),
            num_rendered, 0, 32 + bit
        );

        at::Tensor cub_sort_temp = at::empty({(long)cub_sort_size},
            at::TensorOptions().dtype(at::kByte).device(positions.device()));

        cub::DeviceRadixSort::SortPairs(
            cub_sort_temp.data_ptr(), cub_sort_size,
            (uint64_t*)keys_unsorted.data_ptr<int64_t>(),
            (uint64_t*)keys_sorted.data_ptr<int64_t>(),
            (uint32_t*)values_unsorted.data_ptr<int>(),
            (uint32_t*)values_sorted.data_ptr<int>(),
            num_rendered, 0, 32 + bit
        );
        cudaDeviceSynchronize();

        // ---- STEP 5: Identify tile ranges ---- 
        at::Tensor ranges_buf = at::zeros({(long)n_tiles, 2}, opts_u32);

        if(num_rendered > 0){
            kernel_seg_identify_tile_ranges<<<div_round_up((uint32_t)num_rendered, N_THREAD), N_THREAD>>>(
                (uint32_t)num_rendered,
                (const uint64_t*)keys_sorted.data_ptr<int64_t>(),
                (uint2*)ranges_buf.data_ptr<int>()
            );
        }
        cudaDeviceSynchronize();

        // ---- STEP 6: Pixel gathering kernel ----
        // ---- Build mat4x3 + intrinsics for this view (host-side) ----
        dim3 tile_grid(n_tiles_x, n_tiles_y, 1);
        dim3 block(SEG_BLOCK_X, SEG_BLOCK_Y, 1);

        AT_DISPATCH_FLOATING_TYPES_AND_HALF(masks.scalar_type(), "seg_cov_efficient", ([&] {                                     
            kernel_surfel_footprint_coverage_efficient<<<tile_grid, block>>>(
                (const uint2*)ranges_buf.data_ptr<int>(),
                (const uint32_t*)values_sorted.data_ptr<int>(),
                (const SurfelProj*)proj_buf.data_ptr<float>(),
                masks.data_ptr<scalar_t>() + v * n_mask_pixels,
                global_indices.data_ptr<int>(),
                W, H,
                mask_threshold,
                n_tiles_x,
                (uint32_t*)total_footprint.data_ptr<int>(),
                (uint32_t*)mask_footprint .data_ptr<int>());
        }));                               
        cudaDeviceSynchronize();

        // ---- STEP 7: Per-view reduction ----
        kernel_seg_per_view_reduce<<<div_round_up(n_segmented, N_THREAD), N_THREAD>>>(
            n_segmented,
            (const uint32_t*)total_footprint.data_ptr<int>(),
            (const uint32_t*)mask_footprint.data_ptr<int>(),
            max_coverage.data_ptr<float>(),
            (uint32_t*)total_fp_accum.data_ptr<int>(),
            (uint32_t*)total_footprint.data_ptr<int>(),
            (uint32_t*)mask_footprint.data_ptr<int>()
        );
        cudaDeviceSynchronize();
    }

    // --- Copy results to output ---
    coverage_scores.copy_(max_coverage);
    gaussians_view_2.copy_(total_fp_accum);
}