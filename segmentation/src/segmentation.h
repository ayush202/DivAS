#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/torch.h>

#define SEG_BLOCK_X 16
#define SEG_BLOCK_Y 16
#define SEG_BLOCK_SIZE (SEG_BLOCK_X * SEG_BLOCK_Y)

static constexpr float NERF_SCALE = 0.33f;

enum class RenderMode : int {
    RGB,
    DEPTH
};

// --- Sampling-theory thresholds (Wilson 1927 / Agresti-Coull 1998) --- 
const int N_ABS_FLOOR = 25;  // Wilson 95% CI ME <= 0.2 at p=0.5
const float RHO_OCC = 0.10f; // min sampling fraction of bbox for stable ratio
const float RHO_KNN = 0.05f; // min 3D-near fraction for distance gate quorum
const int K_KNN_FLOOR = 3;

// Define a simple vec3 struct for CUDA
template <typename T>
struct vec3 {
    T x, y, z;
    __host__ __device__ vec3(T x = 0, T y = 0, T z = 0) : x(x), y(y), z(z) {}

    __host__ __device__ vec3<T> operator-(const vec3<T>& other) const {
        return vec3<T>(x - other.x, y - other.y, z - other.z);
    }
    __host__ __device__ vec3<T> operator+(const vec3<T>& other) const {
        return vec3<T>(x + other.x, y + other.y, z + other.z);
    }

    __host__ __device__ vec3<T> operator*(const vec3<T>& other) const {
        return vec3<T>(x * other.x, y * other.y, z * other.z);
    }

    __host__ __device__ vec3<T> operator*(const T other) const {
        return vec3<T>(x * other, y * other, z * other);
    }

};

template <typename T>
struct vec2 {
    T x, y;
    __host__ __device__ vec2(T x = 0, T y = 0) : x(x), y(y) {}
};

template<typename T>
struct ivec2 {
    T x, y;
    __device__ ivec2(T x = 0, T y = 0) : x(x), y(y) {}
};

// Matrix structure for camera matrices (4x3)
struct mat4x3 {
    float m[12]; // 4 rows, 3 columns

    __device__ vec3<float> operator[](int row) const {
        if (row < 0 || row >= 4) {
            printf("\nRow index out of range returning default 0\n");
            return vec3<float>(0.0f, 0.0f, 0.0f);
        }
        return vec3<float>(m[row * 3], m[row * 3 + 1], m[row * 3 + 2]);
    }
    // Accesses j-th COLUMN of the 3x3 rotation part of the matrix.
    __device__ vec3<float> get_col(int col) const {
        if (col < 0 || col >= 3) {
            // Safety check
            return vec3<float>(0.0f, 0.0f, 0.0f);
        }
        // For a row-major matrix, the elements of column `j` are at indices `j`, `j+3`, `j+6`
        return vec3<float>(m[col], m[col + 3], m[col + 6]);
    }

    __device__ vec3<float> get_translation() const{
        return vec3<float>(m[9], m[10], m[11]);
    }
};

//Ray structure
struct Ray {
    vec3<float> o; // origin
    vec3<float> d; // direction

    __device__ Ray(const vec3<float>& origin, const vec3<float>& direction) : o(origin), d(direction) {}

    __device__ vec3<float> at(float t) const {
        return vec3<float>(o.x + t * d.x, o.y + t * d.y, o.z + t * d.z);
    }
};  

// ---- Struct: Precomputed per-gaussian projection data for one view ----
struct SurfelProj{
    float cx, cy;       // projected center in pixels
    float ax0_x, ax0_y; // screen-space semi-axis 0
    float ax1_x, ax1_y; // screen-space semi-axis 1
    float inv_det;      // 1/det of [axis0 | axis1]
    uint16_t start_x, end_x, start_y, end_y;

};
// Per-surfel world-space basis (filled once, used in pixel gather for depth-unproject)
struct SurfelGeo{
    float cx, cy, cz;       // surfel center in world
    float t0x, t0y, t0z;    // unit tangent axis 0 (world)
    float t1x, t1y, t1z;    // unit tangent axis 1 (world)
    float sigma_u, sigma_v; // sigmas along t0, t1
};

// Default abstention threshold: angle(ray, normal) > 60° → cos < 0.5
static constexpr float MIN_COS_GRAZE_DEFAULT = 0.5f;


void mark_segmentation_grid_multi_scale(
    const uint32_t n_elements,
    const uint32_t n_masks, 
    const uint32_t  spp, 
    const uint32_t bound,
    const uint32_t grid_size,
    const at::Tensor& masks, 
    const at::Tensor& depths, 
    at::Tensor& segmentation_grid, 
    const at::Tensor& density_grid,
    const at::Tensor& scales, 
    const at::Tensor& resolution, 
    const at::Tensor& cams, 
    const float min_near, 
    const at::Tensor& focal_lengths, 
    const at::Tensor& screen_centers, 
    const int debug_x,
    const int debug_y,
    at::Tensor& num_voxels_set, 
    at::Tensor& max_dist_found,
    const float density_thresh,
    const float threshold_distance, const float consensus_threshold);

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
    const int debug_x,
    const int debug_y,
    at::Tensor& num_voxels_set, 
    at::Tensor& max_dist_found,
    const float density_thresh,
    const float thin_structure_density_thresh,
    const float consensus_threshold,
    const float base_tolerance_multiplier, const float per_sample_bonus, const float max_bonus,
    const float percent_covered_threshold,
    const float depth_range_factor);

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
    const int debug_x,                                                                                                           
    const int debug_y,                                                                                                           
    at::Tensor& num_voxels_set,
    at::Tensor& max_dist_found,
    const float density_thresh,
    const float thin_structure_density_thresh,
    const float consensus_threshold,
    const float SEE_THROUGH_GAP,
    const float base_tolerance_multiplier, const float per_sample_bonus, const float max_bonus,
    const float percent_covered_threshold,
    const float depth_range_factor,
    const bool use_thin_dist_gate,
    at::Tensor& voxel_view_mask);

void segmentation_grid_to_bitfield(
    const at::Tensor& segmentation_grid,
    at::Tensor& segmentation_bitfield,
    const uint32_t nonzero_elements,
    const float consensus_threshold);

void active_to_bitfield(                                        
    const at::Tensor& active_idx,
    const at::Tensor& active_values,
    const float threshold,
    at::Tensor& bitfield
);

void segmentation_bitfield_max_pool(
    at::Tensor& segmentation_bitfield,
    const uint32_t nonzero_elements,
    const uint32_t grid_size,
    const uint32_t num_levels
);

void sync_bitfields(
    const at::Tensor& segmentation_bitfield,
    at::Tensor& density_bitfield,
    const uint32_t n_elements
);

void surfel_footprint_coverage(
    const uint32_t n_segmented,
    const uint32_t n_masks,
    const at::Tensor& positions,
    const at::Tensor& scales,
    const at::Tensor& quaternions,
    const at::Tensor& masks,
    const at::Tensor& depths,
    const int depth_dim,
    const at::Tensor& cams,
    const at::Tensor& resolution,
    const at::Tensor& focal_lengths,
    const at::Tensor& screen_centers,
    const float mask_threshold,
    at::Tensor& coverage_scores,
    at::Tensor& gaussians_view_2,
    const at::Tensor& global_indices,
    const at::Tensor& voxel_view_mask,
    const at::Tensor& voxel_indices 
);

void surfel_footprint_coverage_gather(
    const uint32_t n_segmented,
    const uint32_t n_masks,
    const at::Tensor& positions,
    const at::Tensor& scales,
    const at::Tensor& quaternions,
    const at::Tensor& masks,
    const at::Tensor& depths,
    const int depth_dim,
    const at::Tensor& depth_min,
    const at::Tensor& depth_median,
    const float max_axis_align,
    const at::Tensor& cams,
    const at::Tensor& resolution,
    const at::Tensor& focal_lengths,
    const at::Tensor& screen_centers,
    const float mask_threshold,
    at::Tensor& coverage_scores,
    at::Tensor& max_seg_radius_sq,
    at::Tensor& gaussians_view_2,
    at::Tensor& surfel_extents,
    const at::Tensor& global_indices,
    const at::Tensor& voxel_view_mask,
    const at::Tensor& voxel_indices
);

void build_background_candidates(                                                                                                
    const uint32_t n_elements,                // grid_size^3                                                                     
    const uint32_t n_masks,                   // number of foreground views                                                      
    const uint32_t bound,                     // scene half-extent                                                               
    const uint32_t grid_size,                 // e.g. 1024                                                                       
    const at::Tensor& density_grid,           // [n_elements] float                                                              
    const at::Tensor& segmentation_grid,      // [n_elements] float (from mark kernel)                                           
    const at::Tensor& normalized_depth,       // [n_masks, H, W] float, from helper.py:258                                       
    const at::Tensor& cams,                   // [n_masks, 4, 3] float (c2w transposed, pre-shifted)                             
    const at::Tensor& resolution,             // [1, 2] int32  {W, H}                                                            
    const at::Tensor& focal_lengths,          // [1, 2] float  {fx, fy}                                                          
    const at::Tensor& screen_centers,         // [1, 2] float  {0.5, 0.5}                                                        
    const float density_thresh,               // same as mark kernel
    const float consensus_threshold,                                                             
    const float nd_low,                       // 0.0                                                                             
    const float nd_high,                      // 0.2           
    at::Tensor& cand_voxel_idx,               // [capacity] int32, preallocated                                                  
    at::Tensor& cand_view_mask,               // [capacity] int32 (reinterpret as uint32)                                        
    at::Tensor& cand_counter              // [1] int32, zero-initialized
);

void add_background_splats(
    const uint32_t n_splats,
    const uint32_t n_elements,
    const uint32_t bound,
    const uint32_t grid_size,
    const at::Tensor& positions,
    const at::Tensor& scales,
    const at::Tensor& quaternions,
    const at::Tensor& voxel_indices,
    const at::Tensor& cand_voxel_idx,
    const at::Tensor& seg_bitfield,
    const float voxel_size,
    const at::Tensor& global_indices,
    at::Tensor& out_splat_mask,
    at::Tensor& cand_bf_scratch
);
