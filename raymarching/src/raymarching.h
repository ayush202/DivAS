#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/torch.h>

// Define a simple vec3 struct for CUDA
template <typename T>
struct vec3 {
    T x, y, z;
    __host__ __device__ vec3(T x = 0, T y = 0, T z = 0) : x(x), y(y), z(z) {}

    __host__ __device__ vec3<T> operator-(const vec3<T>& other) const {
        return vec3<T>(x - other.x, y - other.y, z - other.z);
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

static constexpr float NERF_SCALE = 0.33f;

enum class RenderMode : int {
    RGB,
    DEPTH,
    DENSITY,
    SEGMENT,
    BINARY_MASK,
    OVERLAY_MASK
};


void near_far_from_aabb(const at::Tensor rays_o, const at::Tensor rays_d, const at::Tensor aabb, const uint32_t N, const float min_near, at::Tensor nears, at::Tensor fars, const bool contract);
void sph_from_ray(const at::Tensor rays_o, const at::Tensor rays_d, const float radius, const uint32_t N, at::Tensor coords);
void morton3D(const at::Tensor coords, const uint32_t N, at::Tensor indices);
void morton3D_invert(const at::Tensor indices, const uint32_t N, at::Tensor coords);
void packbits(const at::Tensor grid, const uint32_t N, const float density_thresh, at::Tensor bitfield);

void march_rays_train(const at::Tensor rays_o, const at::Tensor rays_d, const at::Tensor grid, const float bound, const float dt_gamma, const uint32_t max_steps, const uint32_t N, const uint32_t C, const uint32_t H, const uint32_t M, const at::Tensor nears, const at::Tensor fars, at::Tensor xyzs, at::Tensor dirs, at::Tensor deltas, at::Tensor rays, at::Tensor counter, at::Tensor noises);
void composite_rays_train_forward(const at::Tensor& sigmas, const at::Tensor& rgbs, const at::Tensor& deltas, const at::Tensor& rays, const uint32_t M, const uint32_t N, const float T_thresh, at::Tensor& weights_sum, at::Tensor& depth, at::Tensor& image);
void composite_rays_train_backward(const at::Tensor& grad_weights_sum, 
    const at::Tensor& grad_image,
    const at::Tensor& sigmas, 
    const at::Tensor& rgbs, 
    const at::Tensor& deltas, 
    const at::Tensor& rays, 
    const at::Tensor& weights_sum, 
    const at::Tensor& image,
    const uint32_t M, const uint32_t N, const float T_thresh, const float D, 
    at::Tensor& grad_sigmas, at::Tensor& grad_rgbs);

void march_rays(const uint32_t n_alive, const uint32_t n_step, const at::Tensor rays_alive, const at::Tensor rays_t, const at::Tensor rays_o, const at::Tensor rays_d, const float bound, const float dt_gamma, const uint32_t max_steps, const uint32_t C, const uint32_t H, const at::Tensor grid, const at::Tensor nears, const at::Tensor fars, at::Tensor xyzs, at::Tensor dirs, at::Tensor deltas, at::Tensor noises);
void composite_rays(const uint32_t n_alive, const uint32_t n_step, const float T_thresh, const uint32_t grid_size, at::Tensor& rays_alive, 
    at::Tensor& rays_t, at::Tensor& sigmas, at::Tensor& rgbs, at::Tensor& deltas, at::Tensor& weights_sum, 
    at::Tensor& depth, at::Tensor& image, at::Tensor& depth_range_max, const int depth_dim, at::Tensor& binary_mask, at::Tensor& density, const int render_mode, 
    const at::Tensor& cam_fwd, const at::Tensor& rays_o, const at::Tensor& rays_d, 
    const bool render_segment, const uint32_t C, const uint32_t bound, const float render_alpha, const int debug_x, const int debug_y, 
    const float density_scale, const float cumulative_weight, const at::Tensor& segmentation_bitfield,
//Debug params
    const at::Tensor& resolution, const at::Tensor& focal_lengths, const at::Tensor& cams, const at::Tensor& screen_centers);

void is_voxel_segmented_batch(const uint32_t n_elements, const at::Tensor& xyzs , const at::Tensor& segmentation_bitfield, const int C, const int bound, const uint32_t grid_size, 
     at::Tensor& is_segmented_mask, at::Tensor& voxel_indices
);
void get_voxel_indices_batch(const uint32_t n_elements, const at::Tensor& xyzs, const int C, const int bound, const uint32_t grid_size, at::Tensor& voxel_indices,
at::Tensor& voxel_pos);
void get_mip_from_pos_batch(const uint32_t n_elements, const at::Tensor& xyzs, const uint32_t C,  at::Tensor& mips);
void get_morton_indices_batch(const uint32_t n_elements, const at::Tensor& xyzs, const at::Tensor& mips, const uint32_t C, const int bound, const uint32_t grid_size, at::Tensor& grid_indices);