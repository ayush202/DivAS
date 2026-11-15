#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include <cstdio>
#include <stdint.h>
#include <stdexcept>
#include <limits>
#include<raymarching.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be a contiguous tensor")
#define CHECK_IS_INT(x) TORCH_CHECK(x.scalar_type() == at::ScalarType::Int, #x " must be an int tensor")
#define CHECK_IS_FLOATING(x) TORCH_CHECK(x.scalar_type() == at::ScalarType::Float || x.scalar_type() == at::ScalarType::Half || x.scalar_type() == at::ScalarType::Double, #x " must be a floating tensor")


inline constexpr __device__ float SQRT3() { return 1.7320508075688772f; }
inline constexpr __device__ float RSQRT3() { return 0.5773502691896258f; }
inline constexpr __device__ float PI() { return 3.141592653589793f; }
inline constexpr __device__ float RPI() { return 0.3183098861837907f; }

//inline constexpr __device__ uint32_t NERF_GRIDSIZE() { return 128; }
//inline  __device__ uint32_t NERF_GRIDSIZE() { return nerf_grid_size; }
//inline __device__ uint32_t NERF_GRID_N_CELLS() { return NERF_GRIDSIZE() * NERF_GRIDSIZE() * NERF_GRIDSIZE(); }

inline __device__ uint32_t NERF_GRID_N_CELLS(uint32_t size) { return size * size * size; }

inline __device__ uint32_t grid_mip_offset(uint32_t mip, uint32_t grid_size) {
	return NERF_GRID_N_CELLS(grid_size) * mip;
}


template <typename T>
inline __host__ __device__ T div_round_up(T val, T divisor) {
    return (val + divisor - 1) / divisor;
}

inline __host__ __device__ float signf(const float x) {
    return copysignf(1.0, x);
}

inline __host__ __device__ float clamp(const float x, const float min, const float max) {
    return fminf(max, fmaxf(min, x));
}

inline __host__ __device__ void swapf(float& a, float& b) {
    float c = a; a = b; b = c;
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

inline __device__ vec3<float> normalize(const vec3<float>& v) {
    float len = sqrtf(dot(v, v));
    if (len == 0) return vec3<float>(0, 0, 0); // Avoid division by zero
    return vec3<float>{v.x / len, v.y / len, v.z / len};
}

inline __device__ int mip_from_pos(const float x, const float y, const float z, const float max_cascade) {
    const float mx = fmaxf(fabsf(x), fmaxf(fabs(y), fabs(z)));
    int exponent;
    frexpf(mx, &exponent); // [0, 0.5) --> -1, [0.5, 1) --> 0, [1, 2) --> 1, [2, 4) --> 2, ...
    return fminf(max_cascade - 1, fmaxf(0, exponent));
}

inline __device__ int mip_from_dt(const float dt, const float H, const float max_cascade) {
    const float mx = dt * H * 0.5;
    int exponent;
    frexpf(mx, &exponent);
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

inline __device__ uint32_t cascaded_grid_idx_at(const vec3<float> pos, const uint32_t mip, const uint32_t bound, const uint32_t grid_size1)
{
    const float mip_bound = fminf(scalbnf(1.0f, mip), bound);
    const float mip_rbound = 1.0f / mip_bound;
    const int grid_size = (int)grid_size1;

    // Convert to grid coordinates
    const int nx = clamp(0.5f * (pos.x * mip_rbound + 1) * grid_size, 0.0f,  grid_size - 1);
    const int ny = clamp(0.5f * (pos.y * mip_rbound + 1) * grid_size, 0.0f,  grid_size - 1);
    const int nz = clamp(0.5f * (pos.z * mip_rbound + 1) * grid_size, 0.0f,  grid_size - 1);

    return __morton3D(nx, ny, nz);

}

template <typename scalar_t>
inline __device__ bool is_voxel_segmented(
    const vec3<scalar_t>& pos,
    const uint8_t* __restrict__ segmentation_bitfield,
    const uint32_t max_mip,
    const uint32_t bound,
    const uint32_t grid_size
)
{
    // Calculate mip level for this position
    uint32_t mip = clamp(mip_from_pos(pos.x, pos.y, pos.z, max_mip), (uint32_t)0, max_mip);
    
    vec3<float> pos_float = vec3<float>{(float)pos.x, (float)pos.y, (float)pos.z};
    // Calculate grid index (you'll need to implement cascaded_grid_idx_at or similar)
    uint32_t grid_idx = cascaded_grid_idx_at(pos_float, mip, bound, grid_size);
    
    if (grid_idx == 0xFFFFFFFF) {
        return false; // Invalid position
    }
    
    // Check segmentation bit
    uint32_t byte_offset = grid_idx / 8 + grid_mip_offset(mip, grid_size) / 8;
    return segmentation_bitfield[byte_offset] & (1 << (grid_idx % 8));
}

////////////////////////////////////////////////////
/////////////           utils          /////////////
////////////////////////////////////////////////////

// rays_o/d: [N, 3]
// nears/fars: [N]
// scalar_t should always be float in use.
template <typename scalar_t>
__global__ void kernel_near_far_from_aabb(
    const scalar_t * __restrict__ rays_o,
    const scalar_t * __restrict__ rays_d,
    const scalar_t * __restrict__ aabb,
    const uint32_t N,
    const float min_near,
    scalar_t * nears, scalar_t * fars,
    const bool contract
) {
    // parallel per ray
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    // locate
    rays_o += n * 3;
    rays_d += n * 3;

    const float ox = rays_o[0], oy = rays_o[1], oz = rays_o[2];
    const float dx = rays_d[0], dy = rays_d[1], dz = rays_d[2];
    
    const float epsilon = 1e-15;
    const float rdx = !contract ? (1 / dx) : (1 / (dx + (dx >= 0 ? epsilon : -epsilon)));
    const float rdy = !contract ? (1 / dy) : (1 / (dy + (dy >= 0 ? epsilon : -epsilon)));
    const float rdz = !contract ? (1 / dz) : (1 / (dz + (dz >= 0 ? epsilon : -epsilon)));
    
         

    // get near far (assume cube scene)
    float near = (aabb[0] - ox) * rdx;
    float far = (aabb[3] - ox) * rdx;
    if (near > far) swapf(near, far);

    float near_y = (aabb[1] - oy) * rdy;
    float far_y = (aabb[4] - oy) * rdy;
    if (near_y > far_y) swapf(near_y, far_y);

    if (near > far_y || near_y > far) {
        nears[n] = fars[n] = std::numeric_limits<scalar_t>::max();
        return;
    }

    if (near_y > near) near = near_y;
    if (far_y < far) far = far_y;

    float near_z = (aabb[2] - oz) * rdz;
    float far_z = (aabb[5] - oz) * rdz;
    if (near_z > far_z) swapf(near_z, far_z);

    if (near > far_z || near_z > far) {
        nears[n] = fars[n] = std::numeric_limits<scalar_t>::max();
        return;
    }

    if (near_z > near) near = near_z;
    if (far_z < far) far = far_z;

    if (near < min_near) near = min_near;

    nears[n] = near;
    fars[n] = far;
}


void near_far_from_aabb(const at::Tensor rays_o, const at::Tensor rays_d, const at::Tensor aabb, const uint32_t N, const float min_near, at::Tensor nears, at::Tensor fars, const bool contract) {

    static constexpr uint32_t N_THREAD = 128;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    rays_o.scalar_type(), "near_far_from_aabb", ([&] {
        kernel_near_far_from_aabb<<<div_round_up(N, N_THREAD), N_THREAD>>>(rays_o.data_ptr<scalar_t>(), rays_d.data_ptr<scalar_t>(), aabb.data_ptr<scalar_t>(), N, min_near, nears.data_ptr<scalar_t>(), fars.data_ptr<scalar_t>(), contract);
    }));
}


// rays_o/d: [N, 3]
// radius: float
// coords: [N, 2]
template <typename scalar_t>
__global__ void kernel_sph_from_ray(
    const scalar_t * __restrict__ rays_o,
    const scalar_t * __restrict__ rays_d,
    const float radius,
    const uint32_t N,
    scalar_t * coords
) {
    // parallel per ray
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    // locate
    rays_o += n * 3;
    rays_d += n * 3;
    coords += n * 2;

    const float ox = rays_o[0], oy = rays_o[1], oz = rays_o[2];
    const float dx = rays_d[0], dy = rays_d[1], dz = rays_d[2];
    const float rdx = 1 / dx, rdy = 1 / dy, rdz = 1 / dz;

    // solve t from || o + td || = radius
    const float A = dx * dx + dy * dy + dz * dz;
    const float B = ox * dx + oy * dy + oz * dz; // in fact B / 2
    const float C = ox * ox + oy * oy + oz * oz - radius * radius;

    const float t = (- B + sqrtf(B * B - A * C)) / A; // always use the larger solution (positive)

    // solve theta, phi (assume y is the up axis)
    const float x = ox + t * dx, y = oy + t * dy, z = oz + t * dz;
    const float theta = atan2(sqrtf(x * x + z * z), y); // [0, PI)
    const float phi = atan2(z, x); // [-PI, PI)

    // normalize to [-1, 1]
    coords[0] = 2 * theta * RPI() - 1;
    coords[1] = phi * RPI();
}


void sph_from_ray(const at::Tensor rays_o, const at::Tensor rays_d, const float radius, const uint32_t N, at::Tensor coords) {

    static constexpr uint32_t N_THREAD = 128;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    rays_o.scalar_type(), "sph_from_ray", ([&] {
        kernel_sph_from_ray<<<div_round_up(N, N_THREAD), N_THREAD>>>(rays_o.data_ptr<scalar_t>(), rays_d.data_ptr<scalar_t>(), radius, N, coords.data_ptr<scalar_t>());
    }));
}


// coords: int32, [N, 3]
// indices: int32, [N]
__global__ void kernel_morton3D(
    const int * __restrict__ coords,
    const uint32_t N,
    int * indices
) {
    // parallel
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    // locate
    coords += n * 3;
    indices[n] = __morton3D(coords[0], coords[1], coords[2]);
}


void morton3D(const at::Tensor coords, const uint32_t N, at::Tensor indices) {
    static constexpr uint32_t N_THREAD = 128;
    kernel_morton3D<<<div_round_up(N, N_THREAD), N_THREAD>>>(coords.data_ptr<int>(), N, indices.data_ptr<int>());
}


// indices: int32, [N]
// coords: int32, [N, 3]
__global__ void kernel_morton3D_invert(
    const int * __restrict__ indices,
    const uint32_t N,
    int * coords
) {
    // parallel
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    // locate
    coords += n * 3;

    const int ind = indices[n];

    coords[0] = __morton3D_invert(ind >> 0);
    coords[1] = __morton3D_invert(ind >> 1);
    coords[2] = __morton3D_invert(ind >> 2);
}


void morton3D_invert(const at::Tensor indices, const uint32_t N, at::Tensor coords) {
    static constexpr uint32_t N_THREAD = 128;
    kernel_morton3D_invert<<<div_round_up(N, N_THREAD), N_THREAD>>>(indices.data_ptr<int>(), N, coords.data_ptr<int>());
}


// grid: float, [C, H, H, H]
// N: int, C * H * H * H / 8
// density_thresh: float
// bitfield: uint8, [N]
template <typename scalar_t>
__global__ void kernel_packbits(
    const scalar_t * __restrict__ grid,
    const uint32_t N,
    const float density_thresh,
    uint8_t * bitfield
) {
    // parallel per byte
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    // locate
    grid += n * 8;

    uint8_t bits = 0;

    #pragma unroll
    for (uint8_t i = 0; i < 8; i++) {
        bits |= (grid[i] > density_thresh) ? ((uint8_t)1 << i) : 0;
    }

    bitfield[n] = bits;
}


void packbits(const at::Tensor grid, const uint32_t N, const float density_thresh, at::Tensor bitfield) {

    static constexpr uint32_t N_THREAD = 128;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    grid.scalar_type(), "packbits", ([&] {
        kernel_packbits<<<div_round_up(N, N_THREAD), N_THREAD>>>(grid.data_ptr<scalar_t>(), N, density_thresh, bitfield.data_ptr<uint8_t>());
    }));
}

////////////////////////////////////////////////////
/////////////         training         /////////////
////////////////////////////////////////////////////

// rays_o/d: [N, 3]
// grid: [CHHH / 8]
// xyzs, dirs, deltas: [M, 3], [M, 3], [M, 2]
// dirs: [M, 3]
// rays: [N, 3], idx, offset, num_steps
template <typename scalar_t>
__global__ void kernel_march_rays_train(
    const scalar_t * __restrict__ rays_o,
    const scalar_t * __restrict__ rays_d,  
    const uint8_t * __restrict__ grid,
    const float bound,
    const float dt_gamma, const uint32_t max_steps,
    const uint32_t N, const uint32_t C, const uint32_t H, const uint32_t M,
    const scalar_t* __restrict__ nears, 
    const scalar_t* __restrict__ fars,
    scalar_t * xyzs, scalar_t * dirs, scalar_t * deltas,
    int * rays,
    int * counter,
    const scalar_t* __restrict__ noises
) {
    // parallel per ray
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    // locate
    rays_o += n * 3;
    rays_d += n * 3;

    // ray marching
    const float ox = rays_o[0], oy = rays_o[1], oz = rays_o[2];
    const float dx = rays_d[0], dy = rays_d[1], dz = rays_d[2];
    const float rdx = 1 / dx, rdy = 1 / dy, rdz = 1 / dz;
    const float rH = 1 / (float)H;
    const float H3 = H * H * H;

    const float near = nears[n];
    const float far = fars[n];
    const float noise = noises[n];

    const float dt_min = 2 * SQRT3() / max_steps;
    const float dt_max = 2 * SQRT3() * (1 << (C - 1)) / H;
    
    float t0 = near;
    
    // perturb
    t0 += clamp(t0 * dt_gamma, dt_min, dt_max) * noise;

    // first pass: estimation of num_steps
    float t = t0;
    uint32_t num_steps = 0;

    //if (t < far) printf("valid ray %d t=%f near=%f far=%f \n", n, t, near, far);
    
    while (t < far && num_steps < max_steps) {
        // current point
        const float x = clamp(ox + t * dx, -bound, bound);
        const float y = clamp(oy + t * dy, -bound, bound);
        const float z = clamp(oz + t * dz, -bound, bound);

        const float dt = clamp(t * dt_gamma, dt_min, dt_max);

        // get mip level
        const int level = max(mip_from_pos(x, y, z, C), mip_from_dt(dt, H, C)); // range in [0, C - 1]

        const float mip_bound = fminf(scalbnf(1.0f, level), bound);
        const float mip_rbound = 1 / mip_bound;
        
        // convert to nearest grid position
        const int nx = clamp(0.5 * (x * mip_rbound + 1) * H, 0.0f, (float)(H - 1));
        const int ny = clamp(0.5 * (y * mip_rbound + 1) * H, 0.0f, (float)(H - 1));
        const int nz = clamp(0.5 * (z * mip_rbound + 1) * H, 0.0f, (float)(H - 1));

        const uint32_t index = level * H3 + __morton3D(nx, ny, nz);
        const bool occ = grid[index / 8] & (1 << (index % 8));

        // if occpuied, advance a small step, and write to output
        //if (n == 0) printf("t=%f density=%f vs thresh=%f step=%d\n", t, density, density_thresh, num_steps);

        if (occ) {
            num_steps++;
            t += dt;
        // else, skip a large step (basically skip a voxel grid)
        } else {
            // calc distance to next voxel
            const float tx = (((nx + 0.5f + 0.5f * signf(dx)) * rH * 2 - 1) * mip_bound - x) * rdx;
            const float ty = (((ny + 0.5f + 0.5f * signf(dy)) * rH * 2 - 1) * mip_bound - y) * rdy;
            const float tz = (((nz + 0.5f + 0.5f * signf(dz)) * rH * 2 - 1) * mip_bound - z) * rdz;

            const float tt = t + fmaxf(0.0f, fminf(tx, fminf(ty, tz)));
            // step until next voxel
            do { 
                t += clamp(t * dt_gamma, dt_min, dt_max);
            } while (t < tt);
        }
    }

    //printf("[n=%d] num_steps=%d, near=%f, far=%f, dt=%f, max_steps=%f\n", n, num_steps, near, far, dt_min, (far - near) / dt_min);

    // second pass: really locate and write points & dirs
    uint32_t point_index = atomicAdd(counter, num_steps);
    uint32_t ray_index = atomicAdd(counter + 1, 1);
    
    //printf("[n=%d] num_steps=%d, point_index=%d, ray_index=%d\n", n, num_steps, point_index, ray_index);

    // write rays
    rays[ray_index * 3] = n;
    rays[ray_index * 3 + 1] = point_index;
    rays[ray_index * 3 + 2] = num_steps;

    if (num_steps == 0) return;
    if (point_index + num_steps > M) return;

    xyzs += point_index * 3;
    dirs += point_index * 3;
    deltas += point_index * 2;

    t = t0;
    uint32_t step = 0;

    float last_t = t;

    while (t < far && step < num_steps) {
        // current point
        const float x = clamp(ox + t * dx, -bound, bound);
        const float y = clamp(oy + t * dy, -bound, bound);
        const float z = clamp(oz + t * dz, -bound, bound);

        const float dt = clamp(t * dt_gamma, dt_min, dt_max);

        // get mip level
        const int level = max(mip_from_pos(x, y, z, C), mip_from_dt(dt, H, C)); // range in [0, C - 1]

        const float mip_bound = fminf(scalbnf(1.0f, level), bound);
        const float mip_rbound = 1 / mip_bound;
        
        // convert to nearest grid position
        const int nx = clamp(0.5 * (x * mip_rbound + 1) * H, 0.0f, (float)(H - 1));
        const int ny = clamp(0.5 * (y * mip_rbound + 1) * H, 0.0f, (float)(H - 1));
        const int nz = clamp(0.5 * (z * mip_rbound + 1) * H, 0.0f, (float)(H - 1));

        // query grid
        const uint32_t index = level * H3 + __morton3D(nx, ny, nz);
        const bool occ = grid[index / 8] & (1 << (index % 8));

        // if occpuied, advance a small step, and write to output
        if (occ) {
            // write step
            xyzs[0] = x;
            xyzs[1] = y;
            xyzs[2] = z;
            dirs[0] = dx;
            dirs[1] = dy;
            dirs[2] = dz;
            t += dt;
            deltas[0] = dt;
            deltas[1] = t - last_t; // used to calc depth
            last_t = t;
            xyzs += 3;
            dirs += 3;
            deltas += 2;
            step++;
        // else, skip a large step (basically skip a voxel grid)
        } else {
            // calc distance to next voxel
            const float tx = (((nx + 0.5f + 0.5f * signf(dx)) * rH * 2 - 1) * mip_bound - x) * rdx;
            const float ty = (((ny + 0.5f + 0.5f * signf(dy)) * rH * 2 - 1) * mip_bound - y) * rdy;
            const float tz = (((nz + 0.5f + 0.5f * signf(dz)) * rH * 2 - 1) * mip_bound - z) * rdz;
            const float tt = t + fmaxf(0.0f, fminf(tx, fminf(ty, tz)));
            // step until next voxel
            do { 
                t += clamp(t * dt_gamma, dt_min, dt_max); 
            } while (t < tt);
        }
    }
}

void march_rays_train(const at::Tensor rays_o, const at::Tensor rays_d, const at::Tensor grid, const float bound, const float dt_gamma, const uint32_t max_steps, const uint32_t N, const uint32_t C, const uint32_t H, const uint32_t M, const at::Tensor nears, const at::Tensor fars, at::Tensor xyzs, at::Tensor dirs, at::Tensor deltas, at::Tensor rays, at::Tensor counter, at::Tensor noises) {

    static constexpr uint32_t N_THREAD = 128;
    
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    rays_o.scalar_type(), "march_rays_train", ([&] {
        kernel_march_rays_train<<<div_round_up(N, N_THREAD), N_THREAD>>>(rays_o.data_ptr<scalar_t>(), rays_d.data_ptr<scalar_t>(), grid.data_ptr<uint8_t>(), bound, dt_gamma, max_steps, N, C, H, M, nears.data_ptr<scalar_t>(), fars.data_ptr<scalar_t>(), xyzs.data_ptr<scalar_t>(), dirs.data_ptr<scalar_t>(), deltas.data_ptr<scalar_t>(), rays.data_ptr<int>(), counter.data_ptr<int>(), noises.data_ptr<scalar_t>());
    }));
}


// sigmas: [M]
// rgbs: [M, 3]
// deltas: [M, 2]
// rays: [N, 3], idx, offset, num_steps
// weights_sum: [N], final pixel alpha
// depth: [N,]
// image: [N, 3]
template <typename scalar_t>
__global__ void kernel_composite_rays_train_forward(
    const scalar_t * __restrict__ sigmas,
    const scalar_t * __restrict__ rgbs,  
    const scalar_t * __restrict__ deltas,
    const int * __restrict__ rays,
    const uint32_t M, const uint32_t N, const float T_thresh, 
    scalar_t * weights_sum,
    scalar_t * depth,
    scalar_t * image
) {
    // parallel per ray
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    // locate 
    uint32_t index = rays[n * 3];
    uint32_t offset = rays[n * 3 + 1];
    uint32_t num_steps = rays[n * 3 + 2];

    // empty ray, or ray that exceed max step count.
    if (num_steps == 0 || offset + num_steps > M) {
        weights_sum[index] = 0;
        depth[index] = 0;
        image[index * 3] = 0;
        image[index * 3 + 1] = 0;
        image[index * 3 + 2] = 0;

        return;
    }

    sigmas += offset;
    rgbs += offset * 3;
    deltas += offset * 2;

    // accumulate 
    uint32_t step = 0;

    scalar_t T = 1.0f;
    scalar_t r = 0, g = 0, b = 0, ws = 0, t = 0, d = 0;

    while (step < num_steps) {

        const scalar_t alpha = 1.0f - __expf(- sigmas[0] * deltas[0]);
        const scalar_t weight = alpha * T;

        r += weight * rgbs[0];
        g += weight * rgbs[1];
        b += weight * rgbs[2];
        
        t += deltas[1]; // real delta
        d += weight * t;
        
        ws += weight;
        
        T *= 1.0f - alpha;

        // minimal remained transmittence
        if (T < T_thresh) break;

        //printf("[n=%d] num_steps=%d, alpha=%f, w=%f, T=%f, sum_dt=%f, d=%f\n", n, step, alpha, weight, T, sum_delta, d);

        // locate
        sigmas++;
        rgbs += 3;
        deltas += 2;
        step++;
    }

    //printf("[n=%d] rgb=(%f, %f, %f), d=%f\n", n, r, g, b, d);

    // write
    weights_sum[index] = ws; // weights_sum
    depth[index] = d;
    image[index * 3] = r;
    image[index * 3 + 1] = g;
    image[index * 3 + 2] = b;
}


void composite_rays_train_forward(const at::Tensor& sigmas, const at::Tensor& rgbs, const at::Tensor& deltas, const at::Tensor& rays, const uint32_t M, const uint32_t N, const float T_thresh, at::Tensor& weights_sum, at::Tensor& depth, at::Tensor& image) {

    static constexpr uint32_t N_THREAD = 128;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    sigmas.scalar_type(), "composite_rays_train_forward", ([&] {
        kernel_composite_rays_train_forward<<<div_round_up(N, N_THREAD), N_THREAD>>>(sigmas.data_ptr<scalar_t>(), rgbs.data_ptr<scalar_t>(), deltas.data_ptr<scalar_t>(), 
        rays.data_ptr<int>(), M, N, T_thresh, weights_sum.data_ptr<scalar_t>(), depth.data_ptr<scalar_t>(), image.data_ptr<scalar_t>());
    }));
}


// grad_weights_sum: [N,]
// grad: [N, 3]
// sigmas: [M]
// rgbs: [M, 3]
// deltas: [M, 2]
// rays: [N, 3], idx, offset, num_steps
// weights_sum: [N,], weights_sum here 
// image: [N, 3]
// grad_sigmas: [M]
// grad_rgbs: [M, 3]
template <typename scalar_t>
__global__ void kernel_composite_rays_train_backward(
    const scalar_t * __restrict__ grad_weights_sum,
    const scalar_t * __restrict__ grad_image,
    const scalar_t * __restrict__ sigmas,
    const scalar_t * __restrict__ rgbs, 
    const scalar_t * __restrict__ deltas,
    const int * __restrict__ rays,
    const scalar_t * __restrict__ weights_sum,
    const scalar_t * __restrict__ image,
    const uint32_t M, const uint32_t N, const float T_thresh,
    scalar_t * grad_sigmas,
    scalar_t * grad_rgbs,
    const uint32_t D
) {
    // parallel per ray
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    // locate 
    uint32_t index = rays[n * 3];
    uint32_t offset = rays[n * 3 + 1];
    uint32_t num_steps = rays[n * 3 + 2];

    if (num_steps == 0 || offset + num_steps > M) return;

    grad_weights_sum += index;
    grad_image += index * 3;
    weights_sum += index;
    image += index * 3;

    sigmas += offset;
    rgbs += offset * 3;
    deltas += offset * 2;
    grad_sigmas += offset;
    grad_rgbs += offset * 3;

    // accumulate 
    uint32_t step = 0;
    
    scalar_t T = 1.0f;
    const scalar_t r_final = image[0], g_final = image[1], b_final = image[2], ws_final = weights_sum[0];
    scalar_t r = 0, g = 0, b = 0, ws = 0;

    while (step < num_steps) {
        
        const scalar_t alpha = 1.0f - __expf(- sigmas[0] * deltas[0]);
        const scalar_t weight = alpha * T;

        r += weight * rgbs[0];
        g += weight * rgbs[1];
        b += weight * rgbs[2];        

        ws += weight;

        T *= 1.0f - alpha;
        
        // check https://note.kiui.moe/others/nerf_gradient/ for the gradient calculation.
        // write grad_rgbs
        grad_rgbs[0] = grad_image[0] * weight;
        grad_rgbs[1] = grad_image[1] * weight;
        grad_rgbs[2] = grad_image[2] * weight;

        // write grad_sigmas
        grad_sigmas[0] = deltas[0] * (
            grad_image[0] * (T * rgbs[0] - (r_final - r)) + 
            grad_image[1] * (T * rgbs[1] - (g_final - g)) + 
            grad_image[2] * (T * rgbs[2] - (b_final - b)) +
            grad_weights_sum[0] * (1 - ws_final)
        );

        //printf("[n=%d] num_steps=%d, T=%f, grad_sigmas=%f, r_final=%f, r=%f\n", n, step, T, grad_sigmas[0], r_final, r);
        // minimal remained transmittence
        if (T < T_thresh) break;
        
        // locate
        sigmas++;
        rgbs += 3;
        deltas += 2;
        grad_sigmas++;
        grad_rgbs += 3;

        step++;
    }
}


void composite_rays_train_backward(const at::Tensor& grad_weights_sum, const at::Tensor& grad_image, const at::Tensor& sigmas, const at::Tensor& rgbs, const at::Tensor& deltas, const at::Tensor& rays, const at::Tensor& weights_sum, const at::Tensor& image, const uint32_t M, const uint32_t N, const float T_thresh, const float D, at::Tensor& grad_sigmas, at::Tensor& grad_rgbs) {
    
    static constexpr uint32_t N_THREAD = 128;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    grad_image.scalar_type(), "composite_rays_train_backward", ([&] {
        kernel_composite_rays_train_backward<<<div_round_up(N, N_THREAD), N_THREAD>>>(
            grad_weights_sum.data_ptr<scalar_t>(), 
            grad_image.data_ptr<scalar_t>(), 
            sigmas.data_ptr<scalar_t>(), 
            rgbs.data_ptr<scalar_t>(), 
            deltas.data_ptr<scalar_t>(), 
            rays.data_ptr<int>(), 
            weights_sum.data_ptr<scalar_t>(), 
            image.data_ptr<scalar_t>(), 
            M, N, T_thresh, 
            grad_sigmas.data_ptr<scalar_t>(), 
            grad_rgbs.data_ptr<scalar_t>(),
            D
        );
    }));
}


////////////////////////////////////////////////////
/////////////          inference        /////////////
////////////////////////////////////////////////////

template <typename scalar_t>
__global__ void kernel_march_rays(
    const uint32_t n_alive, 
    const uint32_t n_step, 
    const int* __restrict__ rays_alive, 
    const scalar_t* __restrict__ rays_t, 
    const scalar_t* __restrict__ rays_o, 
    const scalar_t* __restrict__ rays_d, 
    const float bound,
    const float dt_gamma, const uint32_t max_steps,
    const uint32_t C, const uint32_t H,
    const uint8_t * __restrict__ grid,
    const scalar_t* __restrict__ nears,
    const scalar_t* __restrict__ fars,
    scalar_t* xyzs, scalar_t* dirs, scalar_t* deltas,
    const scalar_t* __restrict__ noises
) {
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= n_alive) return;

    const int index = rays_alive[n]; // ray id
    const float noise = noises[n];
    
    // locate
    rays_o += index * 3;
    rays_d += index * 3;
    xyzs += n * n_step * 3;
    dirs += n * n_step * 3;
    deltas += n * n_step * 2;
    
    const float ox = rays_o[0], oy = rays_o[1], oz = rays_o[2];
    const float dx = rays_d[0], dy = rays_d[1], dz = rays_d[2];
    const float rdx = 1 / dx, rdy = 1 / dy, rdz = 1 / dz;
    const float rH = 1 / (float)H;
    const float H3 = H * H * H;
    
    float t = rays_t[index]; // current ray's t
    const float near = nears[index], far = fars[index];

    const float dt_min = 2 * SQRT3() / max_steps;
    const float dt_max = 2 * SQRT3() * (1 << (C - 1)) / H;

    // march for n_step steps, record points
    uint32_t step = 0;

    // introduce some randomness
    t += clamp(t * dt_gamma, dt_min, dt_max) * noise;

    float last_t = t;

    while (t < far && step < n_step) {
        // current point
        const float x = clamp(ox + t * dx, -bound, bound);
        const float y = clamp(oy + t * dy, -bound, bound);
        const float z = clamp(oz + t * dz, -bound, bound);

        const float dt = clamp(t * dt_gamma, dt_min, dt_max);

        // get mip level
        const int level = max(mip_from_pos(x, y, z, C), mip_from_dt(dt, H, C)); // range in [0, C - 1]

        const float mip_bound = fminf(scalbnf(1, level), bound);
        const float mip_rbound = 1 / mip_bound;
        
        // convert to nearest grid position
        const int nx = clamp(0.5 * (x * mip_rbound + 1) * H, 0.0f, (float)(H - 1));
        const int ny = clamp(0.5 * (y * mip_rbound + 1) * H, 0.0f, (float)(H - 1));
        const int nz = clamp(0.5 * (z * mip_rbound + 1) * H, 0.0f, (float)(H - 1));

        const uint32_t index = level * H3 + __morton3D(nx, ny, nz);
        const bool occ = grid[index / 8] & (1 << (index % 8));

        // if occpuied, advance a small step, and write to output
        if (occ) {
            // write step
            xyzs[0] = x;
            xyzs[1] = y;
            xyzs[2] = z;
            dirs[0] = dx;
            dirs[1] = dy;
            dirs[2] = dz;
            // calc dt
            t += dt;
            deltas[0] = dt;
            deltas[1] = t - last_t; // used to calc depth
            last_t = t;
            // step
            xyzs += 3;
            dirs += 3;
            deltas += 2;
            step++;

        // else, skip a large step (basically skip a voxel grid)
        } else {
            // calc distance to next voxel
            const float tx = (((nx + 0.5f + 0.5f * signf(dx)) * rH * 2 - 1) * mip_bound - x) * rdx;
            const float ty = (((ny + 0.5f + 0.5f * signf(dy)) * rH * 2 - 1) * mip_bound - y) * rdy;
            const float tz = (((nz + 0.5f + 0.5f * signf(dz)) * rH * 2 - 1) * mip_bound - z) * rdz;
            const float tt = t + fmaxf(0.0f, fminf(tx, fminf(ty, tz)));
            // step until next voxel
            do { 
                t += clamp(t * dt_gamma, dt_min, dt_max);
            } while (t < tt);
        }
    }
}


void march_rays(const uint32_t n_alive, const uint32_t n_step, const at::Tensor rays_alive, const at::Tensor rays_t, const at::Tensor rays_o, const at::Tensor rays_d, const float bound, const float dt_gamma, const uint32_t max_steps, const uint32_t C, const uint32_t H, const at::Tensor grid, const at::Tensor near, const at::Tensor far, at::Tensor xyzs, at::Tensor dirs, at::Tensor deltas, at::Tensor noises) {
    static constexpr uint32_t N_THREAD = 128;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    rays_o.scalar_type(), "march_rays", ([&] {
        kernel_march_rays<<<div_round_up(n_alive, N_THREAD), N_THREAD>>>(n_alive, n_step, rays_alive.data_ptr<int>(), rays_t.data_ptr<scalar_t>(), rays_o.data_ptr<scalar_t>(), rays_d.data_ptr<scalar_t>(), bound, dt_gamma, max_steps, C, H, grid.data_ptr<uint8_t>(), near.data_ptr<scalar_t>(), far.data_ptr<scalar_t>(), xyzs.data_ptr<scalar_t>(), dirs.data_ptr<scalar_t>(), deltas.data_ptr<scalar_t>(), noises.data_ptr<scalar_t>());
    }));
}

template <typename scalar_t>
__device__ vec2<scalar_t> pos_to_uv(
    const vec3<scalar_t>& pos,
    const ivec2<int>& resolution,
    const vec2<scalar_t>& focal_length,
    const mat4x3& camera_matrix,
    const bool flag,
    const vec2<scalar_t>& screen_center
){
    //Transform the position to camera space
    const vec3<float> camera_pos = camera_matrix.get_translation();
    vec3<float> pos_float = vec3<float>{(float)pos.x, (float)pos.y, (float)pos.z};
    vec3<float> dir = vec3<float>(pos_float - camera_pos);
    //vec3<float> norm_dir = normalize(dir);

    // Apply camera rotation (inverse transform)
    vec3<float> cam_x = camera_matrix[0];
    vec3<float> cam_y = camera_matrix[1];
    vec3<float> cam_z = camera_matrix[2];

    vec3<float> cam_dir = vec3<float>(
        dot(dir, cam_x),
        dot(dir, cam_y),
        dot(dir, cam_z)
    );
    if(flag){
        printf("\nresolution: %d %d focal_length: %.4f, %.4f", resolution.x, resolution.y, focal_length.x, focal_length.y);
        printf("\nscreen_center:[%.4f, %.4f] \n", screen_center.x, screen_center.y);
        printf("\npos_float %.4f, %.4f, %.4f\n", pos_float.x, pos_float.y, pos_float.z);
        printf("\ncamera_pos  %.4f, %.4f, %.4f\n", camera_pos.x, camera_pos.y, camera_pos.z);
        printf("\ndir %.4f, %.4f, %.4f\n", dir.x, dir.y, dir.z);
        //printf("\nnorm_dir %.4f, %.4f, %.4f\n", norm_dir.x, norm_dir.y, norm_dir.z);
        printf("\ncam_x : %.4f, %.4f, %.4f\n", cam_x.x, cam_x.y, cam_x.z);
        printf("\ncam_y : %.4f, %.4f, %.4f\n", cam_y.x, cam_y.y, cam_y.z);
        printf("\ncam_z : %.4f, %.4f, %.4f\n", cam_z.x, cam_z.y, cam_z.z);
        printf("\ncam_dir: %.4f, %.4f, %.4f\n", cam_dir.x, cam_dir.y, cam_dir.z);
    }

    // Perspective projection
    if (cam_dir.z <= 0) {
        if(flag)
            printf("\nBehind camera\n");
        return vec2<scalar_t>{-1.0f, -1.0f}; // Behind camera
    }

    float proj_x = cam_dir.x / cam_dir.z;
    float proj_y = cam_dir.y / cam_dir.z;

    if(flag){
        printf("\nproj_x:%.4f, proj_y:%.4f \n", proj_x, proj_y);
    }

    // Convert to UV coordinates
    vec2<scalar_t> uv;
    uv.x = proj_x * focal_length.x / resolution.x  + screen_center.x ;
    uv.y = proj_y * focal_length.y / resolution.y  + screen_center.y ; // Invert y-axis

    if(flag)
    {
        printf("\nsizeof(scalar_t) = %u bytes\n", sizeof(scalar_t));
        printf("\nuv: [%.4f, %.4f\n", uv.x, uv.y);
    }

    return uv;
}

template <typename scalar_t>
__global__ void kernel_composite_rays(
    const uint32_t n_alive, 
    const uint32_t n_step, 
    const float T_thresh,
    const uint32_t grid_size,
    int* rays_alive, 
    scalar_t* rays_t, 
    const scalar_t* __restrict__ sigmas, 
    const scalar_t* __restrict__ rgbs, 
    const scalar_t* __restrict__ deltas, 
    scalar_t* weights_sum, scalar_t* depth, scalar_t* image,
    scalar_t* __restrict__ depth_range_max,
    const int depth_dim,
    scalar_t* binary_mask,
    scalar_t* __restrict__ density,
    const scalar_t* cam_fwd,
    const RenderMode  render_mode,
    const float depth_scale,
    const scalar_t* __restrict__ rays_o,
    const scalar_t* __restrict__ rays_d,
    const bool render_segment,
    const uint32_t C,
    const uint32_t bound,
    const float render_alpha,
    const int debug_x,
    const int debug_y,
    const float density_scale,
    const float cumulative_weight,
    const uint8_t* __restrict__ segmentation_bitfield,
    //Debug params
    const ivec2<int>* __restrict__ resolution,
    const scalar_t* __restrict__ cams,
    const vec2<scalar_t>* __restrict__ focal_lengths, 
    const vec2<scalar_t>* __restrict__ screen_centers
) {
    const uint32_t n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= n_alive) return;

    const int index = rays_alive[n]; // ray id
    const uint32_t original_px = index % resolution[0].x;
    const uint32_t original_py = index / resolution[0].x;

    // --- LOCATE CURRENT RAY'S GEOMETRY ---
    // This is the key change: we fetch the origin and direction for the current ray.
    const vec3<scalar_t> origin = {rays_o[index * 3 + 0], rays_o[index * 3 + 1], rays_o[index * 3 + 2]}; // ray origin holds the camera position for that ray
    const vec3<scalar_t> dir = {rays_d[index * 3 + 0], rays_d[index * 3 + 1], rays_d[index * 3 + 2]};
    const vec3<scalar_t> camera_fwd = {cam_fwd[0], cam_fwd[1], cam_fwd[2]};

    // locate 
    sigmas += n * n_step;
    rgbs += n * n_step * 3;
    deltas += n * n_step * 2;
    
    rays_t += index;
    weights_sum += index;
    depth += index;
    depth_range_max += index * depth_dim;
    binary_mask += index;
    density += index;
    image += index * 3;

    scalar_t t = rays_t[0]; // current ray's t
    
    scalar_t weight_sum = weights_sum[0];
    scalar_t d = depth[0];
    scalar_t mask = binary_mask[0];
    scalar_t r = image[0];
    scalar_t g = image[1];
    scalar_t b = image[2];

    // --- New variables for depth range ---
    float max_weight = static_cast<float>(depth_range_max[5]);
    float num_samples = static_cast<float>(depth_range_max[4]);
    float depth_expected = static_cast<float>(depth_range_max[3]);
    float depth_mw = static_cast<float>(depth_range_max[2]);
    float depth_max = static_cast<float>(depth_range_max[1]);
    float depth_min = static_cast<float>(depth_range_max[0]);
    float density_mw = static_cast<float>(density[0]);
    
    // ------------------------------------------

    // accumulate 
    uint32_t step = 0;
    while (step < n_step) {
        
        // ray is terminated if delta == 0
        if (deltas[0] == 0) break;
        
        scalar_t alpha = 1.0f - __expf(- sigmas[0] * deltas[0]);

        /* 
        T_0 = 1; T_i = \prod_{j=0}^{i-1} (1 - alpha_j)
        w_i = alpha_i * T_i
        --> 
        T_i = 1 - \sum_{j=0}^{i-1} w_j
        */
        const scalar_t T = 1 - weight_sum;
        

        vec3<scalar_t> pos = {origin.x + t * dir.x, origin.y + t * dir.y, origin.z + t * dir.z};
        
        const scalar_t debug_radius = 3.0f * 0.03125f;
       
        const vec3<scalar_t> target_voxel_pos = {0.078125f, -0.203125f, -1.171875f};
        //Debug stuff
        //Get camera parameters for this mask
        /*mat4x3 cam_matrix;
        int s = 0;
        for(uint32_t i = 0; i < 12; ++i) {
            cam_matrix.m[i] = static_cast<float>(cams[s * 12 + i]);
        }
        vec2<scalar_t> uv = pos_to_uv(pos, resolution[0], focal_lengths[0], cam_matrix, index == 375649, 
            screen_centers[0]);
        
        uint32_t projected_x = static_cast<uint32_t>(uv.x * resolution[0].x);
		uint32_t projected_y = static_cast<uint32_t>(uv.y * resolution[0].y);*/
        bool flag = false;
        bool flag1 = false;
        //if(abs((int)projected_x - 673) <=5 && abs((int)projected_y - 372) <= 5) flag=true;
        //if(abs((int)original_px - debug_x) <=3 && abs((int)original_py - debug_y) <= 3) flag=true;
        //if(abs((int)original_px - 587) <=3 && abs((int)original_py - 543) <= 3) flag1=true;
        //if(abs((int)original_px - 608) <=3 && abs((int)original_py - 564) <= 3) flag1=true;
        /*if(original_px == debug_x && original_py == debug_y)
        {
            printf("\nOriginal coordinates index:%d origin:[%.4f, %.4f, %.4f] ray_d:[%.4f, %.4f, %.4f] t:%.4f pos:[%.4f, %.4f, %.4f]"
                " projected:[%u, %u]\n"
                , index, origin.x, origin.y, origin.z, dir.x, dir.y, dir.z, t, pos.x, pos.y, pos.z, projected_x, projected_y);
        }*/

        vec3<scalar_t> rgb;
        scalar_t m= 0.0;

        if (render_mode == RenderMode::RGB) {
            
            rgb.x = rgbs[0];
            rgb.y = rgbs[1];
            rgb.z = rgbs[2];

            //Debug stuff
            if(flag){
                if(flag)
                {
                    const scalar_t temp_weight = alpha * T;
                    scalar_t temp_depth = 0.0f;
                    uint32_t mip = clamp(mip_from_pos(pos.x, pos.y, pos.z, C), (uint32_t)0, (uint32_t)C - 1);
                    vec3<float> pos_float = {(float)pos.x, (float)pos.y, (float)pos.z};
                    uint32_t grid_idx = cascaded_grid_idx_at(pos_float, mip, bound, grid_size);//Morton-coded index within the cascade
                    uint32_t voxel_idx = grid_idx + grid_mip_offset(mip, grid_size);// Global index across all cascades


                    if((int)original_px == debug_x && (int)original_py == debug_y){
                        vec3<scalar_t> vec_to_pos = {pos.x - origin.x, pos.y - origin.y, pos.z - origin.z};
                        temp_depth = dot(camera_fwd, vec_to_pos);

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

                        scalar_t dist = distance(voxel_pos, pos);

                        printf("\nVoxel selected for pixel:(px,py):[%d, %d] delta:[%.4f] sample_pos[%.4f, %.4f, %.4f] voxel_idx:[%u], mip:[%u]"
                            " weight[%.4f] weight_sum[%.4f] T[%.4f] sigma:[%.4f] depth:[%.4f] expected_depth:[%.4f] origin:[%.4f, %.4f, %.4f] dir:[%.4f, %.4f, %.4f] "
                            " voxel_pos:[%.4f, %.4f, %.4f] voxel_size:[%.4f] dist:[%.4f] \n", 
                                original_px, original_py, t, pos.x, pos.y, pos.z, voxel_idx, mip, temp_weight, temp_weight + weight_sum,
                                T, sigmas[0], temp_depth, d + temp_weight * t, origin.x, origin.y, origin.z, dir.x, dir.y, dir.z, voxel_pos.x,
                                voxel_pos.y, voxel_pos.z, voxel_size, dist
                            );
                    }
                        
                        
                }

                rgb.x = 1.0f;
                rgb.y = 1.0f;
                rgb.z = 1.0f;
            }
            if(flag1)
            {
                rgb.x = 0.0f;
                rgb.y = 0.0f;
                rgb.z = 1.0f;
            }
            
        } 
        else if (render_segment && render_mode == RenderMode::SEGMENT){
            bool is_segmented = is_voxel_segmented(pos, segmentation_bitfield, C, bound, grid_size);
            if(flag)
            {
                uint32_t mip = clamp(mip_from_pos(pos.x, pos.y, pos.z, C), (uint32_t)0, (uint32_t)C - 1);
                vec3<float> pos_float = {(float)pos.x, (float)pos.y, (float)pos.z};
                uint32_t grid_idx = cascaded_grid_idx_at(pos_float, mip, bound, grid_size);//Morton-coded index within the cascade
                uint32_t voxel_idx = grid_idx + grid_mip_offset(mip, grid_size);// Global index across all cascades
                
                /*if(voxel_idx == 1159833u || voxel_idx == 1159832u || voxel_idx == 1404173u)
                {
                    is_segmented = true;
                    rgb.x = 1.0f;
                    rgb.y = 0.0f;
                    rgb.z = 0.0f;
                }*/
                    
                const scalar_t temp_weight = alpha * T;
                
                
                printf("\nVoxel selected for pixel:(px,py):[%d, %d] voxel_pos[%.4f, %.4f, %.4f] voxel_idx:[%u], mip:[%u]"
                    " weight[%.4f] is_segmented:[%d]\n", original_px, original_py, pos.x, pos.y, pos.z, voxel_idx, mip, temp_weight,
                    is_segmented);
            }

           
            if(is_segmented)
            {
                if(!flag)
                {
                    rgb.x = rgbs[0];
                    rgb.y = rgbs[1];
                    rgb.z = rgbs[2];
                }
                else
                {
                    rgb.x = 1.0f;//Paint it red
                    rgb.y = 0.0f;
                    rgb.z = 0.0f;
                }
            }
            else{
                alpha = render_alpha;
            }
            
        }
        else if (render_segment && render_mode == RenderMode::BINARY_MASK){
            bool is_segmented = is_voxel_segmented(pos, segmentation_bitfield, C, bound, grid_size) && (weight_sum + alpha * T) > 1e-4;
            if(is_segmented)
            {
                rgb.x = 1.0f; // White
                rgb.y = 1.0f;
                rgb.z = 1.0f;
            }
            else{
                alpha = render_alpha;
                rgb.x = 0.0f; // Black
                rgb.y = 0.0f;
                rgb.z = 0.0f;
            }
            if(flag)
            {
                rgb.x = 1.0f; // Red
                rgb.y = 0.0f;
                rgb.z = 0.0f;
            }
        }
        else if (render_segment && render_mode == RenderMode::OVERLAY_MASK){
            bool is_segmented = is_voxel_segmented(pos, segmentation_bitfield, C, bound, grid_size) && (weight_sum + alpha * T) > 1e-4;
            rgb.x = rgbs[0];
            rgb.y = rgbs[1];
            rgb.z = rgbs[2];
            if(is_segmented)
            {
                m = 1.0; // White
            }
        }
        else if (render_mode == RenderMode::DEPTH){
            // Calculate Z-depth and use it as grayscale color
            vec3<scalar_t> vec_to_pos = {pos.x - origin.x, pos.y - origin.y, pos.z - origin.z};
            scalar_t z_depth = dot(camera_fwd, vec_to_pos) * depth_scale;
            rgb.x = rgb.y = rgb.z = z_depth;
        }


        const scalar_t weight = alpha * T;
        //Segmentation purposes
        vec3<scalar_t> vec_to_pos = {pos.x - origin.x, pos.y - origin.y, pos.z - origin.z};
        float z_depth = dot(camera_fwd, vec_to_pos);
        
        if(depth_min == 0.0f && weight > 1e-4f)
        {
            depth_min = z_depth;
        }
        weight_sum += weight;

        if(weight_sum >= cumulative_weight && depth_max == 0)
        {
            depth_max = z_depth;
            depth_expected = d + z_depth*weight;//weight*t;
            depth_expected /= weight_sum;
            num_samples += 1.0f;
        }
        else if(weight_sum < cumulative_weight && weight > 1e-4)
        {
            num_samples += 1.0f;
        }

        t += deltas[1]; // real delta
        d += z_depth * weight;//weight * t;

        // --- RENDER MODE LOGIC ---
        if(weight > max_weight){
            max_weight = weight;
            //Calculate the distane along the ray to the current sample
            //scalar_t current_ray_dist = t;

            //Calculate the 3D position of the sample point in world coordinates
            //vec3<scalar_t> pos = {origin.x + t * dir.x, origin.y + t * dir.y, origin.z + t * dir.z}; 
            

            depth_mw = z_depth;//dot(camera_fwd, vec_to_pos);
            /*if(original_px == 673u && original_py == 372u)
            {
                printf("\nMaximum weighted sample:[%u, %u] depth_mw:[%.4f] cam_fwd[%.4f, %.4f, %.4f] vec_to_pos:[%.4f, %.4f, %.4f]"
                    "origin:[%.4f, %.4f, %.4f] max_weight:[%.4f] t:[%.4f]\n", original_px, original_py, depth_mw, camera_fwd.x, 
                    camera_fwd.y, camera_fwd.z, vec_to_pos.x, vec_to_pos.y, vec_to_pos.z, origin.x, origin.y, origin.z, max_weight,
                     t);
            }*/
            density_mw = sigmas[0];
        }
        

        r += weight * rgb.x;
        g += weight * rgb.y;
        b += weight * rgb.z;
        mask += weight * m;

        // ray is terminated if T is too small
        // use a larger bound to further accelerate inference
        if (T < T_thresh) break;

        // locate
        sigmas++;
        rgbs += 3;
        deltas += 2;
        step++;
    }

    //printf("[n=%d] rgb=(%f, %f, %f), d=%f\n", n, r, g, b, d);

    // rays_alive = -1 means ray is terminated early.
    if (step < n_step) {
        rays_alive[n] = -1;
    } else {
        rays_t[0] = t;
    }

    weights_sum[0] = weight_sum; // this is the thing I needed!
    depth[0] = d;
    image[0] = r;
    image[1] = g;
    image[2] = b;
    binary_mask[0] = mask;

    depth_range_max[0] = depth_min; // store min-depth of first significant sample
    depth_range_max[1] = depth_max; // store the max_depth of the last significant sample
    depth_range_max[2] = depth_mw; // store the max-weighted depth of the pixel
    depth_range_max[3] = depth_expected; // store the expected depth including the last significant sample
    depth_range_max[4] = num_samples; // store the no. of smapels to reach the expected depth
    depth_range_max[5] = max_weight; // store max-weight
    density[0] = density_mw; // store max-weight density
}


void composite_rays(const uint32_t n_alive, const uint32_t n_step, const float T_thresh, const uint32_t grid_size, at::Tensor& rays_alive, at::Tensor& rays_t, at::Tensor& sigmas, at::Tensor& rgbs, at::Tensor& deltas, at::Tensor& weights_sum, at::Tensor& depth, at::Tensor& image, at::Tensor& depth_range_max, const int depth_dim, at::Tensor& binary_mask, at::Tensor& density, const int render_mode, const at::Tensor& cam_fwd, const at::Tensor& rays_o, const at::Tensor& rays_d,
                        const bool render_segment, const uint32_t C, const uint32_t bound, const float render_alpha, const int debug_x, const int debug_y,
                        const float density_scale, const float cumulative_weight,
                        const at::Tensor& segmentation_bitfield,
                        //Debug params
const at::Tensor& resolution, const at::Tensor& focal_lengths, const at::Tensor& cams, const at::Tensor& screen_centers) 
{

    RenderMode render_mode1 = static_cast<RenderMode>(render_mode);
    const float depth_scale = 1.0f / NERF_SCALE;

    static constexpr uint32_t N_THREAD = 256;
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
    image.scalar_type(), "composite_rays", ([&] {
        kernel_composite_rays<<<div_round_up(n_alive, N_THREAD), N_THREAD>>>(n_alive, n_step, T_thresh, grid_size, 
        rays_alive.data_ptr<int>(), 
        rays_t.data_ptr<scalar_t>(), sigmas.data_ptr<scalar_t>(), rgbs.data_ptr<scalar_t>(), 
        deltas.data_ptr<scalar_t>(), weights_sum.data_ptr<scalar_t>(), depth.data_ptr<scalar_t>(), 
        image.data_ptr<scalar_t>(), 
        depth_range_max.data_ptr<scalar_t>(),
        depth_dim,
        binary_mask.data_ptr<scalar_t>(),
        density.data_ptr<scalar_t>(),
        cam_fwd.data_ptr<scalar_t>(),
        render_mode1,
        depth_scale,
        rays_o.data_ptr<scalar_t>(),
        rays_d.data_ptr<scalar_t>(),
        render_segment, C, bound, render_alpha, debug_x, debug_y, density_scale, cumulative_weight,
        segmentation_bitfield.data_ptr<uint8_t>(),
        //Debug params
        (const ivec2<int>*)resolution.data_ptr<int>(), cams.data_ptr<scalar_t>(), 
        (const vec2<scalar_t>*)focal_lengths.data_ptr<scalar_t>(), 
        (const vec2<scalar_t>*)screen_centers.data_ptr<scalar_t>()
    );
    }));
}

template <typename scalar_t>
__global__ void kernel_is_voxel_segmented_batch(
    const uint32_t n_samples,
    const vec3<scalar_t>* __restrict__ xyzs,
    const uint8_t* __restrict__ segmentation_bitfield,
    const uint32_t C,
    const uint32_t bound,
    const uint32_t grid_size,
    bool* __restrict__ is_segmented_mask, //Output array
    int* __restrict__ voxel_indices
)
{
    const uint32_t index = threadIdx.x + blockIdx.x * blockDim.x;
    if(index >= n_samples) return;

    //For each sample point, call the  helpere function
    is_segmented_mask[index] = is_voxel_segmented(xyzs[index], segmentation_bitfield, C, bound, grid_size);

    const vec3<scalar_t> pos = xyzs[index];
    const uint32_t mip = clamp(mip_from_pos(pos.x, pos.y, pos.z, C), (uint32_t)0, (uint32_t)C -1);
    const vec3<float> pos_float = vec3<float>{(float)pos.x, (float)pos.y, (float)pos.z};
    const uint32_t grid_idx = cascaded_grid_idx_at(pos_float, mip, bound, grid_size);


    voxel_indices[index] = grid_idx + grid_mip_offset(mip, grid_size);
}

void is_voxel_segmented_batch(const uint32_t n_elements, const at::Tensor& xyzs, const at::Tensor& segmentation_bitfield, const int C, const int bound, const uint32_t grid_size, 
                              at::Tensor& is_segmented_mask, at::Tensor& voxel_indices
)
{
    static constexpr uint32_t N_THREAD = 256;

     AT_DISPATCH_FLOATING_TYPES(
     xyzs.scalar_type(), "is_voxel_segmented_batch", ([&] {
        kernel_is_voxel_segmented_batch<<<div_round_up(n_elements, N_THREAD), N_THREAD>>>(n_elements,  
        (const vec3<scalar_t>*)xyzs.data_ptr<scalar_t>(),
        segmentation_bitfield.data_ptr<uint8_t>(),
        C,
        bound,
        grid_size,
        is_segmented_mask.data_ptr<bool>(),
        voxel_indices.data_ptr<int>()
    );
    }));
}

template<typename scalar_t>
__global__ void kernel_get_voxel_indices_batch(
    const uint32_t n_samples,
    const vec3<scalar_t>* __restrict__ xyzs,
    const uint32_t C, //cascade
    const uint32_t bound,
    const uint32_t grid_size,
    int* __restrict__ voxel_indices,
    scalar_t* __restrict__ voxel_poses
)
{
    const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n_samples) return;

    //Get the position for the current sample
    const vec3<scalar_t> pos = xyzs[i];
    const uint32_t mip = clamp(mip_from_pos(pos.x, pos.y, pos.z, C), (uint32_t)0, (uint32_t)C -1);
    const vec3<float> pos_float = vec3<float>{(float)pos.x, (float)pos.y, (float)pos.z};
    const uint32_t grid_idx = cascaded_grid_idx_at(pos_float, mip, bound, grid_size);


    uint32_t voxel_idx = grid_idx + grid_mip_offset(mip, grid_size);

    voxel_indices[i] = (int)voxel_idx;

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

    voxel_poses[3*i] = voxel_pos.x;
    voxel_poses[3*i + 1] = voxel_pos.y;
    voxel_poses[3*i + 2] = voxel_pos.z;
}

void get_voxel_indices_batch(const uint32_t n_elements, const at::Tensor& xyzs, const int C, const int bound, const uint32_t grid_size, at::Tensor& voxel_indices, at::Tensor& voxel_pos
)
{
    static constexpr uint32_t N_THREAD = 128;

    AT_DISPATCH_FLOATING_TYPES(
        xyzs.scalar_type(), "get_voxel_indices_batch", ([&] {
        kernel_get_voxel_indices_batch<<<div_round_up(n_elements, N_THREAD), N_THREAD>>>(
            n_elements,
            (const vec3<scalar_t>*)xyzs.data_ptr<scalar_t>(),
            C,
            bound,
            grid_size, 
            voxel_indices.data_ptr<int>(),
            voxel_pos.data_ptr<scalar_t>() 
        );
        }));
}

template<typename scalar_t>
__global__ void kernel_get_mip_from_pos_batch(
    const uint32_t n_samples,
    const vec3<scalar_t>* __restrict__ xyzs,
    const uint32_t C,
    int* __restrict__ mips
)
{
    const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n_samples) return;

    const vec3<scalar_t >& pos = xyzs[i];
    
    mips[i] = mip_from_pos(pos.x, pos.y, pos.z, C);

}


void get_mip_from_pos_batch(const uint32_t n_elements, const at::Tensor& xyzs, const uint32_t C, at::Tensor& mips)
{
    static constexpr uint32_t N_THREAD = 256;

    AT_DISPATCH_FLOATING_TYPES(
        xyzs.scalar_type(), "get_mip_from_pos_batch", ([&] {
            kernel_get_mip_from_pos_batch<<<div_round_up(n_elements, N_THREAD), N_THREAD>>>(
                n_elements,
                (const vec3<scalar_t>*)xyzs.data_ptr<scalar_t>(),
                C,
                mips.data_ptr<int>()
            );
        }));
}

template<typename scalar_t>
__global__ void kernel_get_morton_indices_batch(
    const uint32_t n_samples,
    const vec3<scalar_t>* __restrict__ xyzs,
    const int* __restrict__ mips,
    const uint32_t C,
    const int bound,
    const uint32_t grid_size,
    int* __restrict__ grid_indices
)
{
    const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n_samples) return;

    const vec3<scalar_t>& pos = xyzs[i];
    const vec3<float> pos_float = {(float)pos.x, (float)pos.y, (float)pos.z};

    int mip = mips[i];
    grid_indices[i] = (int)cascaded_grid_idx_at(pos_float, mip, bound, grid_size);

}

void get_morton_indices_batch(const uint32_t n_elements, const at::Tensor& xyzs, const at::Tensor& mips, const uint32_t C, const int bound, const uint32_t grid_size, at::Tensor& grid_indices)
{
    static constexpr uint32_t N_THREAD = 256;

    AT_DISPATCH_FLOATING_TYPES(
        xyzs.scalar_type(), "get_grid_indices_batch", ([&]{
        kernel_get_morton_indices_batch<<<div_round_up(n_elements, N_THREAD), N_THREAD>>>(
            n_elements,
            (const vec3<scalar_t>*)xyzs.data_ptr<scalar_t>(),
            (const int*)mips.data_ptr<int>(),
            C,
            bound,
            grid_size,
            grid_indices.data_ptr<int>()
        );
        }));

}