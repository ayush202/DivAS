#include <torch/extension.h>

#include "segmentation.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // utils
    m.def("sync_bitfields", &sync_bitfields, "sync_bitfields (CUDA)");
    // Segmentation
    m.def("mark_segmentation_grid_multi_scale", &mark_segmentation_grid_multi_scale, 
        "mark_segmentation_grid_multi_scale (CUDA)");
    m.def("mark_segmentation_grid_multi_scale_depth_range", &mark_segmentation_grid_multi_scale_depth_range, 
        "mark_segmentation_grid_multi_scale_depth_range (CUDA)");
    m.def("mark_segmentation_grid_gs", &mark_segmentation_grid_gs,
      "mark_segmentation_grid_gs (CUDA)");
    m.def("segmentation_grid_to_bitfield", &segmentation_grid_to_bitfield, "segmentation_grid_to_bitfield (CUDA)");
    m.def("active_to_bitfield", &active_to_bitfield, "active_to_bitfield (CUDA)");
    m.def("segmentation_bitfield_max_pool", &segmentation_bitfield_max_pool, "segmentation_bitfield_max_pool (CUDA)");
    m.def("surfel_footprint_coverage", &surfel_footprint_coverage, "surfel_footprint_coverage (CUDA)");
    m.def("surfel_footprint_coverage_gather", &surfel_footprint_coverage_gather, "surfel_footprint_coverage_gather (CUDA)");
    m.def("build_background_candidates", &build_background_candidates,"build_background_candidates (CUDA)");
    m.def("add_background_splats", &add_background_splats,"add_background_splats (CUDA)");
    // infer
    
}