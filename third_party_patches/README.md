# Vendored 2DGS code

`2d-gaussian-splatting/` is a copy of the upstream repositories listed in `upstream_commits.txt`,
with the DivAS changes applied. The nested git metadata was removed so that the code is stored in
this repository.

| File | Contents |
|---|---|
| `upstream_commits.txt` | Upstream URL and commit of each vendored repository |
| `2d-gaussian-splatting.patch` | DivAS changes to 2d-gaussian-splatting (5 files, +53/-7) |
| `diff-surfel-rasterization.patch` | DivAS changes to the rasterizer (8 files, +225/-13), including `compute_depth_maps` |

New files that are not in the patches:

* `2d-gaussian-splatting/utils/__init__.py` (empty, makes `utils` a package)
* `2d-gaussian-splatting/submodules/diff-surfel-rasterization/clean_compilation.sh` (removes build outputs)

`simple-knn` and `glm` are unchanged.

To reproduce the vendored copy, clone each repository at the listed commit and run
`git apply <patch>` inside it.
