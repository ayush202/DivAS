# DivAS: Interactive 3D Segmentation by Depth-Gated Voxel Aggregation

Official code for **DivAS** (Depth-interactive Voxel Aggregation Segmentation), accepted at TMLR.

[Paper (OpenReview)](https://openreview.net/forum?id=GF9wFsdCqn) | [Project page: TODO] | [Video: TODO]

DivAS lifts 2D Segment Anything (SAM) masks into 3D without any training or optimization. You click on a few views of a reconstructed scene, the masks are refined with rendered depth, and the evidence from a small set of anchor views is fused into a voxel grid. The same interaction and fusion skeleton runs on two backbones, NeRF (Instant-NGP style, this repo) and 2D Gaussian Splatting. Only the depth signal from the renderer and the occupancy prior differ between them.

This code is built on top of [torch-ngp](https://github.com/ashawkey/torch-ngp) by Jiaxiang Tang. The original torch-ngp README is kept as `readme.md`.

## Repository layout

| Path | What it contains |
|---|---|
| `files/code_files/mygui.py` | Interactive GUI (DearPyGui) and the segmentation loop |
| `files/code_files/render_adapter.py` | Renderer adapters for NeRF (`TorchNGPRenderAdapter`) and 2DGS (`GaussianSplattingRenderAdapter`) |
| `files/code_files/helper.py` | Argument parser, I/O, depth-weighted SAM mask utilities |
| `files/code_files/sam.py`, `async_sam.py` | SAM wrapper and asynchronous mask requests |
| `files/utils.py`, `files/renderer.py`, `files/provider.py` | Trainer, ray marching interface, dataset loading (extended from torch-ngp) |
| `segmentation/` | CUDA extension with the voxel fusion kernels (`src/segmentation.cu`) |
| `scripts/` | Launch scripts for training, the GUI, and evaluation |

## Installation

Tested on Linux with an NVIDIA GPU (RTX 3090, 24 GB), with the following toolchain:

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 |
| Python | 3.10 |
| PyTorch | 2.0.1 (cu118) |
| CUDA toolkit (`nvcc`) | 11.8 |
| gcc / g++ | 11.5.0 |

The NeRF path needs a CUDA toolkit that matches your PyTorch build, since several extensions are compiled locally.

```bash
git clone <this repo>
cd DivAS

conda create -n divas python=3.10 -y
conda activate divas

# Install PyTorch for your CUDA version first, then the rest
pip install -r requirements_divas_nerf.txt

# Build the CUDA extensions (see "Grid encoder variants" below for gridencoder)
pip install --no-build-isolation ./raymarching
pip install --no-build-isolation ./shencoder
pip install --no-build-isolation ./freqencoder
pip install --no-build-isolation ./segmentation   # DivAS fusion kernels

# Segment Anything
pip install git+https://github.com/facebookresearch/segment-anything.git
mkdir -p dependencies/sam_ckpt
wget -P dependencies/sam_ckpt https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

`requirements_divas_nerf.txt` currently contains a local path for `gridencoder` (`file:///DATA/...`). Remove that line before use, since the grid encoder is built separately (next section). (TODO: clean this file.)

The extensions are compiled with `nvcc` and `g++`, so both must be on your `PATH`, and the CUDA toolkit version must match the one PyTorch was built with (`nvcc --version` vs `python -c "import torch; print(torch.version.cuda)"`).

**Compiler requirements.** The host compiler has to be one that your CUDA toolkit supports. With PyTorch 2.0.1 and CUDA 11.8 (our setup), use **gcc and g++ 11** (tested with 11.5.0 on Ubuntu 24.04). The `apt` commands below run outside the conda environment, since they install system packages. The `conda install` command runs inside the activated environment. Newer versions (12 and above) are rejected by `nvcc` 11.8. On Ubuntu:

```bash
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export CUDAHOSTCXX=/usr/bin/g++-11
ln -s $CONDA_PREFIX/lib $CONDA_PREFIX/lib64      # only once, ignore "File exists" if repeated
echo $CUDA_HOME
```
We use `--no-build-isolation` because the build scripts import `torch`, which is missing from pip's isolated build environment.

### Grid encoder variants (LLFF vs. Mip-NeRF 360)

The two dataset types use different versions of the hash grid encoder. They differ in the CUDA kernel signature (the Mip-NeRF 360 version takes an extra `max_level` argument) and in the Python wrapper `grid.py`, so the two cannot be mixed. Both install under the same package names (`gridencoder` and `_gridencoder`), which means **only one variant can be installed at a time**. Switch variants by uninstalling the current one and rebuilding.

| Dataset type | Source folder |
|---|---|
| LLFF (forward-facing) | `LLFF_encoder/gridencoder` (identical to the top-level `gridencoder/`) |
| Mip-NeRF 360 (unbounded) | `MIP_encoder/gridencoder` |

**LLFF scenes**

```bash
pip uninstall -y gridencoder          # skip if nothing is installed
cd LLFF_encoder/gridencoder
chmod +x clean_compilation.sh
./clean_compilation.sh                # removes old *.so, build/ and *.egg-info
python setup.py build_ext --inplace
pip install --no-build-isolation .
cd ../..
export PYTHONPATH=$(pwd)/LLFF_encoder:$(pwd)
```

**Mip-NeRF 360 scenes**

```bash
pip uninstall -y gridencoder
cd MIP_encoder/gridencoder
chmod +x clean_compilation.sh
./clean_compilation.sh
python setup.py build_ext --inplace
pip install --no-build-isolation .
cd ../..
export PYTHONPATH=$(pwd)/MIP_encoder:$(pwd)
```

Notes:
* Run `clean_compilation.sh` from inside the `gridencoder` folder. It deletes `*.so`, `build/` and `*.egg-info` relative to the current directory.
* `pip install .` already compiles the extension, so a separate `python setup.py build_ext --inplace` is not needed.
* Put the encoder folder *before* the repository root in `PYTHONPATH`, as shown. The repository root also contains a `gridencoder/` folder (the LLFF version). If it comes first, Python loads its `grid.py` even when you installed the Mip-NeRF 360 kernel, and the call fails with an argument mismatch.
* Prebuilt `.so` files in these folders were compiled for other Python versions (3.8, 3.9 and 3.10) and will not load in a different interpreter. Always rebuild.

SAM is loaded from `./dependencies/sam_ckpt/sam_vit_h_4b8939.pth` relative to the directory you launch from, so run everything from the repository root.

### Python path

The scripts import the code as the `nerf` package, so the repository root has to be on `PYTHONPATH`:

```bash
export PYTHONPATH=$(pwd)
```

Do not point it at `./nerf`. That makes `import nerf` fail with `ModuleNotFoundError`, and it can also shadow other modules named `utils`.

## Data

LLFF scenes (`fern`, `flower`, `fortress`, `horns`, `leaves`, `orchids`, `room`, `trex`) are expected under `../datasets/nerf_llff_data/<scene>`. Mip-NeRF 360 scenes follow the same pattern. Each scene folder can include an `example_test_views.json` that lists held-out views.

TODO: add download links and the exact folder layout expected for 2DGS ("undistorted" LLFF folders).

## Running the NeRF backbone

**1. Train the radiance field** (a few minutes per LLFF scene):

```bash
python main_nerf.py ../datasets/nerf_llff_data/fern \
    --workspace experiments/fern/exp_1 \
    --test_view_path ../datasets/nerf_llff_data/fern/example_test_views.json \
    --bound 2 --iters 20000 --data_type llff --downscale 1 --cuda_ray --fp16
```

See `scripts/train_nerf.sh` for the full set of options used in the paper.

**2. Launch the interactive segmentation GUI** on the trained model. Run from the repository root, with `PYTHONPATH` set and the environment from the Installation section active:

```bash
bash scripts/run_gui_nerf.sh      # starts the GUI application for the NeRF backbone
```

Before running, set `EXPERIMENT_FOLDER`, `DATASET_FOLDER_ROOT` and `DATASET_SCENE` at the top of the script, and set `--bound` to the value for your scene (listed below). The script also writes the console output to `log.txt` and the GPU usage to `gpu_usage_log.csv`.

The script is a wrapper around the following call, which you can also run directly:

```bash
python files/code_files/mygui.py ../datasets/nerf_llff_data/fern \
    --workspace experiments/fern/exp_1 \
    --freeze_nerf --bound 2 --cuda_ray --fp16 \
    --data_type llff --enable_centroid \
    --test_view_path ../datasets/nerf_llff_data/fern/example_test_views.json \
    --downscale 1
```

Per-scene `--bound` values we used for LLFF: trex 32, fern 2, fortress 4, orchids 4, horns 8.

For Mip-NeRF 360 scenes, add `--contract --data_type mip`, use `--downscale 4`, and enable `--enable_fibonacci_sphere` for anchor view generation.

## Running the 2DGS backbone

Train a 2D Gaussian Splatting model on the scene with the 2DGS code (TODO: state the exact repo/commit and the training command), then:

```bash
python files/code_files/mygui.py <scene_dir> \
    --workspace <2dgs_output_dir> \
    --backbone 2dgs --data_type llff --enable_centroid
```

See `scripts/run_gui_gs.sh`.

## Using the GUI

TODO: short walkthrough with screenshots. Cover: choosing a view, positive and negative clicks, the SAM preview, committing a view, how anchor (centroid) views are generated, and exporting the segmented result.

## Evaluation

Evaluation has two steps. First render binary masks from a saved segmentation, then compare them with the ground-truth masks.

### 1. Generate masks from a saved segmentation

In the GUI, press **Save Segmentation Data** once the segmentation is finished. This writes `<workspace>/checkpoints/segmentation_data.pt`. Then render the masks with the NeRF or the 2DGS backbone:

```bash
export PYTHONPATH=$(pwd)           # repository root, needed by the evaluation code
python scripts/eval.py                          # NeRF backbone (default)
python scripts/eval.py --backbone 2dgs          # 2DGS backbone
```

Edit the block at the top of `scripts/eval.py` before the first run:

| Variable | Meaning |
|---|---|
| `DATASET_PATH` | Scene folder, for example `../datasets/nerf_llff_data/horns` |
| `NERF_WORKSPACE`, `GS_WORKSPACE` | Workspace of the trained model (the folder you passed as `--workspace` to the GUI) |
| `NERF_H`, `NERF_W`, `GS_H`, `GS_W` | Output resolution of the rendered masks. Set them to the resolution you evaluate at |
| `NERF_MASK_THRESHOLD`, `GS_MASK_THRESHOLD` | Threshold used to binarize the rendered mask (0.1 by default for both) |
| `DATA_TYPE`, `CUMULATIVE_WEIGHT` | NeRF only: dataset type (`llff` or `mip`) and the accumulated ray weight |

### 2. Compute the IoU

Compare a predicted mask with the ground-truth mask of the same view:

```bash
python files/code_files/evaluate_nvos.py --pred "<pred_mask image>.png" --gt "<gt_mask>.png"
```

The script reports the IoU and the pixel accuracy. A pixel counts as foreground if its value is above 128, so both masks should be 8-bit images with the object in white.

If the two masks have different resolutions, the default is to upsample the prediction (nearest neighbor) to the ground-truth resolution and evaluate there. Add `--down` to downsample the ground truth to the prediction resolution instead:

```bash
python files/code_files/evaluate_nvos.py --pred "<pred_mask image>.png" --gt "<gt_mask>.png" --down
```

TODO: add the download link and folder layout of the LLFF ground-truth masks, and the commands that reproduce the paper tables.

## Notes

* SAM mask 1 (the middle of the three multimask outputs) is used for segmentation. (TODO: confirm once the code is switched over.)

## Citation

```bibtex
@article{pande2026divas,
  title   = {DivAS: Interactive 3D Segmentation by Depth-Gated Voxel Aggregation},
  author  = {TODO},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=GF9wFsdCqn}
}
```

## Acknowledgements

This project builds on [torch-ngp](https://github.com/ashawkey/torch-ngp), [Instant-NGP](https://github.com/NVlabs/instant-ngp), [Segment Anything](https://github.com/facebookresearch/segment-anything), and [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting).

## License

See `LICENSE`. (TODO: confirm that the DivAS additions use a compatible license.)
