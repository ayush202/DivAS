# DivAS: Interactive 3D Segmentation by Depth-Gated Voxel Aggregation

Official code for **DivAS** (Depth-interactive Voxel Aggregation Segmentation), accepted at TMLR.

[Paper (OpenReview)](https://openreview.net/forum?id=GF9wFsdCqn) | [Project page: TODO] | [Video: TODO]

DivAS lifts 2D Segment Anything (SAM) masks into 3D without any training or optimization. You click on a few views of a reconstructed scene, the masks are refined with rendered depth, and the evidence from a small set of anchor views is fused into a voxel grid. The same interaction and fusion skeleton runs on two backbones, NeRF (Instant-NGP style, this repo) and 2D Gaussian Splatting. Only the depth signal from the renderer and the occupancy prior differ between them.

This code is built on top of [torch-ngp](https://github.com/ashawkey/torch-ngp) by Jiaxiang Tang. The 2DGS backbone is a modified copy of [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting).

## Installation

Tested on Linux with an NVIDIA GPU (RTX 3090, 24 GB), with the following toolchain:

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 |
| Python | 3.10 |
| PyTorch | 2.0.1 (cu118) |
| CUDA toolkit (`nvcc`) | 11.8 |
| gcc / g++ | 11.5.0 |
| COLMAP | 3.11 with CUDA, in the separate `colmap` environment (data pre-processing only) |

Both backbones run in the same conda environment, `divas`. The data pre-processing runs in a second environment, `colmap` (step 3). Several CUDA extensions are compiled locally, so the CUDA toolkit in the environment must match the CUDA version that PyTorch was built with. Run all commands from the repository root.

### 1. Environment and Python packages

```bash
git clone https://github.com/ayush202/DivAS.git
cd DivAS

conda create -n divas python=3.10 -y
conda activate divas

# CUDA 11.8 toolkit (nvcc) inside the environment, used to build the extensions
conda install -c nvidia/label/cuda-11.8.0 cuda-toolkit -y

# PyTorch 2.0.1 and torchvision for CUDA 11.8, before the other packages
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# The other Python packages, including Segment Anything
pip install -r requirements.txt
```

`requirements.txt` lists the packages that DivAS imports, pinned to the versions we tested. Some notes:
* Install PyTorch first, as above. Otherwise pip takes `torch` from PyPI, which is not the CUDA 11.8 build.
* Segment Anything is installed from its GitHub repository at a fixed commit, so `git` must be available.
* NumPy stays below 2.0, since PyTorch 2.0.1 is built against NumPy 1.x.
* `setuptools` is pinned to 78.1.1. PyTorch 2.0.1 imports `pkg_resources` when it builds the CUDA extensions, and newer setuptools releases no longer ship it (`ModuleNotFoundError: No module named 'pkg_resources'`).
* We use `opencv-python-headless`, which needs no display libraries.

### 2. Compiler

The host compiler has to be one that your CUDA toolkit supports. `nvcc` 11.8 rejects gcc 12 and newer, so use gcc and g++ 11 (we tested 11.5.0). It is a system package, so install it outside the conda environment. On Ubuntu:

```bash
sudo apt install gcc-11 g++-11
```

Before you build an extension, activate the environment and set the following variables (again in every new shell):

```bash
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export CUDAHOSTCXX=/usr/bin/g++-11
ln -s $CONDA_PREFIX/lib $CONDA_PREFIX/lib64      # only once, ignore "File exists" if repeated
```

`nvcc --version` and `python -c "import torch; print(torch.version.cuda)"` should both report 11.8. If no GPU is visible while you build, PyTorch compiles for every architecture it supports, which is slow. In that case also set the compute capability of your GPU, for example `export TORCH_CUDA_ARCH_LIST=8.6` for an RTX 3090.

### 3. Pre-processing environment (COLMAP)

The data pre-processing runs in its own environment, `colmap`, with its own Python. DivAS itself runs in `divas`:

| Environment | Used for |
|---|---|
| `colmap` | For some commands in [Dataset pre-processing](#dataset-pre-processing) |
| `divas` | Everything else: building the extensions, training, the GUI and the evaluation |

```bash
conda create -n colmap -c conda-forge --override-channels python=3.10 "colmap=3.11.1=gpu*" numpy=1.26.3 "pillow>=9.0,<13" -y
conda activate colmap
python -m pip install opencv-python-headless==4.11.0.86
colmap -h | head -n 2        # should name COLMAP 3.11.1 "with CUDA"
conda activate divas         # back to the DivAS environment
```

* We ran COLMAP 3.11.0.dev0 with CUDA, built from source at commit `5a22be34`. The CUDA build of COLMAP 3.11.1 from conda-forge is the closest packaged release. A new COLMAP run gives camera poses that differ slightly from ours, so the numbers can differ slightly from the paper.
* Keep COLMAP out of `divas`. Its CUDA build would replace the CUDA 11.8 runtime libraries of that environment.
* conda picks the CUDA variant (11.8 or 12.6) that your NVIDIA driver supports.
* Stay below COLMAP 3.12, which renamed the `SiftMatching` options that `scripts/colmap2nerf.py` passes.
* Install `opencv-python-headless`, not `opencv-python`. Importing `opencv-python` changes the Qt plugin path, and the COLMAP process started by `scripts/colmap2nerf.py` then aborts.

### 4. CUDA extensions

Build `shencoder` (torch-ngp direction encoder), `raymarching` (torch-ngp ray marching, extended by DivAS) and `segmentation` (the DivAS fusion kernels) with the same four steps:

```bash
for ext in shencoder raymarching segmentation; do
    cd $ext
    chmod +x clean_compilation.sh
    ./clean_compilation.sh                # removes old *.so, build/ and *.egg-info
    python setup.py build_ext --inplace
    pip install --no-build-isolation .
    cd ..
done
```

`clean_compilation.sh` deletes files relative to the current directory, so always run it from inside the extension folder. We use `--no-build-isolation` because the build scripts import `torch`, which is missing from pip's isolated build environment. Rebuild an extension (all four steps) after you change any of its `.cu`, `.h` or `.cpp` files.

The 2DGS backbone also needs two extensions from `2d-gaussian-splatting/submodules/`: the surfel rasterizer `diff-surfel-rasterization` (with the DivAS depth maps added to its forward pass) and `simple-knn`. Both are imported from `site-packages`, so `pip install` is enough:

```bash
cd 2d-gaussian-splatting/submodules/diff-surfel-rasterization
chmod +x clean_compilation.sh
./clean_compilation.sh                    # removes old *.so, build/ and *.egg-info
pip install --no-build-isolation .
cd ../simple-knn
rm -rf build *.egg-info                   # simple-knn has no clean_compilation.sh
pip install --no-build-isolation .
cd ../../..
```

The `segmentation` kernels read the rasterizer's depth maps by channel index. If you change the depth maps in `cuda_rasterizer/forward.cu` or `auxiliary.h`, rebuild `diff-surfel-rasterization` and `segmentation` together.

#### Grid encoder variants (LLFF vs. Mip-NeRF 360)

The two dataset types use different versions of the hash grid encoder. They differ in the CUDA kernel signature (the Mip-NeRF 360 version takes an extra `max_level` argument) and in the Python wrapper `grid.py`, so the two cannot be mixed.

| Dataset type | Source folder |
|---|---|
| LLFF (forward-facing) | `LLFF_encoder/gridencoder` |
| Mip-NeRF 360 (unbounded) | `MIP_encoder/gridencoder` |

Build **both** variants in place. They are not installed with pip, since `site-packages` could only hold one of them:

```bash
for enc in LLFF_encoder MIP_encoder; do
    cd $enc/gridencoder
    chmod +x clean_compilation.sh
    ./clean_compilation.sh
    python setup.py build_ext --inplace
    cd ../..
done
```

You do not need to set `PYTHONPATH` yourself. The launch scripts (`scripts/train_nerf.sh`, `scripts/run_gui_nerf.sh`, `scripts/run_gui_gs.sh` and `scripts/eval.py`) read `DATA_TYPE` and put the matching encoder folder, its in-place build and the repository root at the front of `PYTHONPATH`.

Notes:
* A wrong `DATA_TYPE` loads the wrong encoder, and the run fails with a kernel argument mismatch. `scripts/eval.py` checks `DATA_TYPE` against the `args.txt` of the NeRF workspace and stops with a clear message.
* Prebuilt `.so` files compiled for another Python version will not load. Always rebuild in a new environment.

### 5. Segment Anything checkpoint

DivAS uses the ViT-H model of SAM:

```bash
mkdir -p sam_ckpt
wget -P sam_ckpt https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

The GUI loads `sam_ckpt/sam_vit_h_4b8939.pth` from the repository root. The path is resolved from the location of `files/code_files/mygui.py`, so it does not depend on the folder you launch from.

### 6. Check the installation

From the repository root:

```bash
python -c "import torch, raymarching, segmentation, shencoder, diff_surfel_rasterization, simple_knn, segment_anything; print(torch.cuda.is_available())"
```

It should print `True`. An `ImportError` names the extension that still has to be built.

## Data

Download the scenes from their authors and place them next to the repository:

| Dataset | Download | Scenes used | Folder |
|---|---|---|---|
| LLFF | `nerf_llff_data.zip` from the [LLFF](https://drive.google.com/drive/folders/1cK3UDIJqKAAm7zyrxRYVFJ0BRMgrwhh4) | fern, flower, fortress, horns, leaves, orchids, trex | `../datasets/nerf_llff_data/<scene>` |
| Mip-NeRF 360 | `360_v2.zip` from the [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) | bonsai, counter, garden, kitchen, room | `../datasets/360_scenes/<scene>` |
| 360-USID | Follow the download instructions of the [AuraFusion360](https://github.com/kkennethwu/AuraFusion360_official) | carton, cone, cookie, newcone, plant, skateboard, sunflower | `../datasets/360-USID/<scene>` |

Ground-truth masks for the evaluation:
* **LLFF:** the masks of [NVOS](https://jason718.github.io/nvos/) (Neural Volumetric Object Selection, CVPR 2022), from the data link on its project page. NVOS annotates one view per scene, which we hold out from training.
* **Mip-NeRF 360:** the pseudo ground-truth masks and test views of [SANeRF-HQ](https://github.com/lyclyc52/SANeRF-HQ) (see [Mip-NeRF 360 scenes](#mip-nerf-360-scenes-both-backbones)).
* **360-USID:** our masks for the ten test views of each scene (see [360-USID scenes](#360-usid-scenes-2dgs-backbone)).

Each scene folder also needs an `example_test_views.json` that lists the held-out views, which are never used for training. [Dataset pre-processing](#dataset-pre-processing) describes how to make it and the extra folders that each backbone needs.

## Dataset pre-processing

Run every command in this section in the `colmap` environment from [step 3 of the installation](#3-pre-processing-environment-colmap), from the repository root unless stated otherwise:

```bash
conda activate colmap
```

Switch back with `conda activate divas` before training.

### LLFF scenes (NeRF backbone)

The NeRF backbone reads an Instant-NGP style `transforms.json`, which we build with a fresh COLMAP run on the quarter-resolution images (1008 x 756). Everything goes into a new folder `<scene>1` next to the original download, so the original scene folder is not changed.

Requirements:
* The original scenes from the [NeRF data release](https://github.com/bmild/nerf) in `../datasets/nerf_llff_data/<scene>`.
* `scripts/colmap2nerf.py`, an unchanged copy of the [Instant-NGP](https://github.com/NVlabs/instant-ngp) script at commit `66562143d03d4c921c1e592170eccaf19f27da90`. See also the Instant-NGP [dataset tips](https://github.com/NVlabs/instant-ngp/blob/master/docs/nerf_dataset_tips.md).

| Scene | `--aabb_scale` (also the NeRF `--bound`) |
|---|---|
| fern | 2 |
| fortress | 4 |
| horns | 8 |
| orchids | 4 |
| trex | 32 |

The flower and leaves scenes are used only with the 2DGS backbone, since the NeRF backbone fails to reconstruct them.

**1. Rename and downsample by 4 into `images_4`.** Run using divas environment. This keeps the original image names, which the NVOS ground-truth masks use (the header of the script explains why):

```bash
python scripts/process_llff_data.py ../datasets/nerf_llff_data/fern
```

It writes `fern1/images_4/` and `fern1/example_test_views.json`, which holds out the NVOS view.

**2. Run COLMAP and write `transforms.json`.** Run using colmap environment. Run it inside the new folder, with the `--aabb_scale` from the table (the header of `scripts/process_llff_data.py` lists what it runs):

```bash
DIVAS=$(pwd)        # repository root
cd ../datasets/nerf_llff_data/fern1
python $DIVAS/scripts/colmap2nerf.py \
    --images images_4 --run_colmap --colmap_matcher exhaustive \
    --aabb_scale 2 --overwrite
cd $DIVAS
```

**3. Write `transforms_val.json`** for the evaluation.Run using divas environment, with the held-out view only. Run it on the `fern1` folder from step 2:

```bash
python scripts/process_llff_data.py ../datasets/nerf_llff_data/fern1 --only val
```

Keep every frame in `transforms.json`. The NeRF loader removes the views listed in `example_test_views.json` from training and uses them for validation, and training stops with an error if that file is missing or lists a view the scene does not contain.

The resulting folder:

```
nerf_llff_data/fern1/
--- images_4/                 # 1008 x 756, original names
--- colmap.db
--- colmap_sparse/0/          # cameras.bin, images.bin, points3D.bin
--- colmap_text/
--- transforms.json           # all frames
--- transforms_val.json       # held-out frame only, read by the evaluation
--- example_test_views.json   # held-out NVOS view
```

Then train on `../datasets/nerf_llff_data/<scene>1` as described in [Training](#training).

### LLFF scenes (2DGS backbone)

The 2DGS backbone uses the standard preprocessing of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). It runs a fresh COLMAP reconstruction on the full-resolution images and undistorts them to a pinhole camera in a new folder `<scene>_undistorted`. Run under colmap environment. Run from the repository root:

```bash
DATA=../datasets/nerf_llff_data
SCENE=fern

mkdir -p $DATA/${SCENE}_undistorted/input
cp $DATA/${SCENE}/images/* $DATA/${SCENE}_undistorted/input/
python 2d-gaussian-splatting/convert.py -s $DATA/${SCENE}_undistorted
python scripts/process_llff_data.py $DATA/${SCENE} --out $DATA/${SCENE}_undistorted --only views

python scripts/downsample_images.py $DATA/${SCENE}_undistorted    # writes images_2/ and images_4/

# Remove what COLMAP needed only during the conversion
cd $DATA/${SCENE}_undistorted && rm -rf input distorted stereo run-colmap-geometric.sh run-colmap-photometric.sh && cd -
```

`convert.py` writes the undistorted `images/` and `sparse/0/` (PINHOLE), and keeps the original image names. The `process_llff_data.py` line writes `example_test_views.json` with the held-out NVOS view. `downsample_images.py` makes `images_2/` and `images_4/` with Pillow. The last line deletes the copy of the input images (`input/`), the distorted COLMAP model and its database (`distorted/`), and the dense-stereo setup that `image_undistorter` writes (`stereo/` and the two `run-colmap-*.sh` scripts). DivAS reads none of them, and the original images stay in `$DATA/${SCENE}`. The resulting folder:

```
nerf_llff_data/fern_undistorted/
--- images/                   # undistorted, full resolution
--- images_2/
--- images_4/
--- sparse/0/                 # cameras.bin, images.bin, points3D.bin (PINHOLE)
--- example_test_views.json   # held-out NVOS view
```

For **leaves**, COLMAP finds no good initial image pair, so we reuse the camera model of the LLFF release and only undistort. Copy the images into `input/` as above, then replace the `convert.py` line with:

```bash
mkdir -p $DATA/leaves_undistorted/distorted/sparse/0
cp $DATA/leaves/sparse/0/* $DATA/leaves_undistorted/distorted/sparse/0/
python 2d-gaussian-splatting/convert.py -s $DATA/leaves_undistorted --skip_matching
```

The other lines, including the clean-up, stay the same.

### Mip-NeRF 360 scenes (both backbones)

No conversion or undistortion is needed, and both backbones use the scene folder as downloaded. The NeRF loader reads the COLMAP model shipped with each scene (`sparse/0/`) and the matching `images_<downscale>/` folder (`images_4/` with `--downscale 4`). Only add an `example_test_views.json` in the same format to each scene folder.

The pseudo ground-truth masks and the image names of the test split are provided by the [SANeRF-HQ](https://github.com/lyclyc52/SANeRF-HQ) authors. Put the test view names in `example_test_views.json`, and the masks under `<dataset root>/eval_masks/<scene>/<object>/`, where `scripts/evaluate_seg.sh` reads them.

### 360-USID scenes (2DGS backbone)

360-USID is the benchmark released with [AuraFusion360](https://github.com/kkennethwu/AuraFusion360_official) (CVPR 2025). Its seven scenes (carton, cone, cookie, newcone, plant, skateboard, sunflower) are inward-facing 360-degree captures like the Mip-NeRF 360 scenes, and they are processed and run the same way. The paper evaluates them with the 2DGS backbone.

Download the scenes into `../datasets/360-USID/` following the instructions of the [AuraFusion360 repository](https://github.com/kkennethwu/AuraFusion360_official). Then download our evaluation masks from [Hugging Face](TODO) into `../datasets/360-USID/eval_masks/`. For each scene, `eval_masks/<scene>/` holds the ten test views as `<view>.png` (the image) and `<view>_mask.png` (the reference mask).

**1. Keep only the training views in the COLMAP model.** The `sparse/0` model of each scene registers both the views in `images/` and the object-removed views in `test_images/`. The 2DGS reader looks for every registered view in `images/`, so it stops with `FileNotFoundError` at the first `test_images/` view. The script keeps only the `images/` views in `sparse/0/images.bin` and saves the original model as `sparse/0_orig/`. The cameras, the points and the images are not changed:

```bash
python scripts/fix_usid_sparse.py ../datasets/360-USID
```

**2. Write `example_test_views.json`** for each scene from the mask file names. The script stops if a test view is not among the scene's images:

```bash
python scripts/make_usid_test_views.py ../datasets/360-USID
```

Train with `IMAGES="images"` in `scripts/train_gs.sh`, since 360-USID has no `images_4/` and the scenes are trained at the released resolution (960x540, plant 960x720). Use `DATA_TYPE="mip"` in `scripts/run_gui_gs.sh`. The slider values used for each scene are listed in the 360-USID hyperparameter table of the paper appendix. For the evaluation, the ground-truth folder of a scene is `eval_masks/<scene>/`, with no object subfolder.

## Training

Both training scripts hold out the views in the scene's test-view list (`example_test_views.json` by default) and never train on them. Run them from the repository root, in the `divas` environment (`conda activate divas`).

### NeRF backbone

```bash
bash scripts/train_nerf.sh
```

Edit the settings block at the top of the script before running:

| Variable | Meaning |
|---|---|
| `DATA_TYPE` | `llff` (forward-facing) or `mip` (Mip-NeRF 360). Selects the grid encoder and the scene flags |
| `LLFF_BOUND` | LLFF only. The scene's `--aabb_scale` from the pre-processing table |
| `EXPERIMENT_FOLDER` | Output folder (the `--workspace`) for the checkpoints and logs |
| `DATASET_FOLDER_ROOT`, `DATASET_SCENE` | The scene folder is `${DATASET_FOLDER_ROOT}/${DATASET_SCENE}`. For LLFF, use the `<scene>1` folder |
| `TEST_VIEWS` | Test-view list in the scene folder. The counter and room scenes have one per object, for example `example_test_flowerpot_views.json` |

`DATA_TYPE` sets the remaining flags. LLFF uses `--bound ${LLFF_BOUND} --downscale 1 --cuda_ray --fp16 --iters 25000`. Mip-NeRF 360 uses `--contract --bound 128 --downscale 4 --enable_cam_center --iters 20000`. The training log goes to `${EXPERIMENT_FOLDER}/log_ngp.txt` and the GPU usage to `${EXPERIMENT_FOLDER}/gpu_usage_log.csv`.

### 2DGS backbone

```bash
bash scripts/train_gs.sh
```

Edit the settings block at the top of the script before running:

| Variable | Meaning |
|---|---|
| `DATASET_FOLDER_ROOT`, `DATASET_SCENE` | The scene folder is `${DATASET_FOLDER_ROOT}/${DATASET_SCENE}`. For LLFF, use the `<scene>_undistorted` folder. For Mip-NeRF 360 and 360-USID, use the scene folder |
| `IMAGES` | Image folder: `images_4` for LLFF and Mip-NeRF 360, `images` for 360-USID |
| `TEST_VIEWS` | Test-view list in the scene folder, as for the NeRF backbone |
| `OUTPUT_DIR` | Output folder of the trained model |

The script runs the bundled `2d-gaussian-splatting/train.py` with `--images ${IMAGES} --eval --test_split_json ${TEST_VIEWS}` for every data type, with the default 30000 iterations.

## Running the NeRF backbone

Launch the interactive segmentation GUI on a NeRF trained as in [Training](#training). Run from the repository root, with the environment from the Installation section active:

```bash
bash scripts/run_gui_nerf.sh      # starts the GUI application for the NeRF backbone
```

Edit the settings block at the top of the script before running:

| Variable | Meaning |
|---|---|
| `DATA_TYPE` | `llff` (forward-facing) or `mip` (Mip-NeRF 360). Selects the grid encoder and the scene flags |
| `LLFF_BOUND` | LLFF only. The `--bound` used in training: trex 32, fern 2, fortress 4, orchids 4, horns 8 |
| `EXPERIMENT_FOLDER` | Workspace of the trained NeRF (the `--workspace` used in training) |
| `DATASET_FOLDER_ROOT`, `DATASET_SCENE` | The scene folder is `${DATASET_FOLDER_ROOT}/${DATASET_SCENE}` |

`DATA_TYPE` sets the remaining flags. LLFF uses `--bound ${LLFF_BOUND} --downscale 1 --cuda_ray --fp16`. Mip-NeRF 360 uses `--contract --bound 128 --downscale 4 --enable_cam_center --enable_fibonacci_sphere`, where the Fibonacci sphere generates the anchor views. The script also writes the console output to `log.txt` and the GPU usage to `gpu_usage_log.csv`.

## Running the 2DGS backbone

Train a 2DGS model as in [Training](#training), then launch the GUI from the repository root:

```bash
bash scripts/run_gui_gs.sh        # starts the GUI application for the 2DGS backbone
```

Edit the settings block at the top of the script before running:

| Variable | Meaning |
|---|---|
| `DATA_TYPE` | `llff`, or `mip` for Mip-NeRF 360 and 360-USID. LLFF adds `--enable_centroid`. Mip-NeRF 360 adds `--enable_fibonacci_sphere --enable_centroid`, so the anchor views come from the Fibonacci sphere |
| `EXPERIMENT_FOLDER` | 2DGS output folder of the trained scene (the one with `point_cloud/` and `cameras.json`) |
| `DATASET_FOLDER_ROOT`, `DATASET_SCENE` | The scene folder is `${DATASET_FOLDER_ROOT}/${DATASET_SCENE}`. For LLFF, use the undistorted scene folder the model was trained on, for example `horns_undistorted` |

The script runs `files/code_files/mygui.py` with `--backbone 2dgs`. The GUI imports the NeRF code at startup, so the script also puts a grid encoder on `PYTHONPATH`. The encoder is not used for rendering, and either variant works. The 2DGS renderer is loaded from the bundled `2d-gaussian-splatting/` folder. Set `GS2D_ROOT` to use a different copy. The console output goes to `${EXPERIMENT_FOLDER}/log_${DATASET_SCENE}.txt` and the GPU usage to `gpu_usage_log.csv`.

## GUI usage

`scripts/run_gui_nerf.sh` and `scripts/run_gui_gs.sh` open the same interface, with the rendered view on the left and the control panel on the right. Recordings of complete sessions are on the project page.

### Viewpoint control

| Control | Action |
|---|---|
| `left drag` | Orbit the camera. In a centroid view, the orbit stays centered on its part |
| `right drag` | Pan (move the orbit center). Disabled in the centroid views of the 2DGS backbone |
| `mouse wheel` | Zoom |
| `Yaw`, `Pitch`, `Distance` sliders | Set the camera directly. `Yaw` and `Pitch` are shown for the NeRF backbone only |
| `Fibonacci next view`, `Fibonacci prev view` | `DATA_TYPE=mip` only. Step through the anchor-view candidates on the Fibonacci sphere |
| `Top-5 Fibonacci views` | Checked (default): the five top-ranked candidates. Unchecked: all twelve, useful when the object is hidden in the top five |

The camera is frozen while you add points (see `add points` below).

### Prompt control

| Control | Action |
|---|---|
| `add points` | Enter point mode. The camera freezes and the button reads `select image`. Press it again to leave point mode and move the camera |
| `left click` | In an anchor view: mark a part of the object (blue dot). With the 2DGS backbone, an orange box shows the region its centroid view will cover. In a centroid view: add a positive prompt (blue) |
| `Use Negative Prompts` | Centroid views, point mode only. While checked, left clicks add negative prompts (red) |
| `right click` | Remove the nearest marker or prompt within 15 pixels, including prompts projected from earlier views (green, removed from this view only) |
| `remove points` | Remove all markers or prompts of the current view |
| `Space` | Show or hide the SAM preview of the current prompts. Yellow is what SAM would add, cyan is the 3D mask fused so far |
| `Enter`, or `Finalize & Next View [Enter]` | Commit the view and open the next centroid view |
| `Stop Centroid Selection` / `Start Centroid Selection` | End or resume marking parts in anchor views. Ending it enables `Generate Views from Centroids` |
| `Generate Views from Centroids` | Build one zoomed centroid view per marked part and open the first one |

### Segmentation workflow

1. **Choose an anchor view** where the object is visible. For Mip-NeRF 360 and 360-USID, use `Fibonacci next view`. For LLFF, orbit/zoom to a good view with the mouse such that whole object is visible. Note, in case of LLFF you may need to select 2-3 anchor views like for horns scene to get full angular coverage of the object.
2. **Mark the parts.** Press `add points` and left-click each part of the object that should be covered. Press `add points` again to move to another anchor view if some parts are hidden, and mark them there.
3. **Generate the centroid views.** Press `Stop Centroid Selection`, then `Generate Views from Centroids`. The first centroid view opens.
4. **Prompt each centroid view.** If needed, first zoom with the wheel or orbit with `left drag`, for example to get around an occluder. Then press `add points`, click positive prompts on the parts that are not yet cyan, and negative prompts where the preview spills onto the background. Check the result with `Space`.
5. **Commit with `Enter`.** SAM runs with the prompts, the depth-refined mask is fused into the voxel grid, and the cyan overlay is updated before the next centroid view opens. The prompts are also projected into the later views (green). Press `Enter` without prompts to skip a view whose part is already cyan. A view without positive prompts, or whose SAM mask scores below 0.5, is not fused.
6. **Finish.** After the last centroid view, the console prints `All anchor views processed!` and the prompt controls are locked. Restart the GUI for a new object.
7. **Tune the result (2DGS backbone).** Set the four sliders while you inspect the rendered mask, then press `Render Segment`. It re-runs the fusion over the committed views with the new values, without running SAM again.
8. **Save.** `Save Segmentation Data` writes `<workspace>/checkpoints/segmentation_data.pt`, which [Evaluation](#evaluation) reads.

### Sliders (2DGS backbone)

| Slider | Paper symbol | Default (LLFF / Mip-NeRF 360) | Effect |
|---|---|---|---|
| `base_tolerance_multiplier` | $\gamma$ | 1.0 / 1.0 | Depth tolerance around the rendered surface, in voxel sizes. Larger values give fuller masks but more leakage behind the object |
| `see_through_gap` | $\gamma_\text{ST}$ | 2.0 / 1.5 | Gate for thin parts seen against empty space, relative to the camera-to-target distance. Large values admit far-side leakage, very small values lose thin parts at oblique angles |
| `percent_covered_threshold` | $\rho_\text{cover}$ | 0.5 / 0.5 | Fraction of a voxel's footprint that must lie inside the mask on the thin-structure path. Lower values recover thinner parts |
| `surfel_coverage` | $\tau_\kappa$ | 0.5 / 0.5 | Coverage a surfel needs to be kept in the final mask. Smaller values give broader masks, larger values a sharper boundary but possible holes |

The values used for each scene in the paper are listed in the per-scene hyperparameter tables of the appendix. The NeRF backbone has no sliders.

## Evaluation

Evaluation has two steps. First render binary masks from a saved segmentation, then compare them with the ground-truth masks.

### 1. Generate masks from a saved segmentation

In the GUI, press **Save Segmentation Data** once the segmentation is finished. This writes `<workspace>/checkpoints/segmentation_data.pt`. Then render the masks with the NeRF or the 2DGS backbone:

```bash
python scripts/eval.py                          # NeRF backbone (default)
python scripts/eval.py --backbone 2dgs          # 2DGS backbone
```

`eval.py` sets `PYTHONPATH` itself from `DATA_TYPE`, the same way the GUI scripts do. The masks are written to `<workspace>/results/` as `<view name>_mask.png`.

Edit the block at the top of `scripts/eval.py` before the first run:

| Variable | Meaning |
|---|---|
| `DATASET_PATH` | Scene folder, for example `../datasets/nerf_llff_data/horns` |
| `NERF_WORKSPACE`, `GS_WORKSPACE` | Workspace of the trained model (the folder you passed as `--workspace` to the GUI) |
| `NERF_H`, `NERF_W`, `GS_H`, `GS_W` | Output resolution of the rendered masks. Set them to the resolution you evaluate at |
| `NERF_MASK_THRESHOLD`, `GS_MASK_THRESHOLD` | Threshold used to binarize the rendered mask (0.1 by default for both) |
| `DATA_TYPE` | `llff` or `mip`. Selects the grid encoder. Can also be given as `--data_type` |
| `CUMULATIVE_WEIGHT` | NeRF only: the accumulated ray weight |

### 2. Compute the IoU

**Mip-NeRF 360 scenes (mIoU over all test views).** Use `scripts/evaluate_seg.sh`:

```bash
bash scripts/evaluate_seg.sh
```

It runs `files/code_files/evaluate_multiview.py` on every `*_mask*` file in `${EXPERIMENT_FOLDER}/results/` and compares it with the ground-truth mask of the same file name in the ground-truth folder. It prints the IoU and pixel accuracy of each view, then the mean, standard deviation, minimum and maximum over all views. Set these at the top of the script:

| Variable | Meaning |
|---|---|
| `EXPERIMENT_FOLDER` | Workspace you passed to `scripts/eval.py` (its `results/` folder holds the predicted masks) |
| `DATASET_FOLDER_ROOT`, `DATASET_SCENE` | Ground-truth masks are read from `${DATASET_FOLDER_ROOT}/eval_masks/${DATASET_SCENE}/<object>/` |
| `--gt_dir` | The `<object>` folder for the segmented object, for example `table_without_vase` for garden |

Add `--down` to the `evaluate_multiview.py` call to evaluate at the prediction resolution instead of the ground-truth resolution.

**Single view (LLFF / NVOS).** Compare a predicted mask with the ground-truth mask of the same view:

```bash
python files/code_files/evaluate_nvos.py --pred "<pred_mask image>.png" --gt "<gt_mask>.png"
```

The script reports the IoU and the pixel accuracy. A pixel counts as foreground if its value is above 128, so both masks should be 8-bit images with the object in white.

If the two masks have different resolutions, the default is to upsample the prediction (nearest neighbor) to the ground-truth resolution and evaluate there. Add `--down` to downsample the ground truth to the prediction resolution instead:

```bash
python files/code_files/evaluate_nvos.py --pred "<pred_mask image>.png" --gt "<gt_mask>.png" --down
```

For LLFF, `--gt` is the NVOS mask of the held-out view (see [Data](#data)).

TODO: add the commands that reproduce the paper tables.

## Notes

* SAM mask 1 (the middle of the three multimask outputs) is used for both the preview and the fusion. A view whose mask 1 scores below 0.5 is not fused.

## Citation

```bibtex
@article{pande2026divas,
  title   = {{DivAS}: Interactive {3D} Segmentation via Depth-Gated Voxel Aggregation},
  author  = {Ayush Pande and Mayank Vatsa},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=GF9wFsdCqn}
}
```

## Acknowledgements

We thank the authors of the following projects for releasing their code and data.

Code:
* [torch-ngp](https://github.com/ashawkey/torch-ngp), the base of the NeRF backbone, and [Instant-NGP](https://github.com/NVlabs/instant-ngp), from which `scripts/colmap2nerf.py` is taken.
* [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting), the base of the 2DGS backbone, and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), whose `convert.py` pre-processing we use.
* [Segment Anything](https://github.com/facebookresearch/segment-anything), which predicts the 2D masks.
* [SANeRF-HQ](https://github.com/lyclyc52/SANeRF-HQ), for the Mip-NeRF 360 data loader, the proposal sampler for unbounded scenes and the format of the held-out view lists.
* [SAGA](https://github.com/Jumpat/SegAnyGAussians), from which the orbit camera of the 2DGS GUI is adapted.

Data:
* [LLFF](https://github.com/Fyusion/LLFF), with the scenes from the [NeRF](https://github.com/bmild/nerf) data release.
* [Mip-NeRF 360](https://jonbarron.info/mipnerf360/).
* [360-USID](https://github.com/kkennethwu/AuraFusion360_official), released with AuraFusion360.
* [NVOS](https://jason718.github.io/nvos/), for the LLFF ground-truth masks, and [SANeRF-HQ](https://github.com/lyclyc52/SANeRF-HQ), for the Mip-NeRF 360 pseudo ground-truth masks.

## License

See `LICENSE`. (TODO: confirm that the DivAS additions use a compatible license.)
