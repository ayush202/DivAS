import os
import cv2
import glob
import json
from cv2 import transform
import tqdm
import time
import numpy as np
from scipy.spatial.transform import Slerp, Rotation

import trimesh

import torch
from torch.utils.data import DataLoader

from .utils import get_rays
from .colmap_utils import *


# ref: https://github.com/NVlabs/instant-ngp/blob/b76004c8cf478880227401ae763be4c02f80b62f/include/neural-graphics-primitives/nerf_loader.h#L50
def nerf_matrix_to_ngp(pose, scale=0.33, offset=[0, 0, 0]):
    # for the fox dataset, 0.33 scales camera radius to ~ 2
    new_pose = np.array([
        [pose[1, 0], -pose[1, 1], -pose[1, 2], pose[1, 3] * scale + offset[0]],
        [pose[2, 0], -pose[2, 1], -pose[2, 2], pose[2, 3] * scale + offset[1]],
        [pose[0, 0], -pose[0, 1], -pose[0, 2], pose[0, 3] * scale + offset[2]],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    return new_pose


def visualize_poses(poses, size=0.1):
    # poses: [B, 4, 4]

    axes = trimesh.creation.axis(axis_length=4)
    box = trimesh.primitives.Box(extents=(2, 2, 2)).as_outline()
    box.colors = np.array([[128, 128, 128]] * len(box.entities))
    objects = [axes, box]

    for pose in poses:
        # a camera is visualized with 8 line segments.
        pos = pose[:3, 3]
        a = pos + size * pose[:3, 0] + size * pose[:3, 1] + size * pose[:3, 2]
        b = pos - size * pose[:3, 0] + size * pose[:3, 1] + size * pose[:3, 2]
        c = pos - size * pose[:3, 0] - size * pose[:3, 1] + size * pose[:3, 2]
        d = pos + size * pose[:3, 0] - size * pose[:3, 1] + size * pose[:3, 2]

        dir = (a + b + c + d) / 4 - pos
        dir = dir / (np.linalg.norm(dir) + 1e-8)
        o = pos + dir * 3

        segs = np.array([[pos, a], [pos, b], [pos, c], [pos, d], [a, b], [b, c], [c, d], [d, a], [pos, o]])
        segs = trimesh.load_path(segs)
        objects.append(segs)

    trimesh.Scene(objects).show()

def normalize(v):
    """Normalize a vector"""
    return v / (np.linalg.norm(v) + 1e-10)

def rotmat(a, b):
	a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
	v = np.cross(a, b)
	c = np.dot(a, b)
	# handle exception for the opposite direction input
	if c < -1 + 1e-10:
		return rotmat(a + np.random.uniform(-1e-2, 1e-2, 3), b)
	s = np.linalg.norm(v)
	kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
	return np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2 + 1e-10))

def center_poses(poses, pts3d=None, enable_cam_center=False):

    if pts3d is None or enable_cam_center:
        center = poses[:, :3, 3].mean(0)
    else:
        center = pts3d.mean(0)
        
    
    up = normalize(poses[:, :3, 1].mean(0)) # (3)
    R = rotmat(up, [0, 0, 1])
    R = np.pad(R, [0, 1])
    R[-1, -1] = 1
    
    poses[:, :3, 3] -= center
    poses_centered = R @ poses # (N_images, 4, 4)



    # poses_centered = R.T @ poses_centered
    # poses_centered[:, :3, 3] += center
    transforms = {
        'center': center,
        'R': R,
    }

    if pts3d is not None:
        pts3d_centered = (pts3d - center) @ R[:3, :3].T
        # pts3d_centered = pts3d @ R[:3, :3].T - center
        return poses_centered, pts3d_centered, transforms
    


    return poses_centered, transforms



def rand_poses(size, device, radius=1, theta_range=[np.pi/3, 2*np.pi/3], phi_range=[0, 2*np.pi]):
    ''' generate random poses from an orbit camera
    Args:
        size: batch size of generated poses.
        device: where to allocate the output.
        radius: camera radius
        theta_range: [min, max], should be in [0, \pi]
        phi_range: [min, max], should be in [0, 2\pi]
    Return:
        poses: [size, 4, 4]
    '''
    
    def normalize(vectors):
        return vectors / (torch.norm(vectors, dim=-1, keepdim=True) + 1e-10)

    thetas = torch.rand(size, device=device) * (theta_range[1] - theta_range[0]) + theta_range[0]
    phis = torch.rand(size, device=device) * (phi_range[1] - phi_range[0]) + phi_range[0]

    centers = torch.stack([
        radius * torch.sin(thetas) * torch.sin(phis),
        radius * torch.cos(thetas),
        radius * torch.sin(thetas) * torch.cos(phis),
    ], dim=-1) # [B, 3]

    # lookat
    forward_vector = - normalize(centers)
    up_vector = torch.FloatTensor([0, -1, 0]).to(device).unsqueeze(0).repeat(size, 1) # confused at the coordinate system...
    right_vector = normalize(torch.cross(forward_vector, up_vector, dim=-1))
    up_vector = normalize(torch.cross(right_vector, forward_vector, dim=-1))

    poses = torch.eye(4, dtype=torch.float, device=device).unsqueeze(0).repeat(size, 1, 1)
    poses[:, :3, :3] = torch.stack((right_vector, up_vector, forward_vector), dim=-1)
    poses[:, :3, 3] = centers

    return poses


class NeRFDataset:
    def __init__(self, opt, device, type='train', downscale=1, n_test=10):
        super().__init__()
        
        self.opt = opt
        self.device = device
        self.type = type # train, val, test, traingui
        self.downscale = opt.downscale
        self.offset = opt.offset
        self.root_path = opt.path
        self.preload = opt.preload # preload data into GPU
        self.scale = opt.scale # camera radius scale to make sure camera are inside the bounding box.
        #self.offset = opt.offset # camera offset
        self.bound = opt.bound # bounding box half length, also used as the radius to random sample poses.
        self.fp16 = opt.fp16 # if preload, load into fp16.

        self.training = self.type in ['train', 'all', 'trainval']
        self.num_rays = self.opt.num_rays if self.training else -1

        # initialize error_map
        if self.training and self.opt.error_map:
            self.error_map = torch.ones([self.images.shape[0], 128 * 128], dtype=torch.float) # [B, 128 * 128], flattened for easy indexing, fixed resolution...
        else:
            self.error_map = None

        self.rand_pose = opt.rand_pose
        self.data_type = opt.data_type
        self.simple_norm = False if self.data_type in['mip', '3dfront'] else True # to control normalization in mip 360 dataset

        print(f'[INFO] Detected dataset type: {self.data_type}')

        #Load dataset based on type
        if self.data_type == 'llff':
            self._load_llff_dataset()
        elif self.data_type == 'mip':
            self._load_mip_dataset()
            
            if self.type == 'test':
                return #prevent running _finalize_data() function

            # Need to be rectified later
            '''if self.type == 'test':
                transform_path = os.path.join(self.root_path, 'transforms.json')

                if os.path.exists(transform_path):
                    with open(transform_path, "r") as f:
                        transform = json.load(f)
                        frames = transform['frames']
                
                else:
                    #Fallback: create dummy frames from the poses you loaded
                    frames = []
                    for i in range(len(self.poses)):
                        frames.append({'transform_matrix': self.poses[i].tolist()})
                    
                n_test = getattr(self.opt, 'n_test', 10)
                # choose two random poses, and interpolate between.
                f0, f1 = np.random.choice(frames, 2, replace=False)
                pose0 = nerf_matrix_to_ngp(np.array(f0['transform_matrix'], dtype=np.float32), scale=self.scale, offset=self.offset) # [4, 4]
                pose1 = nerf_matrix_to_ngp(np.array(f1['transform_matrix'], dtype=np.float32), scale=self.scale, offset=self.offset) # [4, 4]
                rots = Rotation.from_matrix(np.stack([pose0[:3, :3], pose1[:3, :3]]))
                slerp = Slerp([0, 1], rots)

                self.poses = []
                self.images = None # No images for the synthetic test views
                for i in range(n_test + 1):
                    ratio = np.sin(((i / n_test) - 0.5) * np.pi) * 0.5 + 0.5
                    pose = np.eye(4, dtype=np.float32)
                    pose[:3, :3] = slerp(ratio).as_matrix()
                    pose[:3, 3] = (1 - ratio) * pose0[:3, 3] + ratio * pose1[:3, 3]
                    self.poses.append(pose)
                
                self.poses = np.stack(self.poses, axis=0)
                print(f"[INFO] Interpolated {n_test + 1} test poses for colmap-mip dataset.")
                return # Skip further init'''

        elif self.data_type == '3dfront':
            self._load_3dfront_dataset()

            if self.type == 'test':
                return #prevent running _finalize_data() function

        else:
            raise NotImplementedError(f"Dataset type {self.data_type} not supported")
        
        #Convert to torch tensors
        self._finalize_data()
    

    def _load_llff_dataset(self):
        """Load LLFF dataset"""
        print(f'[INFO] Loading LLFF dataset')

        if os.path.exists(os.path.join(self.root_path, 'transforms.json')):        
            with open(os.path.join(self.root_path, 'transforms.json'), 'r') as f:
                transform = json.load(f)
        else:
            raise NotImplementedError(f'[NeRFDataset] Cannot find transforms*.json under {self.root_path}')
        
        # load image size
        if 'h' in transform and 'w' in transform:
            self.H = int(transform['h']) // self.downscale
            self.W = int(transform['w']) // self.downscale
        else:
            # we have to actually read an image to get H and W later.
            self.H = self.W = None

        # read images
        frames = transform["frames"]
        
        #Check if a validation list is provided and exists
        if self.opt.test_view_path and os.path.exists(self.opt.test_view_path):
            print(f"[INFO] Using validation list from:{self.opt.test_view_path}")
            with open(self.opt.test_view_path, 'r') as f:
                val_data = json.load(f)

            #Get the list of filenames to be used for validation
            val_filenames_no_ext = set(val_data['test_view_list'])

            if self.type == 'train':
                #Keep only the frames that are NOT in the validation list
                train_frames = []
                for frame in frames:
                    # Get filename without extension
                    frame_name_no_ext = os.path.basename(frame['file_path'])[:-4]
                    
                    if frame_name_no_ext not in val_filenames_no_ext:
                        train_frames.append(frame)
                    
                frames = train_frames
                print(f"[INFO] Excluded {len(val_filenames_no_ext)} views. Training with {len(frames)} views. ")
            
            elif self.type == 'val':
                #Keep only the frames that ARE in the validation set
                val_frames = []
                for frame in frames:
                    frame_name_no_ext = os.path.basename(frame['file_path'])[:-4]
                    if frame_name_no_ext in val_filenames_no_ext:
                        val_frames.append(frame)
                
                frames = val_frames
                print(f"[INFO] Validation set contains {len(frames)} views.")
        
        else:
            raise NotImplementedError(f'[NeRFDataset] Cannot find test_view_path json under {self.root_path}')


        # Load images and poses
        poses = []
        self.images = []

        for f in tqdm.tqdm(frames, desc=f'Loading {self.type} data'):
            f_path = os.path.join(self.root_path, f['file_path'])

            if not os.path.exists(f_path):
                continue
                
            # Load pose
            pose = np.array(f['transform_matrix'], dtype=np.float32)  # 4, 4
            pose = nerf_matrix_to_ngp(pose, scale=self.scale, offset=self.offset)

            # Load image
            image = cv2.imread(f_path, cv2.IMREAD_UNCHANGED)  # [H, W, 3] or [H, W, 4]
            
            if self.H is None or self.W is None:
                self.H = image.shape[0] // self.downscale
                self.W = image.shape[1] // self.downscale

            # add support for the alpha channel as a mask.
            if image.shape[-1] == 3: 
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

            if image.shape[0] != self.H or image.shape[1] != self.W:
                image = cv2.resize(image, (self.W, self.H), interpolation=cv2.INTER_AREA)
                
            image = image.astype(np.float32) / 255 # [H, W, 3/4]

            poses.append(pose)
            self.images.append(image)

        self.poses = np.stack(poses, axis=0)

        if self.images is not None:
            self.images = np.stack(self.images, axis=0) # [N, H, W, C]
        
        # initialize error_map
        if self.training and self.opt.error_map:
            self.error_map = torch.ones([self.images.shape[0], 128 * 128], dtype=torch.float) # [B, 128 * 128], flattened for easy indexing, fixed resolution...
        else:
            self.error_map = None

        # [debug] uncomment to view all training poses.
        # visualize_poses(self.poses.numpy())

        # [debug] uncomment to view examples of randomly generated poses.
        # visualize_poses(rand_poses(100, self.device, radius=self.radius).cpu().numpy())

        # load intrinsics
        if 'fl_x' in transform or 'fl_y' in transform:
            fl_x = (transform['fl_x'] if 'fl_x' in transform else transform['fl_y']) / self.downscale
            fl_y = (transform['fl_y'] if 'fl_y' in transform else transform['fl_x']) / self.downscale
        elif 'camera_angle_x' in transform or 'camera_angle_y' in transform:
            # blender, assert in radians. already downscaled since we use H/W
            fl_x = self.W / (2 * np.tan(transform['camera_angle_x'] / 2)) if 'camera_angle_x' in transform else None
            fl_y = self.H / (2 * np.tan(transform['camera_angle_y'] / 2)) if 'camera_angle_y' in transform else None
            if fl_x is None: fl_x = fl_y
            if fl_y is None: fl_y = fl_x
        else:
            raise RuntimeError('Failed to load focal length, please check the transforms.json!')
        

        cx = (transform['cx'] / self.downscale) if 'cx' in transform else (self.W / 2)
        cy = (transform['cy'] / self.downscale) if 'cy' in transform else (self.H / 2)
    
        self.intrinsics = np.array([fl_x, fl_y, cx, cy])

        # Simple scaling for LLFF
        if self.scale == -1:
            self.scale = 0.33
            print(f"[INFO] LLFF Dataset auto-scale: {self.scale:.4f}")

            # For LLFF scenes
            print(f"[INFO] LLFF dataset detected. Using simple scaling for NDC. ")
            self.poses[:, :3, 3] *= self.scale
            self.poses[:, :3, 3] += np.array(self.offset)

    
    def _load_mip_dataset(self):
        """ load MIP-NeRF 360 style dataset from COLMAP"""
        print(f'[INFO] MIP-NeRF 360 dataset...')

        #FIND COLMAP sparse reconstruction
        self.colmap_path = None
        
        candidate_paths = [
            os.path.join(self.root_path, "colmap_sparse", "0"),
            os.path.join(self.root_path, "sparse", "0"),
            os.path.join(self.root_path, "colmap"),
        ]
        for path in candidate_paths:
            if os.path.exists(path):
                self.colmap_path = path
                break

        if self.colmap_path == None:
            raise ValueError(f"Cannot find colmap sparse output under {self.root_path}, please run colmap first!")
        
        # Load COLMAP data
        camdata = read_cameras_binary(os.path.join(self.colmap_path, "cameras.bin"))

        self.H = int(round(camdata[1].height / self.downscale))
        self.W = int(round(camdata[1].width / self.downscale))
        print(f"[INFO] MIP Dataset image H={self.H}, W={self.W}")

        # read image paths
        imdata = read_images_binary(os.path.join(self.colmap_path, "images.bin"))
        imkeys = np.array(sorted(imdata.keys()))
        img_names = [os.path.basename(imdata[k].name) for k in imkeys]
        self.img_names = np.array(img_names)

        img_folder = os.path.join(self.root_path, f"images_{self.downscale}")
        if not os.path.exists(img_folder):
            img_folder = os.path.join(self.root_path, "images")
            
        img_paths = np.array([os.path.join(img_folder, name) for name in img_names])

        # only keep existing images
        exist_mask = np.array([os.path.exists(f) for f in img_paths])
        print(f'[INFO] {exist_mask.sum()} image exists in all {exist_mask.shape[0]} colmap entries.')
        imkeys = imkeys[exist_mask]

        # read intrinsics
        intrinsics = []
        for k in imkeys:
            cam = camdata[imdata[k].camera_id]
            if cam.model in ['SIMPLE_RADIAL', 'SIMPLE_PINHOLE']:
                fl_x = fl_y = cam.params[0] / self.downscale
                cx = cam.params[1] / self.downscale
                cy = cam.params[2] / self.downscale
            elif cam.model in ['PINHOLE', 'OPENCV']:
                fl_x = cam.params[0] / self.downscale
                fl_y = cam.params[1] / self.downscale
                cx = cam.params[2] / self.downscale
                cy = cam.params[3] / self.downscale
            else:
                raise ValueError(f"Unsupported colmap camera model: {cam.model}")
            intrinsics.append(np.array([fl_x, fl_y, cx, cy], dtype=np.float32))
        
        self.intrinsics = np.stack(intrinsics) # [N, 4]

        

        #Load poses
        poses = []
        for k in imkeys:
            P = np.eye(4, dtype=np.float64)
            P[:3, :3] = imdata[k].qvec2rotmat()
            P[:3, 3] = imdata[k].tvec
            poses.append(P)

        
        poses = np.linalg.inv(np.stack(poses, axis=0)) # [N, 4, 4]

        
        # read sparse points
        ptsdata = read_points3d_binary(os.path.join(self.colmap_path, "points3D.bin"))
        ptskeys = np.array(sorted(ptsdata.keys()))
        pts3d = np.array([ptsdata[k].xyz for k in ptskeys]) # [M, 3]
        self.ptserr = np.array([ptsdata[k].error for k in ptskeys]) # [M]
        self.mean_ptserr = np.mean(self.ptserr)

        print(f'enable_cam_center {self.opt.enable_cam_center}')

        if self.simple_norm:
            print("[INFO] Applying simple pose normalization for +Z forward compatibility...")
            # Center the poses and points based on the point cloud center.
            center = pts3d.mean(0)
            poses[:, :3, 3] -= center
            pts3d -= center

            self.scale = 1 / np.linalg.norm(poses[:, :3, 3], axis=-1).max() 
            print(f'[INFO] MIPDataset: auto-scale {self.scale:.4f}')
        
        else:
        
            # # center pose
            poses, pts3d, transforms = center_poses(poses, pts3d, self.opt.enable_cam_center)
            self.transforms = transforms
            print(f'[INFO] MIP Dataset: load poses {poses.shape}, points {pts3d.shape}')

            # Coordinate system conversion (MIP-NeRF 360 specific)
            poses[:, :3, 1:3] *= -1
            poses = poses[:, [1, 0, 2, 3], :]
            poses[:, 2] *= -1

            # print(np.linalg.inv((nerf_matrix_to_ngp(temp))))
            pts3d = pts3d[:, [1, 0, 2]]
            pts3d[:, 2] *= -1

        
            # auto-scale
            #if self.scale == -1:
            self.scale = 1 / np.linalg.norm(poses[:, :3, 3], axis=-1).max() 
            print(f'[INFO] MIPDataset: auto-scale {self.scale:.4f}')      
            

        poses[:, :3, 3] *= self.scale
        pts3d *= self.scale
        
        self.poses = poses
        self.pts3d = pts3d


        #Compute AABB
        self.pts_aabb = np.concatenate([np.min(self.pts3d, axis=0), np.max(self.pts3d, axis=0)]) # [6]
        if np.abs(self.pts_aabb).max() > self.opt.bound:
            print(f'[WARN] MIP Dataset: estimated AABB {self.pts_aabb.tolist()} exceeds provided bound {self.opt.bound}! Consider improving --bound to make scene included in trainable region.')

        exist_mask = np.array([os.path.exists(f) for f in img_paths])
        print(f'[INFO] {exist_mask.sum()} image exists in all {exist_mask.shape[0]} entries.')
        img_paths = img_paths[exist_mask]
        self.poses = self.poses[exist_mask]
        self.intrinsics= self.intrinsics[exist_mask]


        # Check if a validation list is provided and apply the split
        print(f'img_names {self.img_names.shape}')
        #import pdb; pdb.set_trace()
        
        if self.opt.test_view_path and os.path.exists(self.opt.test_view_path):
            print(f"[INFO] Using validation list from: {self.opt.test_view_path}")
            all_ids = np.arange(self.img_names.shape[0])

            with open(self.opt.test_view_path, 'r') as f:
                val_data = json.load(f)

            # Assuming the JSON key is 'test_view_list'
            val_filenames_no_ext = set(val_data['test_view_list'])
            val_ids = [idx for idx in all_ids if self.img_names[idx][:-4] in val_filenames_no_ext]
            print(f'val_ids {val_ids} {self.img_names[val_ids[0]]}')
            
            if self.type == 'train' or self.type == 'traingui':
                train_ids = np.array([i for i in all_ids if i not in val_ids])
                self.poses = self.poses[train_ids]
                self.intrinsics = self.intrinsics[train_ids]
                img_paths = img_paths[train_ids]
                self.img_names = self.img_names[train_ids]
                print(f"[INFO] Excluded {len(val_ids)} views. Training with {len(self.poses)} views.")
            elif self.type == 'val':
                self.poses = self.poses[val_ids]
                self.intrinsics = self.intrinsics[val_ids]
                img_paths = img_paths[val_ids]
                self.img_names = self.img_names[val_ids]
                print(f"[INFO] Validation set contains {len(val_ids)} views.")

            # 'test' or 'all' types will use all images, which is the default behavior before this change
        
        else:
            print("[WARN] No val_list_path provided or file not found. Using all images for the current split.")
        
        if self.type == 'traingui':
            return # Don't need to load images, split etc only the metadata, poses for GUI purposes

        #Load images
        self.images = []
        
        for img_path in tqdm.tqdm(img_paths, desc=f'Loading {self.type} images'):
            if not os.path.exists(img_path):
                continue
                
            image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            
            if image.shape[-1] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

            if image.shape[0] != self.H or image.shape[1] != self.W:
                image = cv2.resize(image, (self.W, self.H), interpolation=cv2.INTER_AREA)
            
            self.images.append(image)
        
        self.images = np.stack(self.images, axis=0).astype(np.float32)
        
    def _load_3dfront_dataset(self):
        """Load 3D-FRONT dataset from transforms.json"""

        print("[INFO] Loading 3D-FRONT dataset")

        #Load transforms.json
        if os.path.exists(os.path.join(self.root_path, 'transforms.json')):        
            with open(os.path.join(self.root_path, 'transforms.json'), 'r') as f:
                transform = json.load(f)
        else:
            raise NotImplementedError(f'[NeRFDataset] Cannot find transforms*.json under {self.root_path}')
        
        # obtain the offset from ground truth data
        if 'room_bbox' in transform:
            room_bbox = np.array(transform['room_bbox'])
            self.offset = -(room_bbox[0] + room_bbox[1]) * 0.5 * self.scale
        else:
            print(f'[ERROR] room_bbox not found in transform')
            return

        self.H = int(transform["h"])
        self.W = int(transform["w"])
        
        # For 3dfront dataset, we only have one image scale
        img_folder = os.path.join(self.root_path, f"images_{self.downscale}")
        if not os.path.exists(img_folder):
            img_folder = os.path.join(self.root_path, "images")
        
        img_paths = []
        poses = []
        intrinsics = []
        cam_near_far = None
        pose = [] # [4, 4]

        for frame in transform['frames']:
            img_paths.append(os.path.join(self.root_path, frame['file_path']))
            pose = nerf_matrix_to_ngp(np.array(frame['transform_matrix'],  dtype=np.float32), scale=1) # this may not be necessary
            pose[:, 1:3] = -pose[:, 1:3] 
            poses.append(pose)
            intrinsics.append(np.array([transform["fl_x"], transform["fl_y"], transform["cx"], transform["cy"]], dtype=np.float32))
        
        img_names = [os.path.basename(img) for img in img_paths]
        self.img_names = np.array(img_names)
        img_paths = np.array(img_paths)
        self.intrinsics = np.stack(intrinsics) # [N, 4]
        self.poses = np.stack(poses)
        

        # Transform the poses around the origin coordinate system
        self.pts3d = self.poses[:, :3, 3] # [M, 3]
        self.poses, self.pts3d, transforms = center_poses(self.poses, self.pts3d, self.opt.enable_cam_center)
        self.transforms = transforms

        # Rescale the camera points
        if self.scale == -1:
            self.scale = 1 / np.linalg.norm(self.poses[:, :3, 3], axis=-1).max()
            print(f'[INFO] 3D-FRONT Dataset: auto-scale {self.scale:.4f}')
        self.poses[:, :3, 3] *= self.scale
        self.pts3d *= self.scale
        self.pts_aabb = np.concatenate([np.min(self.pts3d, axis=0), np.max(self.pts3d, axis=0)]) # [6]
        if np.abs(self.pts_aabb).max() > self.opt.bound:
            print(f'[WARN] 3D-FRONT Dataset: estimated AABB {self.pts_aabb.tolist()} exceeds provided bound {self.opt.bound}! Consider improving --bound to make scene included in trainable region.')


        if self.opt.test_view_path and os.path.exists(self.opt.test_view_path):
            print(f"[INFO] Using validation list from: {self.opt.test_view_path}")
            all_ids = np.arange(self.img_names.shape[0])

            with open(self.opt.test_view_path, 'r') as f:
                val_data = json.load(f)

            # Assuming the JSON key is 'test_view_list'
            val_filenames_no_ext = set(val_data['test_view_list'])
            val_ids = [idx for idx in all_ids if self.img_names[idx][:-4] in val_filenames_no_ext]
            print(f'val_ids {val_ids} {self.img_names[val_ids[0]]}')
            
            if self.type == 'train' or self.type == 'traingui':
                train_ids = np.array([i for i in all_ids if i not in val_ids])
                self.poses = self.poses[train_ids]
                self.intrinsics = self.intrinsics[train_ids]
                img_paths = img_paths[train_ids]
                self.img_names = self.img_names[train_ids]
                print(f"[INFO] Excluded {len(val_ids)} views. Training with {len(self.poses)} views.")
            elif self.type == 'val':
                self.poses = self.poses[val_ids]
                self.intrinsics = self.intrinsics[val_ids]
                img_paths = img_paths[val_ids]
                self.img_names = self.img_names[val_ids]
                print(f"[INFO] Validation set contains {len(val_ids)} views.")

            # 'test' or 'all' types will use all images, which is the default behavior before this change
        
        else:
            print("[WARN] No val_list_path provided or file not found. Using all images for the current split.")
        
        if self.type == 'traingui':
            return # Don't need to load images, split etc only the metadata, poses for GUI purposes
        
        #Load images
        self.images = []
        
        for img_path in tqdm.tqdm(img_paths, desc=f'Loading {self.type} images'):
            if not os.path.exists(img_path):
                continue
                
            image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            
            if image.shape[-1] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

            if image.shape[0] != self.H or image.shape[1] != self.W:
                image = cv2.resize(image, (self.W, self.H), interpolation=cv2.INTER_AREA)
            
            self.images.append(image)
        
        self.images = np.stack(self.images, axis=0).astype(np.float32)

    def _finalize_data(self):
        """Convert data to torch tensors and handle device placement"""

        #Convert poses to torch
        self.poses = torch.from_numpy(self.poses.astype(np.float32)) # [N, 4, 4]

        #Convert images to torch if they exist
        if hasattr(self, 'images') and  self.images is not None and len(self.images) > 0:
            self.images = torch.from_numpy(self.images) # [N, H , W, C]

        else:
            self.images = None
        
        #Convert intrinsics to torch (handle different formats)
        if hasattr(self, 'intrinsics') and isinstance(self.intrinsics, np.ndarray):
            if self.intrinsics.ndim == 1:  #LLFF case: single intrinsics
                self.intrinsics = torch.from_numpy(self.intrinsics)
            else: # MIP case: per-image intrinsics
                self.intrinsics = torch.from_numpy(self.intrinsics)
            
        #Calculate scene radius for poses
        self.radius = self.poses[:, :3, 3].norm(dim=-1).mean(0).item()
        print(f"[INFO] dataset camera poses radius: {self.radius:.4f}, bound: {self.bound}")

        if self.preload:
            self.poses = self.poses.to(self.device)
            if self.images is not None:
                # TODO: linear use pow, but pow for half is only available for torch >= 1.10 ?
                if self.fp16 and self.opt.color_space != 'linear':
                    dtype = torch.half
                else:
                    dtype = torch.float
                self.images = self.images.to(dtype).to(self.device)
            if self.error_map is not None:
                self.error_map = self.error_map.to(self.device)
            
            if hasattr(self, 'intrinsics'):
                self.intrinsics = self.intrinsics.to(self.device)
            
    
    def collate(self, index):
        """
        Unified collate function that handles both LLFF and MIp datasets with support for random image batch sampling
        for MIP scenes
        """

        B = len(index) if isinstance(index, (list, tuple)) else 1 # a list of length 1
        if not isinstance(index, (list, tuple)):
            index = [index]
        
        num_rays = -1
        random_sample = False

        #Determine sampling strategy based on dataset type and training mode
        if self.training:
            num_rays = self.opt.num_rays

            if self.opt.random_image_batch:
                index = torch.randint(0, len(self.poses), size=(num_rays,), device=self.device if self.preload else 'cpu')

                random_sample = True
                B = len(index)

        # random pose without gt images.
        if (hasattr(self, 'rand_pose') and self.rand_pose == 0) or index[0] >= len(self.poses):

            poses = rand_poses(B, self.device, radius=self.radius)

            # sample a low-resolution but full image for CLIP
            s = np.sqrt(self.H * self.W / self.num_rays) if self.training and self.num_rays > 0 else 1
            rH, rW = int(self.H / s), int(self.W / s)
            
            #Handle intrinsics for random poses
            if hasattr(self, 'intrinsics') and len(self.intrinsics.shape) == 2:
                # MIP case: use first intrinsics as template
                intrinsics = self.intrinsics[0:1] / s
            else:
                # LLFF case: single intrinsics
                intrinsics = self.intrinsics / s
            
            rays = get_rays(poses, intrinsics, rH, rW, -1)

            return {
                'H': rH,
                'W': rW,
                'rays_o': rays['rays_o'],
                'rays_d': rays['rays_d'],    
                'poses': poses
            }

        poses = self.poses[index]#.to(self.device) # [B, 4, 4]
        '''if not self.training:
            print(f'intrinsics {self.intrinsics.shape} poses {poses.shape} index {index} {self.intrinsics[index].shape} num_rays {num_rays}')'''
            #import pdb; pdb.set_trace()
        # Handle intrinsics based on dataset type
        if hasattr(self, 'intrinsics') and len(self.intrinsics.shape) == 2:
            # MIP case: per-image intrinsics
            if B == 1:
                intrinsics = self.intrinsics[index]#[0].to(self.device)  # [B, 4] 
            else:
                intrinsics = self.intrinsics[index]#.to(self.device)
        else:
            # LLFF case: single intrinsics repeated
                intrinsics = self.intrinsics#.to(self.device)
        
        H, W = self.H, self.W

        error_map = None if self.error_map is None else self.error_map[index]
        results = {}
        #print(f'poses {poses.shape} intrinsics {intrinsics.shape} B {B}')
        
        if random_sample:
            rays = get_rays(poses, intrinsics, self.H, self.W, N=num_rays, error_map=error_map, patch_size=self.opt.patch_size, simple_norm=self.simple_norm)
        else:
            rays = get_rays(poses, intrinsics, self.H, self.W, num_rays, error_map,self.opt.patch_size, simple_norm=self.simple_norm)
        
       
        # Add MIP-specific fields
        if random_sample or self.data_type in ['mip', '3dfront']:
            results['intrinsics'] = self.intrinsics[index].to(self.device) if hasattr(self, 'intrinsics') and \
                                                        len(self.intrinsics.shape) == 2 else intrinsics.unsqueeze(0)
            results['use_default_intrinsics'] = False

           
        # Handle image names
        if hasattr(self, 'img_names',) and self.img_names is not None:
            if random_sample and isinstance(index, torch.Tensor):
                #For random sampling, get names corresponding to the selected indices
                img_names = [self.img_names[i] for i in index.cpu().numpy()]
            else:
                img_names = [self.img_names[i] for i in index]

            names_without_suffix = [n[:-4] if '.' in n else n for n in img_names]
            results['img_names'] = names_without_suffix

        else:
            results['img_names'] = None

        #handle images with LLFF-style indexing 
        if self.images is not None:
            
            if random_sample:
                #images = self.images.to(self.device) # [B, H, W, 3/4] Slow operation
                
                #pixel_indices = rays['inds'].squeeze(1).cpu()
                #sampled_images = self.images[index, pixel_indices // self.W, pixel_indices % self.W] # [num_rays, C]
                sampled_images = self.images[index, rays['j'], rays['i']] # [num_rays, C]
                sampled_images = sampled_images.to(self.device)/ 255.0 # To, keep the values in [0,1]

                results['rays_o'] = rays['rays_o'].to(self.device).squeeze(1).unsqueeze(0)
                results['rays_d'] = rays['rays_d'].to(self.device).squeeze(1).unsqueeze(0)
                results['images'] = sampled_images.unsqueeze(0)
                #print(f'sampled_images {sampled_images.shape} {sampled_images.min()} {sampled_images.max()}')
                #print(f"rays[i] {rays['i'].shape} rays[j] {rays['j'].shape} i_min {rays['i'].min()} i_max {rays['i'].max()}")
            
            else:
                image_for_sample = self.images[index].to(self.device) # [B, H, W, C]
                image_for_sample = image_for_sample.squeeze(0) # [H, W, C]
                #print(f'image_for_sample {image_for_sample.shape}')
                
                if num_rays > 0:
                    C = image_for_sample.shape[-1]
                    images_flat = image_for_sample.view(1, -1, C) # [1, H*W, C]
                    pixel_indices_expanded = rays['inds'].unsqueeze(-1).to(self.device).expand(-1, -1, C) # Shape: [1, num_rays, C]
                    sampled_images = torch.gather(images_flat, 1, pixel_indices_expanded) # [1, num_rays, C]
                    
                   
                else: # Validation/testing
                    sampled_images = image_for_sample
                
                if self.data_type in ['mip', '3dfront']:
                    sampled_images /= 255.0 # To, keep the values in [0,1]

                
                results['rays_o'] = rays['rays_o'].to(self.device)
                results['rays_d'] = rays['rays_d'].to(self.device)
                results['images'] = sampled_images.to(self.device)
                
    
        '''if self.images is not None:
            if num_rays != -1:
                images = self.images[index, rays['j'], rays['i']].float() / 255 # [N, 3/4]
            else:
                images = self.images[index].squeeze(0).float() / 255 # [H, W, 3/4]

            if self.training:
                C = self.images.shape[-1]
                images = images.view(-1, C)

        results['images'] = images.to(self.device)
            
            #print(f'images {images.shape} {images.device} {sampled_images.shape}')

        results['rays_o'] = rays['rays_o'].to(self.device)
        results['rays_d'] = rays['rays_d'].to(self.device)'''

        results['H'] = self.H
        results['W'] = self.W
        results['poses'] = poses.to(self.device)
        
             
        
        # need inds to update error_map
        if error_map is not None and self.training:
            if 'inds_coarse' in rays:
                results['index'] = torch.tensor(index).to(self.device) if not torch.is_tensor(index) else index.to(self.device)
                results['inds_coarse'] = rays['inds_coarse']    
            
        return results
    
    '''def collate(self, index):
        num_rays = -1 # defaul, eval, test, train SAM use all rays
        random_sample = False
        
        # Enable random sampling when using RGB loss
        if self.training :#and (self.global_step > self.opt.ray_pair_rgb_iter or self.global_step / len(self.poses) > 3):
            self.opt.random_image_batch = True
            
        if self.training:# and not self.opt.with_sam:
            num_rays = self.opt.num_rays
            if self.opt.random_image_batch:
                # if self.opt.with_mask:
                #     if self.global_step <= self.opt.ray_pair_rgb_iter or self.opt.ray_pair_rgb_iter < 0:
                #         index = torch.randint(0, len(self.poses), size=(num_rays,), device=self.device if self.preload else 'cpu')
                #         random_sample = True   
                # else:
                index = torch.randint(0, len(self.poses), size=(num_rays,), device=self.device if self.preload else 'cpu')
                random_sample = True

        H, W = self.H, self.W

        poses = self.poses[index] # [1/N, 4, 4]

        
        intrinsics = self.intrinsics[index] # [1/N, 4]
                
                
       
        name = [self.img_names[i] for i in index]


        results = {'H': H, 'W': W}
        #print(f'results {results}')
        

        results['use_default_intrinsics'] = False#self.use_default_intrinsics

        
        error_map = None if self.error_map is None else self.error_map[index]
 
        # This part is for global sampling 
        if self.opt.error_map:
            rays = get_rays(poses, intrinsics, H, W, num_rays, device=self.device if self.preload else 'cpu', 
                            patch_size=1, incoherent_mask=error_map,
                            include_incoherent_region=True, incoherent_mask_size=self.opt.error_map_size, 
                            random_sample=random_sample)
        else:
            rays = get_rays(poses, intrinsics, H, W, num_rays, device=self.device if self.preload else 'cpu', 
                            patch_size=1, incoherent_mask=None,
                            include_incoherent_region=False, incoherent_mask_size=self.H,
                            random_sample=True)
        #print(f"num_rays {num_rays} rays[rays_o] {rays['rays_o'].shape}")
            
        # This part is for sampling in local sense
        if self.img_names is not None:
            img_names = [self.img_names[i] for i in index]
            names_without_suffix = []
            for n in img_names:
                names_without_suffix.append(n[:-4])
            results['img_names'] = names_without_suffix
        else:
            results['img_names'] = None

        if self.images is not None:
            if num_rays != -1:
                images = self.images[index, rays['j'], rays['i']].float() / 255 # [N, 3/4]
            else:
                images = self.images[index].squeeze(0).float() / 255 # [H, W, 3/4]

            if self.training:
                C = self.images.shape[-1]
                images = images.view(-1, C)

            results['images'] = images.to(self.device)
        

        if self.error_map is not None and self.training:
            if num_rays != -1:
                error_scale = self.opt.error_map_size / self.H
                
                r_j = (rays['j'] * error_scale).long()
                r_i = (rays['i'] * error_scale).long()
                
                error_maps = self.error_map[index, r_j* self.opt.error_map_size + r_i] # [N]
                if self.opt.mixed_sampling and self.global_step > self.opt.ray_pair_rgb_iter:
                    
                    local_r_j = (local_rays['j'] * error_scale).long()
                    local_r_i = (local_rays['i'] * error_scale).long()
                    local_error_maps = self.error_map[local_indices_expand, local_r_j* self.opt.error_map_size + local_r_i]
                    error_maps = torch.cat([error_maps, local_error_maps], 0)
            else:
                error_maps = self.error_maps[index].squeeze(0) # [H, W]
                
                
            if self.training:
                error_maps = error_maps.view(-1)
            results['error_maps'] = error_maps.to(self.device)
        else:
            results['error_maps'] = None
            
            

        results['poses'] = poses.to(self.device)
        results['intrinsics'] = intrinsics.to(self.device)

        results['rays_o'] = rays['rays_o'].to(self.device)
        results['rays_d'] = rays['rays_d'].to(self.device)
        results['index'] = index.to(self.device) if torch.is_tensor(index) else index
        if self.opt.error_map and self.training:
            results['inds_coarse'] = rays['inds_coarse']

        
        toc = time.perf_counter()
        # np.save(f'./debug/error_{self.epoch}.npy', self.error_map.detach().cpu().numpy())
        # print(f"Downloaded the tutorial in {toc - tic:0.4f} seconds")
        
        
        # np.save(f'debug/masks_{self.global_step}.npy', self.masks.cpu().numpy())
        return results'''

    def dataloader(self):
        size = len(self.poses)
        '''if self.training and self.rand_pose > 0:
            size += size // self.rand_pose # index >= size means we use random pose.'''
        loader = DataLoader(list(range(size)), batch_size=1, collate_fn=self.collate, shuffle=self.training, num_workers=0)
        loader._data = self # an ugly fix... we need to access error_map & poses in trainer.
        loader.has_gt = self.images is not None
        
        return loader