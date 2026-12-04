import torch
import numpy as np
import cv2
import os
from segment_anything import SamPredictor, sam_model_registry

class Sam_predictor:
    def __init__(self, device, checkpoint_path=None):
        defaultCkpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../sam_ckpt/sam_vit_h_4b8939.pth")
        sam_checkpoint = checkpoint_path if checkpoint_path is not None else os.path.abspath(defaultCkpt)
        model_type = "vit_h"

        # Load SAM model
        self.sam = sam_model_registry[model_type](checkpoint=sam_checkpoint).to(device)
        self.predictor = SamPredictor(self.sam)
        print('SAM initialized!')

        # Pre-compile CUDA kernels so first real call isn't slow.
        # ViT-H always resizes input to 1024×1024 internally, so any small
        # image triggers the same compilation path.             
        _dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        self.predictor.set_image(_dummy)

        _dummy_pts    = np.array([[32, 32]], dtype=np.float32)
        _dummy_labels = np.array([1],        dtype=np.float32)
        self.predictor.predict(                                 
            point_coords=_dummy_pts,                            
            point_labels=_dummy_labels,                         
            multimask_output=True,                              
            return_logits=True                                  
        )
        torch.cuda.synchronize()   # ensure all kernels finish before releasing warmup tensors

        self._last_image_id = None   # used by embedding cache below
        print('[SAM] Warmup done — CUDA kernels compiled.')

    def get_mask(self, image: np.ndarray, points: np.ndarray, point_labels: np.ndarray = None, mask_input: np.ndarray = None):
        """
        Runs SAM on the given image and points to get a segmentation mask.
        
        :param image: NumPy array (H, W, 3), RGB image.
        :param points: NumPy array (N, 2), where each row is (x, y).
        :param point_labels: NumPy array (N,) with labels for each point.
                        1 for positive (foreground), 0 for negative (background).
                        If None, all points are treated as positive prompts.
        :return: Segmentation masks.
        """
        # Only re-encode if the image actually changed (same view → reuse embedding).
        image_id = id(image)   # identity check: same ndarray object = same view
        if image_id != self._last_image_id:
            self.predictor.set_image(image)
            self._last_image_id = image_id
        else:
            print(f'Accessing cached image')

        #self.predictor.set_image(image)  # Set the image in SAM

        #if no labels provided, default to all positive (1)
        if point_labels is None:
            input_label = np.ones(len(points))  # Labels (1 for foreground)
        else:
            input_label = point_labels
        
        # Predict masks
        masks, scores, logits = self.predictor.predict(
            point_coords=points,
            point_labels=input_label,
            mask_input=mask_input,
            multimask_output=True,  # Set to False if you want a single mask
            return_logits=True
        )
        return masks, scores, logits

    def reset_image_cache(self): 
        """Call when moving to a new view so the next get_mask re-encodes."""
        self._last_image_id = None

# Load your curated image (NumPy array)
#Example usage
'''image = cv2.imread("path_to_your_image.png")  # Replace with your image path
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB (Required for SAM)

# Define your input points (Example: 2 points)
points = np.array([[100, 150], [250, 300]])  # (x, y) coordinates

# Run SAM on your curated image
sam_pred = Sam_predictor(torch.device("cuda"))  # Initialize on GPU
masks = sam_pred.get_mask(image, points)  # Get segmentation masks

# Display the first predicted mask
import matplotlib.pyplot as plt
plt.imshow(masks[0], cmap="gray")
plt.title("Predicted Mask")
plt.show()'''
