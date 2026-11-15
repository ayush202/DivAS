import cv2
import numpy as np
import argparse
import os

def calculate_metrics(pred_path, gt_path, down=False):
    """
    Loads a predicted mask and a ground truth mask, and calculates IoU and Accuracy 
    """
    #Check if files exist
    if not os.path.exists(pred_path):
        print(f"Error: Predicted mask file not found at {pred_path}")
        return
    if not os.path.exists(gt_path):
        print(f"Error: Ground truth mask file not found at {gt_path}")
        return
    
    #Load images in grayscale
    pred_img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

    if pred_img is None:
        print(f"Error: Unable to load predicted mask image from {pred_path}")
        return
    if gt_img is None:
        print(f"Error: Unable to load ground truth mask image from {gt_path}")
        return
    
    #Preprocess masks
    if pred_img.shape != gt_img.shape:
        if down:                                                
            # Downscale GT to the predicted (query) mask resolution.
            # INTER_AREA + re-threshold => a low-res GT pixel is foreground iff
            # >50% of the high-res block it covers was foreground (coverage semantics).
            print(f"[down] resizing GT mask {gt_img.shape} -> pred resolution {pred_img.shape}")
            gt_img = cv2.resize(
                gt_img, (pred_img.shape[1], pred_img.shape[0]), 
                interpolation=cv2.INTER_AREA,
            )
        else:
            print(f"Resolutions differ. resizing predicted mask to match gt mask from {pred_img.shape} to {gt_img.shape}.")
            pred_img = cv2.resize(pred_img, (gt_img.shape[1], gt_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    #Binarize the image into Boolean masks
    #A threshold of 128 is standard for 8-bit images
    pred_mask = pred_img > 128
    gt_mask = gt_img > 128

    #--- Calculate metrics -----
    #Intersection over Union (IoU)
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()

    if union == 0:
        iou = 1.0 if intersection == 0 else 0.0 #handle case of empty masks
    else:
        iou = intersection / union
    
    #Accuracy
    correct_pixels = np.sum(pred_mask == gt_mask)
    total_pixels = pred_mask.size
    accuracy = correct_pixels / total_pixels

    eval_res = f"{pred_mask.shape[1]}x{pred_mask.shape[0]}" 
    protocol = "down (query res)" if down else "up (full GT res)"

    #--- Print results -----
    print("\n--- Evaluation Metrics ---")
    print(f"Predicted Mask: {pred_path}")
    print(f"Ground Truth Mask: {gt_path}")
    print(f"Protocol: {protocol}   |   eval resolution: {eval_res}")
    print("--------------------------")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"IoU: {iou:.4f} ({iou*100:.2f}%)")
    print("--------------------------\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a predicted segmentation mask against a ground truth.")
    parser.add_argument("--pred", type=str, required=True, help="Path to your predicted binary mask image.")
    parser.add_argument("--gt", type=str, required=True, help="Path to the ground truth mask image from the NVOS dataset.")
    parser.add_argument("--down", action="store_true",          
                          help="Downsize the GT mask to the predicted mask resolution and evaluate there "
                               "(default: upsize prediction to full GT resolution).")
    args = parser.parse_args()

    calculate_metrics(args.pred, args.gt, args.down)