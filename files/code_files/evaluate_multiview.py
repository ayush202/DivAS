import cv2
import numpy as np
import argparse
import os
import glob

def calculate_metrics(pred_path, gt_path, down=False):
    """
    Loads a predicted mask and a ground truth mask, and calculates IoU and Accuracy 
    Returns (iou, accuracy) or (None, None) if error occurs.

    down=False (default): upscale prediction to GT (full) resolution  -> eval at full res.                                       
    down=True           : downscale GT to prediction (query) resolution -> eval at query res.                                    
                        Intended for the GS pipeline, whose masks are rendered at                                              
                        training resolution (lower than the full-res NVOS/eval GT).
    """
    #Check if files exist
    if not os.path.exists(pred_path):
        print(f"Error: Predicted mask file not found at {pred_path}")
        return None, None
    if not os.path.exists(gt_path):
        print(f"Error: Ground truth mask file not found at {gt_path}")
        return None, None
    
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

    return iou, accuracy

def evaluate_directories(pred_dir, gt_dir, down=False):
    """
    Evaluates all mask files in pred_dir against corresponding files in gt_dir.
    Files must have '_mask' in their filename.

    Args:
        pred_dir (str): Directory containing predicted mask images.
        gt_dir (str): Directory containing ground truth mask images.
    """

    #Find all files with '_mask' in name in pred_dir
    pred_files = glob.glob(os.path.join(pred_dir, "*_mask*"))

    if len(pred_files) == 0:
        print(f"No predicted mask files found in {pred_dir}")
        return
    
    print(f"\nFound {len(pred_files)} mask files in prediction directory.")
    print(f"="*80)

    ious = []
    accuracies = []
    results = []

    for pred_path in sorted(pred_files):
        #Extract filename
        pred_filename = os.path.basename(pred_path)

        #Construct corresponding GT path
        gt_path = os.path.join(gt_dir, pred_filename)

        #Calculate metrics
        iou, accuracy = calculate_metrics(pred_path, gt_path, down=down)

        if iou is not None and accuracy is not None:
            ious.append(iou)
            accuracies.append(accuracy)
            results.append({
                'filename':pred_filename,
                'iou':iou,
                'accuracy':accuracy
            })

            print(f"\n{pred_filename}")
            print(f"  IoU:      {iou:.4f} ({iou*100:.2f}%)")
            print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # --- Summary Statistics ---
    if len(ious) > 0:
        mean_iou = np.mean(ious)
        mean_accuracy = np.mean(accuracies)
        std_iou = np.std(ious)
        std_accuracy = np.std(accuracies)
        
        protocol = "down (query res)" if down else "up (full GT res)"
        print(f"\n{'='*80}")
        print(f"SUMMARY STATISTICS ({len(ious)} files)")
        print(f"{'='*80}")
        print(f"Mean IoU:       {mean_iou:.4f} ({mean_iou*100:.2f}%) ± {std_iou:.4f}")
        print(f"Mean Accuracy:  {mean_accuracy:.4f} ({mean_accuracy*100:.2f}%) ± {std_accuracy:.4f}")
        print(f"Min IoU:        {min(ious):.4f} ({min(ious)*100:.2f}%)")
        print(f"Max IoU:        {max(ious):.4f} ({max(ious)*100:.2f}%)")
        print(f"Min Accuracy:   {min(accuracies):.4f} ({min(accuracies)*100:.2f}%)")
        print(f"Max Accuracy:   {max(accuracies):.4f} ({max(accuracies)*100:.2f}%)")
        print(f"{'='*80}\n")
    
    else:
        print("\nNo valid mask pairs were evaluated!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a predicted segmentation masks against ground truth masks in batch.")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory containing predicted binary mask images (files with '_mask' in name).")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory containing ground truth binary mask images (files with '_mask' in name).")
    parser.add_argument("--down", action="store_true",          
                          help="Downsize the GT mask to the predicted mask resolution and evaluate there "
                               "(default: upsize prediction to full GT resolution). "
                               "Intended for the GS pipeline (SAGA / SA3D-GS / Gaussian-Grouping), "
                               "whose masks render at training resolution.")
    args = parser.parse_args()

    # Check if directories exist
    if not os.path.isdir(args.pred_dir):
        print(f"Error: Prediction directory not found: {args.pred_dir}")
        exit(1)
    
    if not os.path.isdir(args.gt_dir):
        print(f"Error: Ground truth directory not found: {args.gt_dir}")
        exit(1)
    print(f'down {args.down}')
    evaluate_directories(args.pred_dir, args.gt_dir, down=args.down)