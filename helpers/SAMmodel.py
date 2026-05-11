import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import pickle

from sam2.build_sam import build_sam2_video_predictor

def get_sam2_device():
    """
    Configures and returns the optimal device for SAM2.
    """
    # if using Apple MPS, fall back to CPU for unsupported ops
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    print(f"Using device: {device}")
    
    if device.type == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
    return device


def initialize_sam2_predictor(model_cfg="configs/sam2.1/sam2.1_hiera_b+.yaml", 
                              checkpoint="./envs/sam2/checkpoints/sam2.1_hiera_base_plus.pt", 
                              device=None):
    """
    Initializes the SAM2 video predictor.
    """
    if device is None:
        device = get_sam2_device()
    return build_sam2_video_predictor(model_cfg, checkpoint, device=device)


def run_sam2_video_segmentation(predictor, video_dir, negative_points_dict, positive_points_dict, ann_frame_idx=0, ann_obj_id=1):
    """
    Runs SAM2 video propagation given dictionaries of points.
    negative_points_dict: {iteration_index: [[x, y], [x, y], ...]}
    positive_points_dict: {iteration_index: [[x, y], [x, y], ...]}
    """
    frame_names = [
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg", ".png"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    
    inference_state = predictor.init_state(video_path=video_dir)
    dict_list = []
    
    num_iterations = max(len(negative_points_dict), len(positive_points_dict))
    
    for i in range(num_iterations):
        predictor.reset_state(inference_state)
        
        nos_pts = negative_points_dict.get(i, [])
        yes_pts = positive_points_dict.get(i, [])
        
        nolen = len(nos_pts)
        yeslen = len(yes_pts)
        
        if nolen == 0 and yeslen == 0:
            continue
            
        pts = nos_pts + yes_pts
        points = np.array(pts, dtype=np.float32)
        labels = np.append(np.zeros(nolen), np.ones(yeslen)).astype(np.int32)
        
        _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=ann_frame_idx,
            obj_id=ann_obj_id,
            points=points,
            labels=labels,
        )
        
        video_segments = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
            video_segments[out_frame_idx] = {
                out_obj_id: (out_mask_logits[j] > 0.0).cpu().numpy()
                for j, out_obj_id in enumerate(out_obj_ids)
            }
        dict_list.append(video_segments.copy())
        
    return dict_list, frame_names


def merge_sam2_masks(dict_list):
    """
    Merges masks from multiple SAM2 iterations (logical OR).
    """
    if not dict_list:
        return {}
        
    merged_mask_dict = {}
    num_frames = len(dict_list[0])
    
    for i in range(num_frames):
        # Access obj_id=1 for the first iteration mask
        merged_mask = dict_list[0][i][1].copy()
        for j in range(1, len(dict_list)):
            merged_mask |= dict_list[j][i][1]
        merged_mask_dict[i] = {1: merged_mask}
        
    return merged_mask_dict


def save_merged_masks(merged_mask_dict, output_pickle_path):
    """
    Saves the merged dictionary of masks to a pickle file.
    """
    os.makedirs(os.path.dirname(output_pickle_path), exist_ok=True)
    with open(output_pickle_path, 'wb') as f:
        pickle.dump(merged_mask_dict, f)


def visualize_and_save_results(merged_mask_dict, video_dir, frame_names, output_dir, vis_frame_stride=1):
    """
    Visualizes the masks overlaid on the video frames and saves them.
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.ioff()
    plt.close("all")
    
    for out_frame_idx in range(0, len(frame_names), vis_frame_stride):
        plt.figure(figsize=(6, 4), frameon=False)
        plt.axis('off')
        
        img_path = os.path.join(video_dir, frame_names[out_frame_idx])
        plt.imshow(Image.open(img_path), cmap='gray', aspect="auto")
        
        for out_obj_id, out_mask in merged_mask_dict[out_frame_idx].items():
            cmap = plt.get_cmap("tab10")
            color = np.array([*cmap(0)[:3], 0.6])
            h, w = out_mask.shape[-2:]
            mask_image = out_mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
            plt.gca().imshow(mask_image)
        
        save_path = os.path.join(output_dir, f"{out_frame_idx:04d}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()


if __name__ == "__main__":
    # Example usage:
    # predictor = initialize_sam2_predictor()
    # cropped - thresholded no-map
    # nos = {0:[[100, 300]],   2:[[750, 325]], 1:[[300, 300], [450, 300]], 3:[[1100, 300]], 4:[[1500, 300]], 5:[[1850, 300]]}
    # yes = {0:[[50, 550], [50, 450]], 1:[[300, 550]], 2:[[750, 550]], 4:[[1500, 550]], 5:[[1850, 500]], 3:[[1120, 550],[1120, 450], [1200, 450]]}
    # dict_list, frame_names = run_sam2_video_segmentation(predictor, "data/video_frames", nos, yes)
    # merged_masks = merge_sam2_masks(dict_list)
    # visualize_and_save_results(merged_masks, "data/video_frames", frame_names, "output_frames")
    pass
