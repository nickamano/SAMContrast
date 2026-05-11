import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import pickle

def slice_blocks(arr, target=97, min_run=6):
    """
    Finds horizontal segments based on runs of a target pixel value.
    """
    targets = (arr == target).astype(int)

    diff = np.diff(targets)
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1

    if targets[0] == 1:
        starts = np.insert(starts, 0, 0)
    if targets[-1] == 1:
        ends = np.append(ends, len(arr))

    split_indices = []
    for s, e in zip(starts, ends):
        if e - s >= min_run:
            split_indices.append((s, e))

    segments = []
    lst_end = 0
    prev_start = 0
    for start, end in split_indices:
        if prev_start < start:
            segments.append((prev_start, end))
        prev_start = start
        lst_end = end
    if lst_end < len(arr):
        segments.append((prev_start, len(arr)))

    return segments


def slice_images(imgs_dir, output_dir, slices_pkl_path=None):
    """
    Slices images horizontally based on precomputed slices or recalculates them.
    """
    os.makedirs(output_dir, exist_ok=True)
    frame_names = [
        p for p in os.listdir(imgs_dir)
        if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg", ".png"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    
    slice_dict = {}
    if slices_pkl_path and os.path.exists(slices_pkl_path):
        with open(slices_pkl_path, 'rb') as f:
            slice_dict = pickle.load(f)

    fnames = []
    for frame_idx in tqdm(range(len(frame_names)), desc="Slicing images"):
        np_img = np.array(Image.open(os.path.join(imgs_dir, frame_names[frame_idx])).resize((1920, 720)))
        
        if slice_dict and frame_idx in slice_dict:
            slices = slice_dict[frame_idx]
        else:
            # Fallback if no slice dict is provided
            counts = np.bincount(np_img.flatten())
            common_val = np.argmax(counts)
            slices = slice_blocks(np_img[420], target=common_val, min_run=10)
            
        for start, end in slices:
            img_slice = Image.fromarray(np_img[:, start:end])
            out_name = f"{frame_names[frame_idx].split('.')[0]}-{start}.png"
            img_slice.save(os.path.join(output_dir, out_name))
            fnames.append(out_name)
            
    return fnames


def slice_overlays(imgs_dir, masked_dir, masked_outdir):
    """
    Slices masked overlay images based on the segmentation found in the original images.
    """
    os.makedirs(masked_outdir, exist_ok=True)
    frame_names = [
        p for p in os.listdir(imgs_dir)
        if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg", ".png"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    
    for frame_idx in tqdm(range(len(frame_names)), desc="Slicing overlays"):
        np_img = np.array(Image.open(os.path.join(imgs_dir, frame_names[frame_idx])))
        counts = np.bincount(np_img.flatten())
        common_val = np.argmax(counts)
        
        masked = np.array(Image.open(os.path.join(masked_dir, f"{frame_idx}.png")))
        slices = slice_blocks(np_img[420], target=common_val, min_run=10)

        ratio = len(masked[0]) / len(np_img[0])
        
        for start, end in slices:
            start_scaled = int(start * ratio)
            end_scaled = int(end * ratio)
            img_slice = Image.fromarray(masked[:, start_scaled:end_scaled])
            img_slice.save(os.path.join(masked_outdir, f"{frame_names[frame_idx].split('.')[0]}-{start}.png"))


def show_mask(mask, ax, obj_id=None, random_color=False):
    """
    Utility to display a mask onto a matplotlib axis.
    """
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        cmap = plt.get_cmap("tab10")
        cmap_idx = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_idx)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def generate_full_overlays(imgs_dir, label_dir, overlayed_outdir, all_outdir_txt=None):
    """
    Generates full overlayed images by combining images with their respective label masks.
    """
    os.makedirs(overlayed_outdir, exist_ok=True)
    if all_outdir_txt:
        os.makedirs(os.path.dirname(all_outdir_txt), exist_ok=True)
        
    frame_names = [
        p for p in os.listdir(imgs_dir)
        if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg", ".png"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    
    for img_name in tqdm(frame_names, desc="Generating full overlays"):
        img_path = os.path.join(imgs_dir, img_name)
        img = plt.imread(img_path)
        
        label_path = os.path.join(label_dir, f"{os.path.splitext(img_name)[0]}.npy")
        if not os.path.exists(label_path):
            continue
            
        label = np.load(label_path)
        
        plt.figure(figsize=(6, 4), frameon=False)
        plt.axis('off')
        plt.imshow(img, cmap="gray")
        show_mask(label, plt.gca(), obj_id=1)
        
        save_path = os.path.join(overlayed_outdir, f"{os.path.splitext(img_name)[0]}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()
                  
    if all_outdir_txt:
        with open(all_outdir_txt, 'w') as f:
            for line in frame_names:
                f.write(f"{line}\n")


def save_segmentation_frames(video_dir, frame_names, merged_mask_dict, output_dir="data/Unsupervised/thresh_nomap", vis_frame_stride=1):
    """
    Renders the segmentation results every frame and saves them as a series of images
    with names 0-n where n is the length of the video. This removes the need for tiff files
    after the unsupervised model.
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.ioff()
    plt.close("all")
    for out_frame_idx in range(0, len(frame_names), vis_frame_stride):
        plt.figure(figsize=(6, 4), frameon=False)
        plt.axis('off')
        # plt.title(f"frame {out_frame_idx}")
        plt.imshow(Image.open(os.path.join(video_dir, frame_names[out_frame_idx])), cmap='gray', aspect="auto")
        for out_obj_id, out_mask in merged_mask_dict[out_frame_idx].items():
            show_mask(out_mask, plt.gca(), obj_id=out_obj_id)
        
        plt.savefig(os.path.join(output_dir, f"{out_frame_idx:04d}.png"), bbox_inches='tight', pad_inches=0)
        plt.close()

if __name__ == "__main__":
    # Example usage
    # slice_images("./data/Unsupervised/masked_output_denoised", "./data/sliced_denoised_re/images", "data/Preprocessing/slices.pkl")
    # slice_overlays("./data/full_imgs/images", "./data/masked_output", "./data/sliced_denoised/overlayed")
    # generate_full_overlays("./data/full_imgs/images", "./data/full_imgs/labels", "./data/SAM_full_imgs", "./data/SAM_full_imgs/all.txt")
    pass
