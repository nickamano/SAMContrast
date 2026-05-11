import os
from helpers.preprocess import process_tiff
from helpers.SAMmodel import (
    initialize_sam2_predictor, 
    run_sam2_video_segmentation, 
    merge_sam2_masks, 
    visualize_and_save_results
)
from helpers.slicing import slice_images, slice_overlays, generate_full_overlays
from helpers.segmentation import train, test, initialize_model

def main():
    print("--- Step 1: Preprocessing ---")
    input_tiff = "data/20221021-Untitled_29-1outof10-0,1mus.tif"
    preprocessed_dir = "data/Preprocessing/cropped"
    
    if os.path.exists(input_tiff):
        os.makedirs("data/Preprocessing", exist_ok=True)
        # Note: Depending on your raw data format, you may need to convert the output TIFF into 
        # a directory of PNG/JPEG frames for SAM 2 to process in the next step.
        process_tiff(input_tiff, preprocessed_dir, h=46, denoise=True, crop=True)
    else:
        print(f"Skipping preprocessing: input file {input_tiff} not found.")

    print("\n--- Step 2: Unsupervised Segmentation (SAM 2) ---")
    video_dir = "data/Preprocessing/cropped" # Expected directory containing image frames
    output_frames_dir = "data/Unsupervised/masked_output"
    
    if os.path.exists(video_dir):
        # Example positive and negative points (frame_index: [[x, y], ...])
        # These should be adjusted based on the specific structures you are targeting
        nos = {0: [[100, 300]], 1: [[300, 300], [450, 300]]}
        yes = {0: [[50, 550], [50, 450]], 1: [[300, 550]]}
        
        predictor = initialize_sam2_predictor()
        dict_list, frame_names = run_sam2_video_segmentation(predictor, video_dir, nos, yes)
        merged_masks = merge_sam2_masks(dict_list)
        visualize_and_save_results(merged_masks, video_dir, frame_names, output_frames_dir)
    else:
        print(f"Skipping SAM2: video frames directory {video_dir} not found.")

    print("--- Step 3: Slicing and Overlay Generation ---")
    sliced_imgs_dir = "data/sliced/images"
    sliced_overlays_dir = "data/sliced/overlayed"
    
    if os.path.exists(output_frames_dir):
        # Slices the original images based on structures
        slice_images(output_frames_dir, sliced_imgs_dir)
        # Slices the generated SAM masks correspondingly
        slice_overlays("data/full_imgs/images", output_frames_dir, sliced_overlays_dir)
        # Optional: generate full un-sliced overlays
        generate_full_overlays("data/full_imgs/images", "data/full_imgs/labels", "data/SAM_full_imgs", "data/SAM_full_imgs/all.txt")
    else:
        print(f"Skipping slicing: SAM2 output directory {output_frames_dir} not found.")

    print("\n--- Step 4: Supervised Learning (Segmentation) ---")
    sliced_root = "data/sliced"
    weights_outdir = "weights/sliced_unet++.pth"
    
    if os.path.exists(os.path.join(sliced_root, "train.txt")):
        print(f"Training supervised model on data from {sliced_root}...")
        train(root=sliced_root, weights_outdir=weights_outdir, epochs=20, batch_size=2, lr=1e-4)
        
        if os.path.exists(os.path.join(sliced_root, "test.txt")):
            print("Testing model...")
            model, _, _ = initialize_model()
            test(model, weights_outdir, root=sliced_root)
    else:
        print(f"Skipping supervised training: '{sliced_root}/train.txt' not found. Please ensure train/val splits are generated.")

if __name__ == "__main__":
    main()
