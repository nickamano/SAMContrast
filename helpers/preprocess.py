import numpy as np
import cv2 as cv
from PIL import Image
import tifffile as tiff
from tqdm import tqdm
import os

def crop_images(imgs, crop_factor_y=2):
    """
    Crops the images to the top section.
    By default, it crops to the top half, keeping the upper region.
    """
    if len(imgs.shape) == 3:
        return imgs[:, :imgs.shape[1] // crop_factor_y, :]
    elif len(imgs.shape) == 4:
        return imgs[:, :imgs.shape[1] // crop_factor_y, :, :]
    return imgs

def denoise_and_threshold(imgs, h=46, search_window=15, block_size=45, threshold_ratio=0.75):
    """
    Applies fastNlMeansDenoising and THRESH_TOZERO thresholding to a sequence of images.
    """
    new_images = []
    for img in tqdm(imgs, desc="Denoising and thresholding"):
        # Scale to 8-bit
        mult = (255.0 / img.max())
        thresh = (img * mult).astype('uint8')
        
        # Denoise
        dst = cv.fastNlMeansDenoising(thresh, h=h, templateWindowSize=search_window, searchWindowSize=block_size)
        
        # Threshold
        threshold_value = np.max(dst) * threshold_ratio
        _, t_img = cv.threshold(dst, threshold_value, np.max(dst), cv.THRESH_TOZERO)
        
        # Replace 0s with the average of non-zeros
        non_zeros = np.sum(t_img != 0)
        _zeros = t_img == 0
        if non_zeros > 0:
            t_img[t_img == 0] = np.sum(t_img) // non_zeros
            
        # Rescale the image back to 0-255 range
        img_min = t_img.min()
        img_max = t_img.max()
        if img_max > img_min:
            new_img = (((t_img - img_min) / (img_max - img_min)) * 255).astype(int)
        else:
            new_img = t_img.copy()
            
        new_img[_zeros] = 0
        new_images.append(np.uint8(new_img))
        
    return np.array(new_images)

def transform_to_rgb(imgs):
    """
    Converts 1-channel grayscale image array to 3-channel RGB image array.
    """
    new_images = []
    for img in imgs:
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            new_img = (((img - img_min) / (img_max - img_min)) * 255).astype(int)
        else:
            new_img = img.copy()
            
        new_img = np.repeat(new_img[:, :, np.newaxis], 3, axis=2)
        new_images.append(np.uint8(new_img))
    return np.array(new_images)

def process_tiff(input_path, output_dir, h=46, denoise=True, crop=True):
    """
    Reads a TIFF, processes it, and saves the output as a sequence of jpg images.
    """
    print(f"Reading {input_path}...")
    imgs = tiff.imread(input_path)
    
    if denoise:
        processed_imgs = denoise_and_threshold(imgs, h=h)
    else:
        processed_imgs = imgs
        
    if crop:
        print("Cropping images...")
        processed_imgs = crop_images(processed_imgs)
        
    print(f"Saving to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    for i, img in enumerate(tqdm(processed_imgs, desc="Saving images")):
        Image.fromarray(img).save(os.path.join(output_dir, f"{i:04d}.jpg"))
    print("Done.")
    return processed_imgs

if __name__ == "__main__":
    # Example usage
    # process_tiff("data/Al-Si/20221021-Untitled_29-1outof10-0,1mus.tif", "denoised_adjusted.tif")
    pass
