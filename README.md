# SAMContrast: Generalist-to-Specialist Framework For Low-Contrast Segmentation

This is the python implimentation of the code used for our paper. The data can be found here: [link](). 

## Environment Initialization
This project uses a Conda environment. To set it up, use the provided `environment.yml` file:
```bash
conda env create -f environment.yml
conda activate samcontrast
```

Be sure to follow the SAM2 installation instructions [here](https://github.com/facebookresearch/sam2). This will create a `sam2` directory in your project folder containing the SAM 2 code. Be sure to create it in a nested directory to prevent import errors and edit the directory paths to match your system. The SAM2 model weights can then be downloaded using the `download_ckpts.sh` script in the `sam2/checkpoints/` directory.

## Usage
The workflow is divided into preprocessing, unsupervised segmentation, and supervised learning.
- Use `helpers/preprocess.py` for image cropping, thresholding, and denoising.
- Use `helpers/SAMmodel.py` to run the unsupervised segmentation using SAM and SAM 2.
- Use `helpers/slicing.py` for slice extraction and mask overlay generation.
- Use `helpers/segmentation.py` for supervised learning model training and evaluation.

To run the full end-to-end pipeline, you can execute the `main.py` script:
```bash
python main.py
```

## Unsupervised Learning
[SAM 2](https://github.com/facebookresearch/sam2) implementation and inference based on `facebookresearch/sam2` using `sam2.1_hiera_base_plus.pt` weights.

## Supervised Learning
Image segmentation code utilizing vgg16 transfer learning based on the `Unet` architecture from `segmentation_models_pytorch` using `imagenet` weights.