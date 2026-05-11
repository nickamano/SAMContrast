import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

class DatasetTextSplit(Dataset):
    def __init__(self, root, split_file, size): 
        self.img_dir, self.label_dir = f'{root}/images', f'{root}/labels'
        self.img_names = np.loadtxt(f'{root}/split/{split_file}',
                                    dtype=str, ndmin=1)
        self.transform_label = T.Compose([
            T.Resize(size),
            T.ToTensor()
        ]) 
        self.transform_img = T.Compose([
            self.transform_label,
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

    def __getitem__(self, index):
        img_name =  f'{os.path.splitext(self.img_names[index])[0]}.jpeg'
        img_path = f'{self.img_dir}/{img_name}'
        label_path = f'{self.label_dir}/{os.path.splitext(img_name)[0]}.npy'
        with open(img_path, 'rb') as f:
            img = Image.open(f)
            img = img.convert('RGB')
            img = self.transform_img(img)
        label = np.load(label_path).astype(np.int8)[0]
        label = Image.fromarray(label)
        label = self.transform_label(label).squeeze()
        return img, label

    def __len__(self): 
        return len(self.img_names) 

class DatasetMixTextSplit(Dataset):
    """
    Data type when we are mixing npy masks or png masks
    """
    def __init__(self, root,root_label, split_file, size, label_npy = True): 
        self.img_dir, self.label_dir = f'{root}/images', f'{root_label}/labels'
        self.img_names = np.loadtxt(f'{root_label}/split/{split_file}',
                                    dtype=str, ndmin=1)
        self.transform_label = T.Compose([
            T.Resize(size),
            T.ToTensor()
        ]) 
        self.transform_img = T.Compose([
            self.transform_label,
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])
        self.label_npy_flag = label_npy

    def __getitem__(self, index):
        img_name = self.img_names[index]
        img_path = f'{self.img_dir}/{img_name}'
        with open(img_path, 'rb') as f:
            img = Image.open(f)
            img = img.convert('RGB')
            img = self.transform_img(img)
        if self.label_npy_flag:
            label_path = f'{self.label_dir}/{os.path.splitext(img_name)[0]}.npy'
            label = np.load(label_path).astype(np.int8)[0]
            label = Image.fromarray(label)
            label = self.transform_label(label).squeeze()
        else:
            label_path = f'{self.label_dir}/{os.path.splitext(img_name)[0]}.png'
            with open(label_path, 'rb') as f:
                label = Image.open(f)
                label = self.transform_label(label).squeeze()
        return img, label

    def __len__(self): 
        return len(self.img_names) 
    
class DatasetKFold(Dataset):
    def __init__(self, root, file_names, size): 
        self.img_dir, self.label_dir = f'{root}/images', f'{root}/labels'
        self.img_names = file_names
        self.transform_label = T.Compose([
            T.Resize(size),
            T.ToTensor()
        ]) 
        self.transform_img = T.Compose([
            self.transform_label,
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

    def __getitem__(self, index):
        img_name = f'{os.path.splitext(self.img_names[index])[0]}.jpeg'
        img_path = f'{self.img_dir}/{img_name}'
        label_path = f'{self.label_dir}/{os.path.splitext(img_name)[0]}.npy'
        with open(img_path, 'rb') as f:
            img = Image.open(f)
            img = img.convert('RGB')
            img = self.transform_img(img)
        label = np.load(label_path).astype(np.int8)[0]
        label = Image.fromarray(label)
        label = self.transform_label(label).squeeze()
        return img, label

    def __len__(self): 
        return len(self.img_names) 