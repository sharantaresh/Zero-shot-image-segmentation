import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A

class MedicalImageDataset(Dataset):
    def __init__(self, config, split='train', transform=None):
        """
        Args:
            config: Configuration object
            split: 'train', 'val', or 'test'
            transform: albumentations transformations
        """
        self.config = config
        self.split = split
        self.transform = transform
        self.data_root = config.dataset.data_root
        
        # Load image paths and annotations
        self.images, self.masks, self.prompts = self._load_dataset()
        
    def _load_dataset(self):
        """Load dataset paths and annotations"""
        images = []
        masks = []
        prompts = []
        
        # Load data paths and prompts from your data directory
        # This is a placeholder - implement according to your data structure
        data_path = os.path.join(self.data_root, self.split)
        image_path = os.path.join(data_path, 'images')
        mask_path = os.path.join(data_path, 'masks')
        prompt_file = os.path.join(data_path, 'prompts.txt')
        
        # Read image and mask paths
        for img_name in os.listdir(image_path):
            img_path = os.path.join(image_path, img_name)
            mask_name = img_name.replace('.jpg', '_mask.png')
            mask_path = os.path.join(mask_path, mask_name)
            
            if os.path.exists(mask_path):
                images.append(img_path)
                masks.append(mask_path)
        
        # Read prompts
        if os.path.exists(prompt_file):
            with open(prompt_file, 'r') as f:
                prompts = [line.strip() for line in f.readlines()]
        
        return images, masks, prompts
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image and mask
        image = cv2.imread(self.images[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.masks[idx], cv2.IMREAD_GRAYSCALE)
        
        # Apply transformations
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float() / 255.0
        
        # Get corresponding prompt
        prompt = self.prompts[idx]
        
        return {
            'image': image,
            'mask': mask,
            'prompt': prompt
        }
