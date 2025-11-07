# utils/data_loader.py
import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any
from torch.utils.data import Dataset, DataLoader
import torch
from torchvision import transforms
import json

class FabricDataset(Dataset):
    def __init__(self, image_dir: str, annotation_file: str = None, transform=None, 
                 mode: str = 'train', image_size: Tuple[int, int] = (256, 256)):
        self.image_dir = image_dir
        self.transform = transform
        self.image_size = image_size
        self.mode = mode
        
        self.image_paths = []
        self.labels = []
        self.annotations = {}
        
        self._load_images()
        
        if annotation_file and os.path.exists(annotation_file):
            self._load_annotations(annotation_file)
    
    def _load_images(self):
        supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        for filename in os.listdir(self.image_dir):
            if any(filename.lower().endswith(fmt) for fmt in supported_formats):
                self.image_paths.append(os.path.join(self.image_dir, filename))
                
                label = self._infer_label_from_filename(filename)
                self.labels.append(label)
    
    def _infer_label_from_filename(self, filename: str) -> int:
        filename_lower = filename.lower()
        
        if 'defect' in filename_lower or 'hole' in filename_lower or 'tear' in filename_lower:
            return 1
        elif 'stain' in filename_lower:
            return 2
        elif 'color_bleed' in filename_lower:
            return 3
        elif 'weaving' in filename_lower:
            return 4
        else:
            return 0
    
    def _load_annotations(self, annotation_file: str):
        with open(annotation_file, 'r') as f:
            annotations_data = json.load(f)
        
        for ann in annotations_data.get('annotations', []):
            image_id = ann.get('image_id')
            bbox = ann.get('bbox', [])
            category_id = ann.get('category_id', 0)
            
            if image_id not in self.annotations:
                self.annotations[image_id] = []
            
            self.annotations[image_id].append({
                'bbox': bbox,
                'category_id': category_id,
                'area': ann.get('area', 0)
            })
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        
        if image is None:
            return self.__getitem__((idx + 1) % len(self))
        
        image = cv2.resize(image, self.image_size)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        label = self.labels[idx]
        
        sample = {
            'image': image,
            'label': label,
            'image_path': image_path
        }
        
        image_id = os.path.basename(image_path)
        if image_id in self.annotations:
            sample['annotations'] = self.annotations[image_id]
        
        if self.transform:
            sample['image'] = self.transform(sample['image'])
        else:
            sample['image'] = transforms.ToTensor()(sample['image'])
        
        return sample

class FabricDataLoader:
    def __init__(self, data_dir: str, batch_size: int = 32, image_size: Tuple[int, int] = (256, 256)):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.image_size = image_size
        
        self.train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def create_data_loaders(self, train_ratio: float = 0.8, val_ratio: float = 0.1) -> Dict[str, DataLoader]:
        all_image_paths = []
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if any(file.lower().endswith(fmt) for fmt in ['.jpg', '.jpeg', '.png', '.bmp']):
                    all_image_paths.append(os.path.join(root, file))
        
        np.random.shuffle(all_image_paths)
        
        total_size = len(all_image_paths)
        train_size = int(total_size * train_ratio)
        val_size = int(total_size * val_ratio)
        
        train_paths = all_image_paths[:train_size]
        val_paths = all_image_paths[train_size:train_size + val_size]
        test_paths = all_image_paths[train_size + val_size:]
        
        train_dataset = self._create_dataset_from_paths(train_paths, self.train_transform)
        val_dataset = self._create_dataset_from_paths(val_paths, self.val_transform)
        test_dataset = self._create_dataset_from_paths(test_paths, self.val_transform)
        
        loaders = {
            'train': DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=4),
            'val': DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4),
            'test': DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4)
        }
        
        return loaders
    
    def _create_dataset_from_paths(self, image_paths: List[str], transform) -> Dataset:
        class PathDataset(Dataset):
            def __init__(self, paths, transform, image_size):
                self.paths = paths
                self.transform = transform
                self.image_size = image_size
            
            def __len__(self):
                return len(self.paths)
            
            def __getitem__(self, idx):
                image_path = self.paths[idx]
                image = cv2.imread(image_path)
                
                if image is None:
                    return self.__getitem__((idx + 1) % len(self))
                
                image = cv2.resize(image, self.image_size)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                label = self._infer_label(image_path)
                
                sample = {'image': image, 'label': label, 'image_path': image_path}
                
                if self.transform:
                    sample['image'] = self.transform(sample['image'])
                else:
                    sample['image'] = transforms.ToTensor()(sample['image'])
                
                return sample
            
            def _infer_label(self, path: str) -> int:
                filename = os.path.basename(path).lower()
                if 'defect' in filename or 'hole' in filename or 'tear' in filename:
                    return 1
                elif 'stain' in filename:
                    return 2
                elif 'color_bleed' in filename:
                    return 3
                elif 'weaving' in filename:
                    return 4
                else:
                    return 0
        
        return PathDataset(image_paths, transform, self.image_size)
    
    def load_single_image(self, image_path: str, apply_transform: bool = True) -> Dict[str, Any]:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        original_size = image.shape[:2]
        image = cv2.resize(image, self.image_size)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if apply_transform:
            image_tensor = self.val_transform(image_rgb)
        else:
            image_tensor = transforms.ToTensor()(image_rgb)
        
        return {
            'image_tensor': image_tensor.unsqueeze(0),
            'original_image': image,
            'original_size': original_size,
            'image_path': image_path
        }