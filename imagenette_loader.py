#!/usr/bin/env python3
"""
Imagenette2 Data Loader
========================

Comprehensive data loader for the Imagenette2 dataset with support for:
- Noisy labels at different levels (0%, 1%, 5%, 25%, 50%)
- Proper image preprocessing and augmentation
- Train/validation splits
- Multi-class classification support
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from collections import defaultdict
import random

class Imagenette2Dataset(Dataset):
    """Custom dataset class for Imagenette2 with noisy label support"""
    
    def __init__(self, data_dir, csv_file, split='train', noise_level=0, 
                 transform=None, target_transform=None):
        """
        Initialize the dataset
        
        Args:
            data_dir (str): Path to the imagenette2 directory
            csv_file (str): Path to the noisy_imagenette.csv file
            split (str): 'train' or 'val'
            noise_level (int): Noise level (0, 1, 5, 25, 50)
            transform: Image transformations
            target_transform: Label transformations
        """
        self.data_dir = data_dir
        self.split = split
        self.noise_level = noise_level
        self.transform = transform
        self.target_transform = target_transform
        
        # Load CSV data
        self.df = pd.read_csv(csv_file)
        
        # Filter by split
        if split == 'train':
            self.df = self.df[self.df['is_valid'] == False]
        else:  # val
            self.df = self.df[self.df['is_valid'] == True]
        
        # Get labels based on noise level
        if noise_level == 0:
            label_col = 'noisy_labels_0'
        elif noise_level == 1:
            label_col = 'noisy_labels_1'
        elif noise_level == 5:
            label_col = 'noisy_labels_5'
        elif noise_level == 25:
            label_col = 'noisy_labels_25'
        elif noise_level == 50:
            label_col = 'noisy_labels_50'
        else:
            raise ValueError(f"Invalid noise level: {noise_level}")
        
        self.labels = self.df[label_col].values
        self.paths = self.df['path'].values
        
        # Create label encoder
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.labels)
        self.encoded_labels = self.label_encoder.transform(self.labels)
        
        # Class names mapping
        self.class_names = {
            'n01440764': 'tench',
            'n02102040': 'english_springer',
            'n02979186': 'cassette_player',
            'n03000684': 'chain_saw',
            'n03028079': 'church',
            'n03394916': 'french_horn',
            'n03417042': 'garbage_truck',
            'n03425413': 'gas_pump',
            'n03445777': 'golf_ball',
            'n03888257': 'parachute'
        }
        
        print(f"Loaded {len(self.df)} {split} images with {noise_level}% noise level")
        print(f"Classes: {len(self.label_encoder.classes_)}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # Get image path and label
        img_path = os.path.join(self.data_dir, self.paths[idx])
        label = self.encoded_labels[idx]
        
        # Load and transform image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        if self.target_transform:
            label = self.target_transform(label)
        
        return image, label
    
    def get_class_names(self):
        """Get human-readable class names"""
        return [self.class_names.get(cls, cls) for cls in self.label_encoder.classes_]

def get_imagenette_transforms(image_size=224, augment=True):
    """
    Get image transformations for Imagenette2
    
    Args:
        image_size (int): Target image size
        augment (bool): Whether to apply data augmentation
    
    Returns:
        train_transform, val_transform: Transformation pipelines
    """
    if augment:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def create_imagenette_dataloaders(data_dir, csv_file, batch_size=32, 
                                 image_size=224, noise_level=0, augment=True):
    """
    Create train and validation dataloaders for Imagenette2
    
    Args:
        data_dir (str): Path to imagenette2 directory
        csv_file (str): Path to noisy_imagenette.csv
        batch_size (int): Batch size
        image_size (int): Target image size
        noise_level (int): Noise level (0, 1, 5, 25, 50)
        augment (bool): Whether to apply data augmentation
    
    Returns:
        train_loader, val_loader, class_names: Data loaders and class names
    """
    train_transform, val_transform = get_imagenette_transforms(image_size, augment)
    
    # Create datasets
    train_dataset = Imagenette2Dataset(
        data_dir=data_dir,
        csv_file=csv_file,
        split='train',
        noise_level=noise_level,
        transform=train_transform
    )
    
    val_dataset = Imagenette2Dataset(
        data_dir=data_dir,
        csv_file=csv_file,
        split='val',
        noise_level=noise_level,
        transform=val_transform
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    class_names = train_dataset.get_class_names()
    
    return train_loader, val_loader, class_names

def analyze_imagenette_dataset(data_dir, csv_file):
    """
    Analyze the Imagenette2 dataset and print statistics
    
    Args:
        data_dir (str): Path to imagenette2 directory
        csv_file (str): Path to noisy_imagenette.csv
    """
    print("=" * 60)
    print("IMAGENETTE2 DATASET ANALYSIS")
    print("=" * 60)
    
    # Load CSV data
    df = pd.read_csv(csv_file)
    
    # Basic statistics
    print(f"Total images: {len(df)}")
    print(f"Training images: {len(df[df['is_valid'] == False])}")
    print(f"Validation images: {len(df[df['is_valid'] == True])}")
    
    # Class distribution
    print("\nClass Distribution:")
    for noise_col in ['noisy_labels_0', 'noisy_labels_1', 'noisy_labels_5', 'noisy_labels_25', 'noisy_labels_50']:
        print(f"\n{noise_col}:")
        class_counts = df[noise_col].value_counts()
        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count}")
    
    # Noise analysis
    print("\nNoise Analysis:")
    for noise_col in ['noisy_labels_1', 'noisy_labels_5', 'noisy_labels_25', 'noisy_labels_50']:
        noise_rate = (df[noise_col] != df['noisy_labels_0']).mean() * 100
        print(f"  {noise_col}: {noise_rate:.1f}% label noise")
    
    # Image path verification
    print("\nImage Path Verification:")
    train_paths = df[df['is_valid'] == False]['path'].values
    val_paths = df[df['is_valid'] == True]['path'].values
    
    train_exists = sum(1 for path in train_paths if os.path.exists(os.path.join(data_dir, path)))
    val_exists = sum(1 for path in val_paths if os.path.exists(os.path.join(data_dir, path)))
    
    print(f"  Training images found: {train_exists}/{len(train_paths)}")
    print(f"  Validation images found: {val_exists}/{len(val_paths)}")
    
    print("=" * 60)

def visualize_imagenette_samples(data_dir, csv_file, num_samples=16, noise_level=0):
    """
    Visualize sample images from Imagenette2 dataset
    
    Args:
        data_dir (str): Path to imagenette2 directory
        csv_file (str): Path to noisy_imagenette.csv
        num_samples (int): Number of samples to visualize
        noise_level (int): Noise level to use
    """
    # Create dataset
    dataset = Imagenette2Dataset(
        data_dir=data_dir,
        csv_file=csv_file,
        split='train',
        noise_level=noise_level,
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
    )
    
    # Get random samples
    indices = random.sample(range(len(dataset)), num_samples)
    
    # Create subplot
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()
    
    class_names = dataset.get_class_names()
    
    for i, idx in enumerate(indices):
        image, label = dataset[idx]
        
        # Convert tensor to numpy for visualization
        image_np = image.permute(1, 2, 0).numpy()
        image_np = np.clip(image_np, 0, 1)
        
        axes[i].imshow(image_np)
        axes[i].set_title(f"{class_names[label]}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('imagenette_samples.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Sample images saved as 'imagenette_samples.png'")

def get_imagenette_statistics(data_dir, csv_file):
    """
    Get comprehensive statistics about the Imagenette2 dataset
    
    Args:
        data_dir (str): Path to imagenette2 directory
        csv_file (str): Path to noisy_imagenette.csv
    
    Returns:
        dict: Statistics dictionary
    """
    df = pd.read_csv(csv_file)
    
    stats = {
        'total_images': len(df),
        'train_images': len(df[df['is_valid'] == False]),
        'val_images': len(df[df['is_valid'] == True]),
        'classes': df['noisy_labels_0'].nunique(),
        'noise_levels': {
            '0%': 0,
            '1%': (df['noisy_labels_1'] != df['noisy_labels_0']).mean() * 100,
            '5%': (df['noisy_labels_5'] != df['noisy_labels_0']).mean() * 100,
            '25%': (df['noisy_labels_25'] != df['noisy_labels_0']).mean() * 100,
            '50%': (df['noisy_labels_50'] != df['noisy_labels_0']).mean() * 100
        },
        'class_distribution': df['noisy_labels_0'].value_counts().to_dict()
    }
    
    return stats

if __name__ == "__main__":
    # Example usage
    data_dir = "imagenette2"
    csv_file = "imagenette2/noisy_imagenette.csv"
    
    # Analyze dataset
    analyze_imagenette_dataset(data_dir, csv_file)
    
    # Get statistics
    stats = get_imagenette_statistics(data_dir, csv_file)
    print("\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Create dataloaders
    train_loader, val_loader, class_names = create_imagenette_dataloaders(
        data_dir=data_dir,
        csv_file=csv_file,
        batch_size=32,
        noise_level=0,
        augment=True
    )
    
    print(f"\nCreated dataloaders with {len(class_names)} classes:")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")
    
    # Visualize samples
    visualize_imagenette_samples(data_dir, csv_file, num_samples=16, noise_level=0) 