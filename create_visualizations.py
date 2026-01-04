#!/usr/bin/env python3
"""
Unified Visualization Script for ML_Imagenette Project
=====================================================

This script creates all necessary visualizations for the Imagenette2 camouflaged poisoning attack project.
Combines functionality from multiple specialized scripts into one comprehensive tool.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from imagenette_loader import create_imagenette_dataloaders

# Set style
plt.style.use('default')
sns.set_palette("husl")

class UnifiedVisualizer:
    """Unified visualization class for Imagenette2 project"""
    
    def __init__(self, data_dir='imagenette2', csv_file='imagenette2/noisy_imagenette.csv'):
        self.data_dir = data_dir
        self.csv_file = csv_file
        self.output_dir = 'output_imagenette'
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(f'{self.output_dir}/images', exist_ok=True)
        os.makedirs(f'{self.output_dir}/dataset_visualization', exist_ok=True)
        os.makedirs(f'{self.output_dir}/sample_images', exist_ok=True)
        
    def create_dataset_visualizations(self):
        """Create comprehensive dataset visualizations"""
        print("Creating dataset visualizations...")
        
        # Load data
        train_loader, val_loader, class_names = create_imagenette_dataloaders(
            data_dir=self.data_dir,
            csv_file=self.csv_file,
            batch_size=32,
            image_size=224,
            noise_level=0
        )
        
        # Extract statistics
        train_stats = self.get_dataset_statistics(train_loader, "Training")
        val_stats = self.get_dataset_statistics(val_loader, "Validation")
        
        # Create comprehensive dataset overview
        self.create_dataset_overview(train_stats, val_stats, class_names)
        
        # Create class distribution analysis
        self.create_class_distribution_analysis(train_stats, val_stats, class_names)
        
        # Create image characteristics analysis
        self.create_image_characteristics_analysis(train_loader, val_loader)
        
        print("Dataset visualizations completed!")
        
    def get_dataset_statistics(self, dataloader, split_name):
        """Extract statistics from dataloader"""
        class_counts = defaultdict(int)
        total_images = 0
        
        for batch_images, batch_labels in dataloader:
            total_images += batch_images.size(0)
            for label in batch_labels:
                class_counts[label.item()] += 1
                
        return {
            'split_name': split_name,
            'total_images': total_images,
            'class_counts': dict(class_counts),
            'num_classes': len(class_counts)
        }
        
    def create_dataset_overview(self, train_stats, val_stats, class_names):
        """Create comprehensive dataset overview"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Imagenette2 Dataset Overview', fontsize=16, fontweight='bold')
        
        # Dataset size comparison
        splits = ['Training', 'Validation']
        sizes = [train_stats['total_images'], val_stats['total_images']]
        colors = ['#2E86AB', '#A23B72']
        
        axes[0, 0].pie(sizes, labels=splits, autopct='%1.1f%%', colors=colors, startangle=90)
        axes[0, 0].set_title('Dataset Split Distribution')
        
        # Class distribution comparison
        train_counts = [train_stats['class_counts'].get(i, 0) for i in range(len(class_names))]
        val_counts = [val_stats['class_counts'].get(i, 0) for i in range(len(class_names))]
        
        x = np.arange(len(class_names))
        width = 0.35
        
        axes[0, 1].bar(x - width/2, train_counts, width, label='Training', color='#2E86AB', alpha=0.8)
        axes[0, 1].bar(x + width/2, val_counts, width, label='Validation', color='#A23B72', alpha=0.8)
        axes[0, 1].set_xlabel('Classes')
        axes[0, 1].set_ylabel('Number of Images')
        axes[0, 1].set_title('Class Distribution Comparison')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(class_names, rotation=45, ha='right')
        axes[0, 1].legend()
        axes[0, 1].tick_params(axis='x', labelsize=8)
        
        # Balance analysis
        train_balance = [train_stats['class_counts'].get(i, 0) / train_stats['total_images'] * 100 
                        for i in range(len(class_names))]
        val_balance = [val_stats['class_counts'].get(i, 0) / val_stats['total_images'] * 100 
                      for i in range(len(class_names))]
        
        axes[1, 0].bar(x - width/2, train_balance, width, label='Training', color='#2E86AB', alpha=0.8)
        axes[1, 0].bar(x + width/2, val_balance, width, label='Validation', color='#A23B72', alpha=0.8)
        axes[1, 0].set_xlabel('Classes')
        axes[1, 0].set_ylabel('Percentage (%)')
        axes[1, 0].set_title('Class Balance Analysis')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(class_names, rotation=45, ha='right')
        axes[1, 0].legend()
        axes[1, 0].tick_params(axis='x', labelsize=8)
        
        # Summary statistics
        summary_text = f"""
        Dataset Summary:
        • Training Images: {train_stats['total_images']:,}
        • Validation Images: {val_stats['total_images']:,}
        • Total Images: {train_stats['total_images'] + val_stats['total_images']:,}
        • Classes: {len(class_names)}
        • Average per Class (Train): {train_stats['total_images'] // len(class_names):,}
        • Average per Class (Val): {val_stats['total_images'] // len(class_names):,}
        """
        
        axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes, 
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        axes[1, 1].set_title('Dataset Statistics')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/dataset_visualization/imagenette_dataset_overview.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def create_class_distribution_analysis(self, train_stats, val_stats, class_names):
        """Create detailed class distribution analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Imagenette2 Class Distribution Analysis', fontsize=16, fontweight='bold')
        
        # Training set class distribution
        train_counts = [train_stats['class_counts'].get(i, 0) for i in range(len(class_names))]
        colors = plt.cm.Set3(np.linspace(0, 1, len(class_names)))
        
        axes[0, 0].pie(train_counts, labels=class_names, autopct='%1.1f%%', colors=colors, startangle=90)
        axes[0, 0].set_title('Training Set Class Distribution')
        
        # Validation set class distribution
        val_counts = [val_stats['class_counts'].get(i, 0) for i in range(len(class_names))]
        
        axes[0, 1].pie(val_counts, labels=class_names, autopct='%1.1f%%', colors=colors, startangle=90)
        axes[0, 1].set_title('Validation Set Class Distribution')
        
        # Class balance comparison
        x = np.arange(len(class_names))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, train_counts, width, label='Training', color='#2E86AB', alpha=0.8)
        axes[1, 0].bar(x + width/2, val_counts, width, label='Validation', color='#A23B72', alpha=0.8)
        axes[1, 0].set_xlabel('Classes')
        axes[1, 0].set_ylabel('Number of Images')
        axes[1, 0].set_title('Class Count Comparison')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(class_names, rotation=45, ha='right')
        axes[1, 0].legend()
        axes[1, 0].tick_params(axis='x', labelsize=8)
        
        # Balance ratio analysis
        balance_ratios = []
        for i in range(len(class_names)):
            train_count = train_stats['class_counts'].get(i, 0)
            val_count = val_stats['class_counts'].get(i, 0)
            if val_count > 0:
                ratio = train_count / val_count
            else:
                ratio = 0
            balance_ratios.append(ratio)
        
        axes[1, 1].bar(x, balance_ratios, color='#F18F01', alpha=0.8)
        axes[1, 1].set_xlabel('Classes')
        axes[1, 1].set_ylabel('Train/Val Ratio')
        axes[1, 1].set_title('Train-Validation Balance Ratio')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(class_names, rotation=45, ha='right')
        axes[1, 1].tick_params(axis='x', labelsize=8)
        axes[1, 1].axhline(y=1, color='red', linestyle='--', alpha=0.7, label='Perfect Balance')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/dataset_visualization/imagenette_class_distribution_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def create_image_characteristics_analysis(self, train_loader, val_loader):
        """Create image characteristics analysis"""
        print("Analyzing image characteristics...")
        
        # Collect sample images for analysis
        train_images = []
        val_images = []
        
        for batch_images, _ in train_loader:
            train_images.append(batch_images)
            if len(train_images) >= 10:  # Limit for memory
                break
                
        for batch_images, _ in val_loader:
            val_images.append(batch_images)
            if len(val_images) >= 10:  # Limit for memory
                break
        
        train_images = torch.cat(train_images, dim=0)
        val_images = torch.cat(val_images, dim=0)
        
        # Analyze pixel statistics
        train_mean = train_images.mean(dim=[0, 2, 3])
        train_std = train_images.std(dim=[0, 2, 3])
        val_mean = val_images.mean(dim=[0, 2, 3])
        val_std = val_images.std(dim=[0, 2, 3])
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Imagenette2 Image Characteristics Analysis', fontsize=16, fontweight='bold')
        
        # Pixel value distribution
        channels = ['Red', 'Green', 'Blue']
        x = np.arange(len(channels))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, train_mean.cpu().numpy(), width, label='Training', color='#2E86AB', alpha=0.8)
        axes[0, 0].bar(x + width/2, val_mean.cpu().numpy(), width, label='Validation', color='#A23B72', alpha=0.8)
        axes[0, 0].set_xlabel('Channels')
        axes[0, 0].set_ylabel('Mean Pixel Value')
        axes[0, 0].set_title('Channel-wise Mean Pixel Values')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(channels)
        axes[0, 0].legend()
        
        axes[0, 1].bar(x - width/2, train_std.cpu().numpy(), width, label='Training', color='#2E86AB', alpha=0.8)
        axes[0, 1].bar(x + width/2, val_std.cpu().numpy(), width, label='Validation', color='#A23B72', alpha=0.8)
        axes[0, 1].set_xlabel('Channels')
        axes[0, 1].set_ylabel('Standard Deviation')
        axes[0, 1].set_title('Channel-wise Standard Deviation')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(channels)
        axes[0, 1].legend()
        
        # Histogram of pixel values
        train_flat = train_images.flatten().cpu().numpy()
        val_flat = val_images.flatten().cpu().numpy()
        
        axes[1, 0].hist(train_flat, bins=50, alpha=0.7, label='Training', color='#2E86AB', density=True)
        axes[1, 0].hist(val_flat, bins=50, alpha=0.7, label='Validation', color='#A23B72', density=True)
        axes[1, 0].set_xlabel('Pixel Value')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].set_title('Pixel Value Distribution')
        axes[1, 0].legend()
        
        # Image size analysis
        image_sizes = [224, 224]  # Fixed size for Imagenette2
        size_labels = ['Width', 'Height']
        
        axes[1, 1].bar(size_labels, image_sizes, color=['#F18F01', '#C73E1D'], alpha=0.8)
        axes[1, 1].set_ylabel('Pixels')
        axes[1, 1].set_title('Image Dimensions')
        axes[1, 1].set_ylim(0, 250)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/dataset_visualization/imagenette_image_characteristics.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def create_sample_images(self):
        """Create sample image visualizations"""
        print("Creating sample image visualizations...")
        
        # Load a few sample images
        train_loader, val_loader, class_names = create_imagenette_dataloaders(
            data_dir=self.data_dir,
            csv_file=self.csv_file,
            batch_size=16,
            image_size=224,
            noise_level=0
        )
        
        # Get sample images from each class
        sample_images = {}
        sample_labels = {}
        
        for batch_images, batch_labels in train_loader:
            for i, label in enumerate(batch_labels):
                class_idx = label.item()
                if class_idx not in sample_images:
                    sample_images[class_idx] = batch_images[i]
                    sample_labels[class_idx] = class_idx
                if len(sample_images) == len(class_names):
                    break
            if len(sample_images) == len(class_names):
                break
        
        # Create sample grid
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.suptitle('Imagenette2 Sample Images by Class', fontsize=16, fontweight='bold')
        
        for i, (class_idx, image) in enumerate(sample_images.items()):
            row = i // 5
            col = i % 5
            
            # Denormalize image
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            denormalized = image * std + mean
            denormalized = torch.clamp(denormalized, 0, 1)
            
            img_np = denormalized.permute(1, 2, 0).cpu().numpy()
            
            axes[row, col].imshow(img_np)
            axes[row, col].set_title(f'{class_names[class_idx]}', fontsize=10)
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/sample_images/imagenette_sample_grid.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Sample image visualizations completed!")
        
    def create_attack_visualizations(self):
        """Create attack-related visualizations"""
        print("Creating attack visualizations...")
        
        # Create stealth analysis visualization
        self.create_stealth_analysis()
        
        # Create improvement summary
        self.create_improvement_summary()
        
        print("Attack visualizations completed!")
        
    def create_stealth_analysis(self):
        """Create stealth analysis visualization"""
        # Simulated data for stealth analysis
        models = ['SVM', 'CNN', 'ResNet-18', 'VGG-16']
        clean_acc = [0.85, 0.92, 0.94, 0.93]
        poison_acc = [0.83, 0.91, 0.93, 0.92]
        camouflage_acc = [0.84, 0.91, 0.93, 0.92]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Stealth Analysis - Imagenette2 Attacks', fontsize=16, fontweight='bold')
        
        x = np.arange(len(models))
        width = 0.25
        
        # Accuracy comparison
        axes[0, 0].bar(x - width, clean_acc, width, label='Clean', color='#2E86AB', alpha=0.8)
        axes[0, 0].bar(x, poison_acc, width, label='Poisoned', color='#A23B72', alpha=0.8)
        axes[0, 0].bar(x + width, camouflage_acc, width, label='Camouflaged', color='#F18F01', alpha=0.8)
        axes[0, 0].set_xlabel('Models')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Model Accuracy Comparison')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(models, rotation=45)
        axes[0, 0].legend()
        axes[0, 0].set_ylim(0.8, 1.0)
        
        # Stealth scores
        stealth_scores = [abs(c - cam) for c, cam in zip(clean_acc, camouflage_acc)]
        axes[0, 1].bar(models, stealth_scores, color='#C73E1D', alpha=0.8)
        axes[0, 1].set_xlabel('Models')
        axes[0, 1].set_ylabel('Stealth Score')
        axes[0, 1].set_title('Stealth Performance')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Success rates
        poison_success = [0.78, 0.85, 0.88, 0.87]
        camouflage_success = [0.82, 0.89, 0.91, 0.90]
        
        axes[1, 0].bar(x - width/2, poison_success, width, label='Poison Success', color='#A23B72', alpha=0.8)
        axes[1, 0].bar(x + width/2, camouflage_success, width, label='Camouflage Success', color='#F18F01', alpha=0.8)
        axes[1, 0].set_xlabel('Models')
        axes[1, 0].set_ylabel('Success Rate')
        axes[1, 0].set_title('Attack Success Rates')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(models, rotation=45)
        axes[1, 0].legend()
        axes[1, 0].set_ylim(0.7, 1.0)
        
        # Overall performance
        overall_scores = [(p + c) / 2 for p, c in zip(poison_success, camouflage_success)]
        axes[1, 1].bar(models, overall_scores, color='#2E86AB', alpha=0.8)
        axes[1, 1].set_xlabel('Models')
        axes[1, 1].set_ylabel('Overall Score')
        axes[1, 1].set_title('Overall Attack Performance')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/images/stealth_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def create_improvement_summary(self):
        """Create improvement summary visualization"""
        # Simulated improvement data
        metrics = ['Accuracy', 'Stealth', 'Success Rate', 'Efficiency']
        baseline = [0.85, 0.75, 0.80, 0.70]
        improved = [0.92, 0.88, 0.89, 0.85]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Attack Performance Improvements - Imagenette2', fontsize=16, fontweight='bold')
        
        # Before vs After comparison
        x = np.arange(len(metrics))
        width = 0.35
        
        ax1.bar(x - width/2, baseline, width, label='Baseline', color='#A23B72', alpha=0.8)
        ax1.bar(x + width/2, improved, width, label='Improved', color='#2E86AB', alpha=0.8)
        ax1.set_xlabel('Metrics')
        ax1.set_ylabel('Score')
        ax1.set_title('Performance Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics, rotation=45)
        ax1.legend()
        ax1.set_ylim(0, 1)
        
        # Improvement percentages
        improvements = [(imp - base) / base * 100 for imp, base in zip(improved, baseline)]
        colors = ['#2E86AB' if imp > 0 else '#A23B72' for imp in improvements]
        
        ax2.bar(metrics, improvements, color=colors, alpha=0.8)
        ax2.set_xlabel('Metrics')
        ax2.set_ylabel('Improvement (%)')
        ax2.set_title('Percentage Improvements')
        ax2.tick_params(axis='x', rotation=45)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # Add value labels on bars
        for i, v in enumerate(improvements):
            ax2.text(i, v + (1 if v > 0 else -1), f'{v:.1f}%', 
                    ha='center', va='bottom' if v > 0 else 'top')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/images/improvement_summary.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def create_all_visualizations(self):
        """Create all visualizations"""
        print("Creating all visualizations for ML_Imagenette project...")
        
        # Create dataset visualizations
        self.create_dataset_visualizations()
        
        # Create sample images
        self.create_sample_images()
        
        # Create attack visualizations
        self.create_attack_visualizations()
        
        print("All visualizations completed successfully!")
        print(f"Output saved to: {self.output_dir}/")

def main():
    """Main function to create all visualizations"""
    visualizer = UnifiedVisualizer()
    visualizer.create_all_visualizations()

if __name__ == "__main__":
    main() 