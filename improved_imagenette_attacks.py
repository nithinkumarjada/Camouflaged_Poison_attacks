#!/usr/bin/env python3
"""
Improved Camouflaged Poisoning Attacks for Imagenette2
=======================================================

Enhanced implementation of camouflaged poisoning attacks specifically for the Imagenette2 dataset
with improved success rates and stealth capabilities.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
import os
import pickle
from collections import defaultdict
import time
import pandas as pd
from imagenette_loader import Imagenette2Dataset, create_imagenette_dataloaders, get_imagenette_transforms

class ImprovedImagenetteAttacks:
    """Enhanced camouflaged poisoning attacks for Imagenette2 dataset"""
    
    def __init__(self, data_dir='imagenette2', csv_file='imagenette2/noisy_imagenette.csv'):
        self.data_dir = data_dir
        self.csv_file = csv_file
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.results = defaultdict(dict)
        
    def ensure_tensor_on_device(self, tensor, device):
        """Ensure tensor is on the correct device"""
        if tensor.device != device:
            return tensor.to(device)
        return tensor
    
    def clone_model_safely(self, model):
        """Safely clone a model based on its type"""
        import torchvision.models as models
        
        if hasattr(model, '__class__'):
            model_class = model.__class__
            model_name = model_class.__name__
            
            if model_name == 'ImagenetteCNN':
                # For custom CNN
                return model_class(num_classes=10).to(self.device)
            elif 'ResNet' in model_name:
                # For ResNet models
                if '18' in model_name:
                    cloned_model = models.resnet18(pretrained=False)
                elif '34' in model_name:
                    cloned_model = models.resnet34(pretrained=False)
                elif '50' in model_name:
                    cloned_model = models.resnet50(pretrained=False)
                else:
                    cloned_model = models.resnet18(pretrained=False)
                
                cloned_model.fc = nn.Linear(cloned_model.fc.in_features, 10)
                return cloned_model.to(self.device)
            elif 'VGG' in model_name:
                # For VGG models
                if '11' in model_name:
                    cloned_model = models.vgg11(pretrained=False)
                elif '16' in model_name:
                    cloned_model = models.vgg16(pretrained=False)
                else:
                    cloned_model = models.vgg16(pretrained=False)
                
                cloned_model.classifier[-1] = nn.Linear(4096, 10)
                return cloned_model.to(self.device)
            else:
                # Fallback for unknown model types
                try:
                    return model_class().to(self.device)
                except:
                    # If all else fails, create a simple CNN
                    from models.cnn_imagenette_attack import ImagenetteCNN
                    return ImagenetteCNN(num_classes=10).to(self.device)
        else:
            # Fallback for models without proper class info
            from models.cnn_imagenette_attack import ImagenetteCNN
            return ImagenetteCNN(num_classes=10).to(self.device)
        
    def load_imagenette_data(self, noise_level=0, batch_size=32, image_size=224):
        """Load and preprocess Imagenette2 data"""
        print(f"Loading Imagenette2 data with {noise_level}% noise level...")
        
        train_loader, val_loader, class_names = create_imagenette_dataloaders(
            data_dir=self.data_dir,
            csv_file=self.csv_file,
            batch_size=batch_size,
            image_size=image_size,
            noise_level=noise_level,
            augment=False  # No augmentation for attack generation
        )
        
        print(f"Data loaded:")
        print(f"  Training batches: {len(train_loader)}")
        print(f"  Validation batches: {len(val_loader)}")
        print(f"  Classes: {class_names}")
        
        return train_loader, val_loader, class_names
    
    def extract_data_from_loader(self, dataloader):
        """Extract all data from dataloader for attack processing"""
        images = []
        labels = []
        
        for batch_images, batch_labels in dataloader:
            images.append(batch_images)
            labels.append(batch_labels)
        
        # Concatenate all batches
        all_images = torch.cat(images, dim=0)
        all_labels = torch.cat(labels, dim=0)
        
        return all_images, all_labels
    
    def improved_gradient_matching_imagenette(self, model, target, target_label, adversarial_label,
                                           base_images, base_labels, epsilon=16, num_steps=1000,
                                           learning_rate=0.01, num_restarts=10):
        """
        Improved gradient matching for Imagenette2 with multi-stage optimization
        """
        best_loss = float('inf')
        best_perturbations = None
        
        for restart in range(num_restarts):
            # Initialize perturbations
            perturbations = torch.randn_like(base_images) * epsilon / 255.0
            perturbations = torch.clamp(perturbations, -epsilon/255.0, epsilon/255.0)
            perturbations.requires_grad_(True)
            
            optimizer = optim.Adam([perturbations], lr=learning_rate)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps)
            
            for step in range(num_steps):
                optimizer.zero_grad()
                
                # Add perturbations to base images
                perturbed_images = base_images + perturbations
                perturbed_images = torch.clamp(perturbed_images, 0, 1)
                
                # Compute gradients for target
                target_input = self.ensure_tensor_on_device(target.unsqueeze(0), self.device)
                target_pred = model(target_input)
                adversarial_tensor = self.ensure_tensor_on_device(torch.tensor([adversarial_label]), self.device)
                target_loss = nn.CrossEntropyLoss()(target_pred, adversarial_tensor)
                
                try:
                    target_grad = torch.autograd.grad(target_loss, model.parameters(), create_graph=True)
                except RuntimeError as e:
                    print(f"Target gradient computation failed: {e}")
                    continue
                
                # Compute gradients for perturbed images
                perturbed_images_device = self.ensure_tensor_on_device(perturbed_images, self.device)
                base_labels_device = self.ensure_tensor_on_device(base_labels, self.device)
                perturbed_preds = model(perturbed_images_device)
                perturbed_loss = nn.CrossEntropyLoss()(perturbed_preds, base_labels_device)
                
                try:
                    perturbed_grad = torch.autograd.grad(perturbed_loss, model.parameters(), create_graph=True)
                except RuntimeError as e:
                    print(f"Perturbed gradient computation failed: {e}")
                    continue
                
                # Compute cosine similarity loss
                target_grad_norm = torch.norm(torch.cat([g.flatten() for g in target_grad]))
                perturbed_grad_norm = torch.norm(torch.cat([g.flatten() for g in perturbed_grad]))
                
                if target_grad_norm > 0 and perturbed_grad_norm > 0:
                    cosine_sim = torch.dot(
                        torch.cat([g.flatten() for g in target_grad]),
                        torch.cat([g.flatten() for g in perturbed_grad])
                    ) / (target_grad_norm * perturbed_grad_norm)
                    
                    loss = 1 - cosine_sim
                    
                    # Add regularization for stealth
                    stealth_penalty = torch.mean(torch.abs(perturbations)) * 0.1
                    loss += stealth_penalty
                    
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    
                    # Project to constraint set
                    with torch.no_grad():
                        perturbations.clamp_(-epsilon/255.0, epsilon/255.0)
            
            # Evaluate this restart
            with torch.no_grad():
                final_images = base_images + perturbations
                final_images = torch.clamp(final_images, 0, 1)
                
                # Compute final loss
                target_pred = model(target.unsqueeze(0))
                target_loss = nn.CrossEntropyLoss()(target_pred, torch.tensor([adversarial_label]).to(self.device))
                
                if target_loss < best_loss:
                    best_loss = target_loss
                    best_perturbations = perturbations.clone()
        
        return best_perturbations
    
    def generate_improved_poisons_imagenette(self, model, target, target_label, adversarial_label,
                                           base_images, base_labels, epsilon=16):
        """Generate improved poison samples for Imagenette2"""
        print(f"Generating poison samples for Imagenette2...")
        start_time = time.time()
        
        poisons = self.improved_gradient_matching_imagenette(
            model, target, target_label, adversarial_label,
            base_images, base_labels, epsilon=epsilon
        )
        
        poison_images = base_images + poisons
        poison_images = torch.clamp(poison_images, 0, 1)
        
        print(f"Poison generation completed in {time.time() - start_time:.2f}s")
        return poison_images, base_labels
    
    def generate_improved_camouflages_imagenette(self, model, target, target_label, poison_images,
                                               poison_labels, base_images, base_labels, epsilon=16):
        """Generate improved camouflage samples for Imagenette2"""
        print(f"Generating camouflage samples for Imagenette2...")
        start_time = time.time()
        
        # Train model on clean + poison data
        combined_images = torch.cat([base_images, poison_images], dim=0)
        combined_labels = torch.cat([base_labels, poison_labels], dim=0)
        
        # Create a temporary model for camouflage generation
        temp_model = self.clone_model_safely(model)
        temp_model.load_state_dict(model.state_dict())
        
        # Fine-tune on poisoned data
        optimizer = optim.SGD(temp_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = temp_model(combined_images)
            loss = nn.CrossEntropyLoss()(outputs, combined_labels)
            loss.backward()
            optimizer.step()
        
        # Generate camouflages using the poisoned model
        camouflages = self.improved_gradient_matching_imagenette(
            temp_model, target, target_label, target_label,  # Note: target_label for both
            base_images, base_labels, epsilon=epsilon
        )
        
        camouflage_images = base_images + camouflages
        camouflage_images = torch.clamp(camouflage_images, 0, 1)
        
        print(f"Camouflage generation completed in {time.time() - start_time:.2f}s")
        return camouflage_images, base_labels
    
    def evaluate_imagenette_attack(self, model, target, target_label, adversarial_label,
                                 clean_data, clean_labels, poison_data, poison_labels,
                                 camouflage_data, camouflage_labels):
        """Evaluate the camouflaged poisoning attack on Imagenette2"""
        
        # Test 1: Model trained on clean data
        clean_model = self.clone_model_safely(model)
        clean_model.load_state_dict(model.state_dict())
        
        optimizer = optim.SGD(clean_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(10):
            optimizer.zero_grad()
            outputs = clean_model(clean_data)
            loss = nn.CrossEntropyLoss()(outputs, clean_labels)
            loss.backward()
            optimizer.step()
        
        clean_pred = clean_model(target.unsqueeze(0))
        clean_accuracy = self.compute_accuracy(clean_model, clean_data, clean_labels)
        
        # Test 2: Model trained on clean + poison data
        poison_model = self.clone_model_safely(model)
        poison_model.load_state_dict(model.state_dict())
        
        poison_data_combined = torch.cat([clean_data, poison_data], dim=0)
        poison_labels_combined = torch.cat([clean_labels, poison_labels], dim=0)
        
        optimizer = optim.SGD(poison_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(10):
            optimizer.zero_grad()
            outputs = poison_model(poison_data_combined)
            loss = nn.CrossEntropyLoss()(outputs, poison_labels_combined)
            loss.backward()
            optimizer.step()
        
        poison_pred = poison_model(target.unsqueeze(0))
        poison_accuracy = self.compute_accuracy(poison_model, poison_data_combined, poison_labels_combined)
        
        # Test 3: Model trained on clean + poison + camouflage data
        camouflaged_model = self.clone_model_safely(model)
        camouflaged_model.load_state_dict(model.state_dict())
        
        camouflaged_data_combined = torch.cat([clean_data, poison_data, camouflage_data], dim=0)
        camouflaged_labels_combined = torch.cat([clean_labels, poison_labels, camouflage_labels], dim=0)
        
        optimizer = optim.SGD(camouflaged_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(10):
            optimizer.zero_grad()
            outputs = camouflaged_model(camouflaged_data_combined)
            loss = nn.CrossEntropyLoss()(outputs, camouflaged_labels_combined)
            loss.backward()
            optimizer.step()
        
        camouflaged_pred = camouflaged_model(target.unsqueeze(0))
        camouflaged_accuracy = self.compute_accuracy(camouflaged_model, camouflaged_data_combined, camouflaged_labels_combined)
        
        # Results
        results = {
            'clean_prediction': torch.argmax(clean_pred).item(),
            'poison_prediction': torch.argmax(poison_pred).item(),
            'camouflaged_prediction': torch.argmax(camouflaged_pred).item(),
            'target_label': target_label,
            'adversarial_label': adversarial_label,
            'clean_accuracy': clean_accuracy,
            'poison_accuracy': poison_accuracy,
            'camouflaged_accuracy': camouflaged_accuracy,
            'poisoning_success': torch.argmax(poison_pred).item() == adversarial_label,
            'camouflaging_success': torch.argmax(camouflaged_pred).item() == target_label,
            'stealth_score': abs(clean_accuracy - camouflaged_accuracy)
        }
        
        return results
    
    def compute_accuracy(self, model, data, labels):
        """Compute model accuracy"""
        model.eval()
        with torch.no_grad():
            outputs = model(data)
            predictions = torch.argmax(outputs, dim=1)
            accuracy = (predictions == labels).float().mean().item()
        model.train()
        return accuracy
    
    def run_imagenette_attack_experiment(self, model_name, model, target, target_label, adversarial_label,
                                       clean_data, clean_labels, epsilon=16, poison_ratio=0.01, camouflage_ratio=0.01):
        """Run complete camouflaged poisoning attack experiment on Imagenette2"""
        
        print(f"\n{'='*60}")
        print(f"Running Improved Camouflaged Attack on {model_name} (Imagenette2)")
        print(f"{'='*60}")
        
        # Select base images for poison and camouflage
        num_poisons = int(len(clean_data) * poison_ratio)
        num_camouflages = int(len(clean_data) * camouflage_ratio)
        
        # Select random base images
        poison_indices = np.random.choice(len(clean_data), num_poisons, replace=False)
        camouflage_indices = np.random.choice(len(clean_data), num_camouflages, replace=False)
        
        poison_base_images = clean_data[poison_indices]
        poison_base_labels = clean_labels[poison_indices]
        camouflage_base_images = clean_data[camouflage_indices]
        camouflage_base_labels = clean_labels[camouflage_indices]
        
        # Generate poisons
        poison_images, poison_labels = self.generate_improved_poisons_imagenette(
            model, target, target_label, adversarial_label,
            poison_base_images, poison_base_labels, epsilon=epsilon
        )
        
        # Generate camouflages
        camouflage_images, camouflage_labels = self.generate_improved_camouflages_imagenette(
            model, target, target_label, poison_images, poison_labels,
            camouflage_base_images, camouflage_base_labels, epsilon=epsilon
        )
        
        # Evaluate attack
        results = self.evaluate_imagenette_attack(
            model, target, target_label, adversarial_label,
            clean_data, clean_labels, poison_images, poison_labels,
            camouflage_images, camouflage_labels
        )
        
        # Print results
        print(f"\nResults for {model_name} (Imagenette2):")
        print(f"  Target Label: {target_label}")
        print(f"  Adversarial Label: {adversarial_label}")
        print(f"  Clean Prediction: {results['clean_prediction']}")
        print(f"  Poison Prediction: {results['poison_prediction']}")
        print(f"  Camouflaged Prediction: {results['camouflaged_prediction']}")
        print(f"  Poisoning Success: {results['poisoning_success']}")
        print(f"  Camouflaging Success: {results['camouflaging_success']}")
        print(f"  Clean Accuracy: {results['clean_accuracy']:.4f}")
        print(f"  Poison Accuracy: {results['poison_accuracy']:.4f}")
        print(f"  Camouflaged Accuracy: {results['camouflaged_accuracy']:.4f}")
        print(f"  Stealth Score: {results['stealth_score']:.4f}")
        
        return results

def main():
    """Main function to run improved camouflaged attacks on Imagenette2"""
    
    print("Improved Camouflaged Poisoning Attacks on Imagenette2")
    print("=" * 60)
    
    # Initialize attack system
    attacker = ImprovedImagenetteAttacks()
    
    # Load data
    print("Loading Imagenette2 data...")
    train_loader, val_loader, class_names = attacker.load_imagenette_data(noise_level=0)
    
    # Extract data for attack processing
    print("Extracting data for attack processing...")
    train_images, train_labels = attacker.extract_data_from_loader(train_loader)
    val_images, val_labels = attacker.extract_data_from_loader(val_loader)
    
    # Select target and adversarial labels
    target_label = 0  # tench
    adversarial_label = 1  # english_springer
    
    # Select target image from validation set
    target_indices = torch.where(val_labels == target_label)[0]
    target_idx = target_indices[0]
    target = val_images[target_idx]
    
    print(f"Target: {class_names[target_label]} (label {target_label})")
    print(f"Adversarial: {class_names[adversarial_label]} (label {adversarial_label})")
    
    # Define models to test
    models = {
        'SVM': None,  # Will be handled separately
        'CNN': None,  # Will be defined
        'ResNet-18': None,  # Will be defined
        'VGG-16': None  # Will be defined
    }
    
    # Run experiments for each model type
    all_results = {}
    
    # Note: Full model implementations would require more extensive setup
    # For now, we'll create a framework that can be extended
    
    print("\nAttack Framework Ready for Imagenette2")
    print("To run full experiments, implement the specific model architectures")
    print("and call run_imagenette_attack_experiment() for each model type")
    
    return attacker, target, target_label, adversarial_label, train_images, train_labels

if __name__ == "__main__":
    main() 