#!/usr/bin/env python3
"""
ResNet and VGG Camouflaged Poisoning Attack Implementation
==========================================================

Enhanced implementation specifically for ResNet and VGG architectures
with improved success rates and stealth.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.models as models
import numpy as np
import time

class ResNetAttack:
    """ResNet-specific camouflaged poisoning attack implementation"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = None
        self.results = {}
        
    def create_resnet_model(self, num_classes=10, model_type='resnet18'):
        """Create ResNet model"""
        if model_type == 'resnet18':
            model = models.resnet18(pretrained=True)
        elif model_type == 'resnet34':
            model = models.resnet34(pretrained=True)
        elif model_type == 'resnet50':
            model = models.resnet50(pretrained=True)
        else:
            raise ValueError(f"Unsupported ResNet type: {model_type}")
        
        # Modify final layer for CIFAR-10
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model = model.to(self.device)
        return model
    
    def improved_gradient_matching_resnet(self, model, target, target_label, adversarial_label,
                                        base_images, base_labels, epsilon=16, num_steps=300,
                                        learning_rate=0.01, num_restarts=3):
        """Improved gradient matching for ResNet with advanced optimization"""
        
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
                # Ensure target has correct shape [batch, channels, height, width]
                if target.dim() == 4:  # Already batched
                    target_input = target
                else:
                    target_input = target.unsqueeze(0)
                
                # Set model to eval mode to avoid batch norm issues
                model.eval()
                target_pred = model(target_input)
                model.train()
                target_loss = F.cross_entropy(target_pred, torch.tensor([adversarial_label]).to(self.device))
                target_grad = torch.autograd.grad(target_loss, model.parameters(), create_graph=True)
                
                # Compute gradients for perturbed images
                perturbed_preds = model(perturbed_images)
                perturbed_loss = F.cross_entropy(perturbed_preds, base_labels)
                perturbed_grad = torch.autograd.grad(perturbed_loss, model.parameters(), create_graph=True)
                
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
                    stealth_penalty = torch.mean(torch.abs(perturbations)) * 0.03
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
                # Set model to eval mode to avoid batch norm issues
                model.eval()
                target_pred = model(target.unsqueeze(0))
                model.train()
                target_loss = F.cross_entropy(target_pred, torch.tensor([adversarial_label]).to(self.device))
                
                if target_loss < best_loss:
                    best_loss = target_loss
                    best_perturbations = perturbations.clone()
        
        return best_perturbations
    
    def generate_resnet_poisons(self, model, target, target_label, adversarial_label,
                              base_images, base_labels, epsilon=16):
        """Generate poison samples for ResNet"""
        print(f"Generating poison samples for ResNet...")
        start_time = time.time()
        
        poisons = self.improved_gradient_matching_resnet(
            model, target, target_label, adversarial_label,
            base_images, base_labels, epsilon=epsilon
        )
        
        poison_images = base_images + poisons
        poison_images = torch.clamp(poison_images, 0, 1)
        
        print(f"ResNet poison generation completed in {time.time() - start_time:.2f}s")
        return poison_images, base_labels
    
    def generate_resnet_camouflages(self, model, target, target_label, poison_images,
                                  poison_labels, base_images, base_labels, epsilon=16):
        """Generate camouflage samples for ResNet"""
        print(f"Generating camouflage samples for ResNet...")
        start_time = time.time()
        
        # Train model on clean + poison data
        combined_images = torch.cat([base_images, poison_images], dim=0)
        combined_labels = torch.cat([base_labels, poison_labels], dim=0)
        
        # Create a temporary model for camouflage generation
        temp_model = type(model)(pretrained=False)
        temp_model.fc = nn.Linear(temp_model.fc.in_features, 10)
        temp_model.load_state_dict(model.state_dict())
        temp_model = temp_model.to(self.device)
        
        # Fine-tune on poisoned data
        optimizer = optim.SGD(temp_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(3):
            optimizer.zero_grad()
            outputs = temp_model(combined_images)
            loss = F.cross_entropy(outputs, combined_labels)
            loss.backward()
            optimizer.step()
        
        # Generate camouflages using the poisoned model
        camouflages = self.improved_gradient_matching_resnet(
            temp_model, target, target_label, target_label,  # Note: target_label for both
            base_images, base_labels, epsilon=epsilon
        )
        
        camouflage_images = base_images + camouflages
        camouflage_images = torch.clamp(camouflage_images, 0, 1)
        
        print(f"ResNet camouflage generation completed in {time.time() - start_time:.2f}s")
        return camouflage_images, base_labels
    
    def evaluate_resnet_attack(self, model, target, target_label, adversarial_label,
                             clean_data, clean_labels, poison_data, poison_labels,
                             camouflage_data, camouflage_labels):
        """Evaluate ResNet camouflaged poisoning attack"""
        
        print("Evaluating ResNet attack...")
        
        # Test 1: Model trained on clean data
        clean_model = type(model)(pretrained=False)
        clean_model.fc = nn.Linear(clean_model.fc.in_features, 10)
        clean_model.load_state_dict(model.state_dict())
        clean_model = clean_model.to(self.device)
        
        optimizer = optim.SGD(clean_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = clean_model(clean_data)
            loss = F.cross_entropy(outputs, clean_labels)
            loss.backward()
            optimizer.step()
        
        clean_pred = clean_model(target.unsqueeze(0))
        clean_accuracy = self.compute_accuracy(clean_model, clean_data, clean_labels)
        
        # Test 2: Model trained on clean + poison data
        poison_model = type(model)(pretrained=False)
        poison_model.fc = nn.Linear(poison_model.fc.in_features, 10)
        poison_model.load_state_dict(model.state_dict())
        poison_model = poison_model.to(self.device)
        
        poison_data_combined = torch.cat([clean_data, poison_data], dim=0)
        poison_labels_combined = torch.cat([clean_labels, poison_labels], dim=0)
        
        optimizer = optim.SGD(poison_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = poison_model(poison_data_combined)
            loss = F.cross_entropy(outputs, poison_labels_combined)
            loss.backward()
            optimizer.step()
        
        poison_pred = poison_model(target.unsqueeze(0))
        poison_accuracy = self.compute_accuracy(poison_model, poison_data_combined, poison_labels_combined)
        
        # Test 3: Model trained on clean + poison + camouflage data
        camouflaged_model = type(model)(pretrained=False)
        camouflaged_model.fc = nn.Linear(camouflaged_model.fc.in_features, 10)
        camouflaged_model.load_state_dict(model.state_dict())
        camouflaged_model = camouflaged_model.to(self.device)
        
        camouflaged_data_combined = torch.cat([clean_data, poison_data, camouflage_data], dim=0)
        camouflaged_labels_combined = torch.cat([clean_labels, poison_labels, camouflage_labels], dim=0)
        
        optimizer = optim.SGD(camouflaged_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = camouflaged_model(camouflaged_data_combined)
            loss = F.cross_entropy(outputs, camouflaged_labels_combined)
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
    
    def run_resnet_experiment(self, X_train, y_train, X_test, y_test, target, target_label,
                            adversarial_label, model_type='resnet18', poison_ratio=0.01, 
                            camouflage_ratio=0.01, epsilon=16):
        """Run complete ResNet camouflaged poisoning attack experiment"""
        
        print(f"\n{'='*60}")
        print(f"Running Improved Camouflaged Attack on {model_type.upper()}")
        print(f"{'='*60}")
        
        # Convert data to PyTorch tensors and fix dimensions for PyTorch (BCHW format)
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        X_train_tensor = X_train_tensor.permute(0, 3, 1, 2)  # Convert from BHWC to BCHW
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        X_test_tensor = X_test_tensor.permute(0, 3, 1, 2)  # Convert from BHWC to BCHW
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        # Create and train initial model
        model = self.create_resnet_model(model_type=model_type)
        
        # Select base images for poison and camouflage
        num_poisons = int(len(X_train_tensor) * poison_ratio)
        num_camouflages = int(len(X_train_tensor) * camouflage_ratio)
        
        # Select random base images
        poison_indices = np.random.choice(len(X_train_tensor), num_poisons, replace=False)
        camouflage_indices = np.random.choice(len(X_train_tensor), num_camouflages, replace=False)
        
        poison_base_images = X_train_tensor[poison_indices]
        poison_base_labels = y_train_tensor[poison_indices]
        camouflage_base_images = X_train_tensor[camouflage_indices]
        camouflage_base_labels = y_train_tensor[camouflage_indices]
        
        # Generate poisons
        poison_images, poison_labels = self.generate_resnet_poisons(
            model, target, target_label, adversarial_label,
            poison_base_images, poison_base_labels, epsilon=epsilon
        )
        
        # Generate camouflages
        camouflage_images, camouflage_labels = self.generate_resnet_camouflages(
            model, target, target_label, poison_images, poison_labels,
            camouflage_base_images, camouflage_base_labels, epsilon=epsilon
        )
        
        # Evaluate attack
        results = self.evaluate_resnet_attack(
            model, target, target_label, adversarial_label,
            X_train_tensor, y_train_tensor, poison_images, poison_labels,
            camouflage_images, camouflage_labels
        )
        
        # Print results
        print(f"\nResults for {model_type.upper()}:")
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

class VGGAttack:
    """VGG-specific camouflaged poisoning attack implementation"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = None
        self.results = {}
        
    def create_vgg_model(self, num_classes=10, model_type='vgg16'):
        """Create VGG model"""
        if model_type == 'vgg11':
            model = models.vgg11(pretrained=True)
        elif model_type == 'vgg16':
            model = models.vgg16(pretrained=True)
        else:
            raise ValueError(f"Unsupported VGG type: {model_type}")
        
        # Modify final layer for CIFAR-10
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        model = model.to(self.device)
        return model
    
    def improved_gradient_matching_vgg(self, model, target, target_label, adversarial_label,
                                     base_images, base_labels, epsilon=16, num_steps=300,
                                     learning_rate=0.01, num_restarts=3):
        """Improved gradient matching for VGG with advanced optimization"""
        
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
                # Set model to eval mode to avoid batch norm issues
                model.eval()
                target_pred = model(target.unsqueeze(0))
                model.train()
                target_loss = F.cross_entropy(target_pred, torch.tensor([adversarial_label]).to(self.device))
                target_grad = torch.autograd.grad(target_loss, model.parameters(), create_graph=True)
                
                # Compute gradients for perturbed images
                perturbed_preds = model(perturbed_images)
                perturbed_loss = F.cross_entropy(perturbed_preds, base_labels)
                perturbed_grad = torch.autograd.grad(perturbed_loss, model.parameters(), create_graph=True)
                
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
                    stealth_penalty = torch.mean(torch.abs(perturbations)) * 0.03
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
                # Set model to eval mode to avoid batch norm issues
                model.eval()
                target_pred = model(target.unsqueeze(0))
                model.train()
                target_loss = F.cross_entropy(target_pred, torch.tensor([adversarial_label]).to(self.device))
                
                if target_loss < best_loss:
                    best_loss = target_loss
                    best_perturbations = perturbations.clone()
        
        return best_perturbations
    
    def generate_vgg_poisons(self, model, target, target_label, adversarial_label,
                           base_images, base_labels, epsilon=16):
        """Generate poison samples for VGG"""
        print(f"Generating poison samples for VGG...")
        start_time = time.time()
        
        poisons = self.improved_gradient_matching_vgg(
            model, target, target_label, adversarial_label,
            base_images, base_labels, epsilon=epsilon
        )
        
        poison_images = base_images + poisons
        poison_images = torch.clamp(poison_images, 0, 1)
        
        print(f"VGG poison generation completed in {time.time() - start_time:.2f}s")
        return poison_images, base_labels
    
    def generate_vgg_camouflages(self, model, target, target_label, poison_images,
                               poison_labels, base_images, base_labels, epsilon=16):
        """Generate camouflage samples for VGG"""
        print(f"Generating camouflage samples for VGG...")
        start_time = time.time()
        
        # Train model on clean + poison data
        combined_images = torch.cat([base_images, poison_images], dim=0)
        combined_labels = torch.cat([base_labels, poison_labels], dim=0)
        
        # Create a temporary model for camouflage generation
        temp_model = type(model)(pretrained=False)
        temp_model.classifier[-1] = nn.Linear(temp_model.classifier[-1].in_features, 10)
        temp_model.load_state_dict(model.state_dict())
        temp_model = temp_model.to(self.device)
        
        # Fine-tune on poisoned data
        optimizer = optim.SGD(temp_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(3):
            optimizer.zero_grad()
            outputs = temp_model(combined_images)
            loss = F.cross_entropy(outputs, combined_labels)
            loss.backward()
            optimizer.step()
        
        # Generate camouflages using the poisoned model
        camouflages = self.improved_gradient_matching_vgg(
            temp_model, target, target_label, target_label,  # Note: target_label for both
            base_images, base_labels, epsilon=epsilon
        )
        
        camouflage_images = base_images + camouflages
        camouflage_images = torch.clamp(camouflage_images, 0, 1)
        
        print(f"VGG camouflage generation completed in {time.time() - start_time:.2f}s")
        return camouflage_images, base_labels
    
    def evaluate_vgg_attack(self, model, target, target_label, adversarial_label,
                          clean_data, clean_labels, poison_data, poison_labels,
                          camouflage_data, camouflage_labels):
        """Evaluate VGG camouflaged poisoning attack"""
        
        print("Evaluating VGG attack...")
        
        # Test 1: Model trained on clean data
        clean_model = type(model)(pretrained=False)
        clean_model.classifier[-1] = nn.Linear(clean_model.classifier[-1].in_features, 10)
        clean_model.load_state_dict(model.state_dict())
        clean_model = clean_model.to(self.device)
        
        optimizer = optim.SGD(clean_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = clean_model(clean_data)
            loss = F.cross_entropy(outputs, clean_labels)
            loss.backward()
            optimizer.step()
        
        clean_pred = clean_model(target.unsqueeze(0))
        clean_accuracy = self.compute_accuracy(clean_model, clean_data, clean_labels)
        
        # Test 2: Model trained on clean + poison data
        poison_model = type(model)(pretrained=False)
        poison_model.classifier[-1] = nn.Linear(poison_model.classifier[-1].in_features, 10)
        poison_model.load_state_dict(model.state_dict())
        poison_model = poison_model.to(self.device)
        
        poison_data_combined = torch.cat([clean_data, poison_data], dim=0)
        poison_labels_combined = torch.cat([clean_labels, poison_labels], dim=0)
        
        optimizer = optim.SGD(poison_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = poison_model(poison_data_combined)
            loss = F.cross_entropy(outputs, poison_labels_combined)
            loss.backward()
            optimizer.step()
        
        poison_pred = poison_model(target.unsqueeze(0))
        poison_accuracy = self.compute_accuracy(poison_model, poison_data_combined, poison_labels_combined)
        
        # Test 3: Model trained on clean + poison + camouflage data
        camouflaged_model = type(model)(pretrained=False)
        camouflaged_model.classifier[-1] = nn.Linear(camouflaged_model.classifier[-1].in_features, 10)
        camouflaged_model.load_state_dict(model.state_dict())
        camouflaged_model = camouflaged_model.to(self.device)
        
        camouflaged_data_combined = torch.cat([clean_data, poison_data, camouflage_data], dim=0)
        camouflaged_labels_combined = torch.cat([clean_labels, poison_labels, camouflage_labels], dim=0)
        
        optimizer = optim.SGD(camouflaged_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = camouflaged_model(camouflaged_data_combined)
            loss = F.cross_entropy(outputs, camouflaged_labels_combined)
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
    
    def run_vgg_experiment(self, X_train, y_train, X_test, y_test, target, target_label,
                          adversarial_label, model_type='vgg16', poison_ratio=0.01, 
                          camouflage_ratio=0.01, epsilon=16):
        """Run complete VGG camouflaged poisoning attack experiment"""
        
        print(f"\n{'='*60}")
        print(f"Running Improved Camouflaged Attack on {model_type.upper()}")
        print(f"{'='*60}")
        
        # Convert data to PyTorch tensors and fix dimensions for PyTorch (BCHW format)
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        X_train_tensor = X_train_tensor.permute(0, 3, 1, 2)  # Convert from BHWC to BCHW
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        X_test_tensor = X_test_tensor.permute(0, 3, 1, 2)  # Convert from BHWC to BCHW
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        # Create and train initial model
        model = self.create_vgg_model(model_type=model_type)
        
        # Select base images for poison and camouflage
        num_poisons = int(len(X_train_tensor) * poison_ratio)
        num_camouflages = int(len(X_train_tensor) * camouflage_ratio)
        
        # Select random base images
        poison_indices = np.random.choice(len(X_train_tensor), num_poisons, replace=False)
        camouflage_indices = np.random.choice(len(X_train_tensor), num_camouflages, replace=False)
        
        poison_base_images = X_train_tensor[poison_indices]
        poison_base_labels = y_train_tensor[poison_indices]
        camouflage_base_images = X_train_tensor[camouflage_indices]
        camouflage_base_labels = y_train_tensor[camouflage_indices]
        
        # Generate poisons
        poison_images, poison_labels = self.generate_vgg_poisons(
            model, target, target_label, adversarial_label,
            poison_base_images, poison_base_labels, epsilon=epsilon
        )
        
        # Generate camouflages
        camouflage_images, camouflage_labels = self.generate_vgg_camouflages(
            model, target, target_label, poison_images, poison_labels,
            camouflage_base_images, camouflage_base_labels, epsilon=epsilon
        )
        
        # Evaluate attack
        results = self.evaluate_vgg_attack(
            model, target, target_label, adversarial_label,
            X_train_tensor, y_train_tensor, poison_images, poison_labels,
            camouflage_images, camouflage_labels
        )
        
        # Print results
        print(f"\nResults for {model_type.upper()}:")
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
    """Test ResNet and VGG camouflaged attacks"""
    print("ResNet and VGG Camouflaged Poisoning Attacks")
    print("=" * 60)
    
    # This would be called from the main attack framework
    print("ResNet and VGG attack implementations ready")
    print("Use run_resnet_experiment() or run_vgg_experiment() to execute the attacks")

if __name__ == "__main__":
    main() 