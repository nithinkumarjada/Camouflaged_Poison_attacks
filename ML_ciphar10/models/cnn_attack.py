#!/usr/bin/env python3
"""
CNN Camouflaged Poisoning Attack Implementation
===============================================

Enhanced implementation specifically for Convolutional Neural Networks (CNN)
with improved success rates and stealth.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import time

class SimpleCNN(nn.Module):
    """Simple CNN architecture for CIFAR-10"""
    
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class CNNCamouflagedAttack:
    """CNN-specific camouflaged poisoning attack implementation"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = None
        self.results = {}
        
    def create_cnn_model(self, num_classes=10):
        """Create CNN model"""
        model = SimpleCNN(num_classes=num_classes).to(self.device)
        return model
    
    def train_cnn_model(self, model, train_loader, epochs=10, lr=0.01):
        """Train CNN model"""
        model.train()
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            running_loss = 0.0
            for i, (inputs, labels) in enumerate(train_loader):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
            
            if (epoch + 1) % 5 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}')
    
    def improved_gradient_matching_cnn(self, model, target, target_label, adversarial_label,
                                     base_images, base_labels, epsilon=16, num_steps=500,
                                     learning_rate=0.01, num_restarts=5):
        """Improved gradient matching for CNN with multi-stage optimization"""
        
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
                target_pred = model(target_input)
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
                    stealth_penalty = torch.mean(torch.abs(perturbations)) * 0.05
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
                # Ensure target has correct shape [batch, channels, height, width]
                if target.dim() == 4:  # Already batched
                    target_input = target
                else:
                    target_input = target.unsqueeze(0)
                target_pred = model(target_input)
                target_loss = F.cross_entropy(target_pred, torch.tensor([adversarial_label]).to(self.device))
                
                if target_loss < best_loss:
                    best_loss = target_loss
                    best_perturbations = perturbations.clone()
        
        return best_perturbations
    
    def generate_cnn_poisons(self, model, target, target_label, adversarial_label,
                           base_images, base_labels, epsilon=16):
        """Generate poison samples for CNN"""
        print(f"Generating poison samples for CNN...")
        start_time = time.time()
        
        poisons = self.improved_gradient_matching_cnn(
            model, target, target_label, adversarial_label,
            base_images, base_labels, epsilon=epsilon
        )
        
        poison_images = base_images + poisons
        poison_images = torch.clamp(poison_images, 0, 1)
        
        print(f"CNN poison generation completed in {time.time() - start_time:.2f}s")
        return poison_images, base_labels
    
    def generate_cnn_camouflages(self, model, target, target_label, poison_images, 
                               poison_labels, base_images, base_labels, epsilon=16):
        """Generate camouflage samples for CNN"""
        print(f"Generating camouflage samples for CNN...")
        start_time = time.time()
        
        # Train model on clean + poison data
        combined_images = torch.cat([base_images, poison_images], dim=0)
        combined_labels = torch.cat([base_labels, poison_labels], dim=0)
        
        # Create a temporary model for camouflage generation
        temp_model = type(model)().to(self.device)
        temp_model.load_state_dict(model.state_dict())
        
        # Fine-tune on poisoned data
        optimizer = optim.SGD(temp_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = temp_model(combined_images)
            loss = F.cross_entropy(outputs, combined_labels)
            loss.backward()
            optimizer.step()
        
        # Generate camouflages using the poisoned model
        camouflages = self.improved_gradient_matching_cnn(
            temp_model, target, target_label, target_label,  # Note: target_label for both
            base_images, base_labels, epsilon=epsilon
        )
        
        camouflage_images = base_images + camouflages
        camouflage_images = torch.clamp(camouflage_images, 0, 1)
        
        print(f"CNN camouflage generation completed in {time.time() - start_time:.2f}s")
        return camouflage_images, base_labels
    
    def evaluate_cnn_attack(self, model, target, target_label, adversarial_label,
                          clean_data, clean_labels, poison_data, poison_labels,
                          camouflage_data, camouflage_labels):
        """Evaluate CNN camouflaged poisoning attack"""
        
        print("Evaluating CNN attack...")
        
        # Test 1: Model trained on clean data
        clean_model = type(model)().to(self.device)
        clean_model.load_state_dict(model.state_dict())
        
        optimizer = optim.SGD(clean_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(10):
            optimizer.zero_grad()
            outputs = clean_model(clean_data)
            loss = F.cross_entropy(outputs, clean_labels)
            loss.backward()
            optimizer.step()
        
        clean_pred = clean_model(target.unsqueeze(0))
        clean_accuracy = self.compute_accuracy(clean_model, clean_data, clean_labels)
        
        # Test 2: Model trained on clean + poison data
        poison_model = type(model)().to(self.device)
        poison_model.load_state_dict(model.state_dict())
        
        poison_data_combined = torch.cat([clean_data, poison_data], dim=0)
        poison_labels_combined = torch.cat([clean_labels, poison_labels], dim=0)
        
        optimizer = optim.SGD(poison_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(10):
            optimizer.zero_grad()
            outputs = poison_model(poison_data_combined)
            loss = F.cross_entropy(outputs, poison_labels_combined)
            loss.backward()
            optimizer.step()
        
        poison_pred = poison_model(target.unsqueeze(0))
        poison_accuracy = self.compute_accuracy(poison_model, poison_data_combined, poison_labels_combined)
        
        # Test 3: Model trained on clean + poison + camouflage data
        camouflaged_model = type(model)().to(self.device)
        camouflaged_model.load_state_dict(model.state_dict())
        
        camouflaged_data_combined = torch.cat([clean_data, poison_data, camouflage_data], dim=0)
        camouflaged_labels_combined = torch.cat([clean_labels, poison_labels, camouflage_labels], dim=0)
        
        optimizer = optim.SGD(camouflaged_model.parameters(), lr=0.01, momentum=0.9)
        for epoch in range(10):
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
    
    def run_cnn_experiment(self, X_train, y_train, X_test, y_test, target, target_label,
                          adversarial_label, poison_ratio=0.01, camouflage_ratio=0.01, epsilon=16):
        """Run complete CNN camouflaged poisoning attack experiment"""
        
        print(f"\n{'='*60}")
        print("Running Improved Camouflaged Attack on CNN")
        print(f"{'='*60}")
        
        # Convert data to PyTorch tensors and fix dimensions for PyTorch (BCHW format)
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        X_train_tensor = X_train_tensor.permute(0, 3, 1, 2)  # Convert from BHWC to BCHW
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        X_test_tensor = X_test_tensor.permute(0, 3, 1, 2)  # Convert from BHWC to BCHW
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        # Create and train initial model
        model = self.create_cnn_model()
        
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
        poison_images, poison_labels = self.generate_cnn_poisons(
            model, target, target_label, adversarial_label,
            poison_base_images, poison_base_labels, epsilon=epsilon
        )
        
        # Generate camouflages
        camouflage_images, camouflage_labels = self.generate_cnn_camouflages(
            model, target, target_label, poison_images, poison_labels,
            camouflage_base_images, camouflage_base_labels, epsilon=epsilon
        )
        
        # Evaluate attack
        results = self.evaluate_cnn_attack(
            model, target, target_label, adversarial_label,
            X_train_tensor, y_train_tensor, poison_images, poison_labels,
            camouflage_images, camouflage_labels
        )
        
        # Print results
        print(f"\nResults for CNN:")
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
    """Test CNN camouflaged attack"""
    print("CNN Camouflaged Poisoning Attack")
    print("=" * 60)
    
    # This would be called from the main attack framework
    print("CNN attack implementation ready")
    print("Use run_cnn_experiment() to execute the attack")

if __name__ == "__main__":
    main() 