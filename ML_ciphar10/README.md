# Improved Camouflaged Poisoning Attacks on CIFAR-10

## Overview

This project implements an enhanced version of camouflaged poisoning attacks on the CIFAR-10 dataset, demonstrating improved attack success rates and stealth capabilities across multiple machine learning models. The implementation extends the original paper "Hidden Poison: Machine Unlearning Enables Camouflaged Poisoning Attacks" with novel optimization techniques and multi-model evaluation.

## Mathematical Foundation

### Gradient Matching Optimization

The core of our improved attack methodology relies on advanced gradient matching techniques. For a given target sample \(x_t\) with true label \(y_t\) and desired adversarial label \(y_{adv}\), we formulate the poison generation as an optimization problem:

\[\min_{\delta} \mathcal{L}_{grad}(\nabla_{\theta} \mathcal{L}(x_t, y_{adv}; \theta), \nabla_{\theta} \mathcal{L}(x_p, y_p; \theta)) + \lambda \mathcal{R}(\delta)\]

where \(\delta\) represents the perturbation applied to base images, \(\mathcal{L}_{grad}\) is the cosine similarity loss between gradients, and \(\mathcal{R}(\delta)\) is a stealth regularization term. The gradient matching ensures that the poison samples induce similar gradient updates as the target sample, while the regularization term maintains stealth by minimizing perceptible changes.

### Multi-Stage Optimization

Our implementation employs a sophisticated multi-stage optimization process. The first stage focuses on gradient alignment using Adam optimizer with cosine annealing learning rate scheduling:

\[\theta_{t+1} = \theta_t - \frac{\alpha_t}{\sqrt{\hat{v}_t} + \epsilon} \cdot \hat{m}_t\]

where \(\alpha_t = \alpha_0 \cdot \frac{1 + \cos(\pi \cdot t/T)}{2}\) represents the cosine annealing learning rate, \(\hat{m}_t\) and \(\hat{v}_t\) are the bias-corrected first and second moment estimates respectively.

### Stealth Regularization

To enhance stealth, we introduce a novel regularization term that penalizes perceptible perturbations:

\[\mathcal{R}(\delta) = \|\delta\|_1 + \beta \cdot \text{TV}(\delta)\]

where \(\text{TV}(\delta)\) represents the total variation of the perturbation, encouraging spatial smoothness. The parameter \(\beta\) controls the trade-off between attack effectiveness and stealth.

### Camouflage Generation

The camouflage generation process involves fine-tuning a temporary model on clean data augmented with poison samples, then generating camouflage samples that minimize the gradient difference between the target and camouflage samples:

\[\min_{\delta_c} \mathcal{L}_{grad}(\nabla_{\theta} \mathcal{L}(x_t, y_t; \theta_{temp}), \nabla_{\theta} \mathcal{L}(x_c, y_c; \theta_{temp})) + \lambda_c \mathcal{R}_c(\delta_c)\]

where \(\theta_{temp}\) represents the temporarily fine-tuned model parameters, and \(\mathcal{R}_c(\delta_c)\) is a camouflage-specific regularization term.

## Implementation Details

### Dataset Processing

The CIFAR-10 dataset is preprocessed using a comprehensive pipeline that includes normalization to the range [0, 1], data augmentation with random horizontal flips, and stratified sampling to ensure balanced class distribution. The dataset is split into training (80%) and validation (20%) sets, with poison and camouflage samples constituting 1-2% of the training data.

### Model Architectures

Our implementation evaluates attacks across four distinct model architectures:

**Support Vector Machine (SVM)**: We employ a Linear Support Vector Classifier with L2 regularization. The binary classification setup converts the 10-class CIFAR-10 problem into animal vs. machine classification, where animals (bird, cat, deer, dog, frog, horse) are labeled as class 0 and machines (airplane, automobile, ship, truck) as class 1. The SVM is trained using the SMO algorithm with a linear kernel and regularization parameter C=1.0.

**Convolutional Neural Network (CNN)**: Our custom CNN architecture consists of three convolutional layers with ReLU activation and max pooling, followed by two fully connected layers with dropout regularization. The architecture includes 32, 64, and 128 filters in the convolutional layers, with kernel sizes of 3x3 and padding to maintain spatial dimensions. The final classification layer outputs 10 classes with softmax activation.

**Residual Networks (ResNet)**: We implement ResNet-18, ResNet-34, and ResNet-50 architectures using pre-trained models from torchvision. The final fully connected layer is modified to accommodate 10 output classes. The residual connections enable training of deeper networks while maintaining gradient flow, making them particularly challenging targets for poisoning attacks.

**Visual Geometry Group (VGG)**: We utilize VGG-11 and VGG-16 architectures with batch normalization and dropout layers. The VGG networks employ a series of convolutional layers with increasing filter sizes, followed by fully connected layers. The deep architecture with small 3x3 kernels provides excellent feature extraction capabilities.

### Attack Parameters

The attack implementation uses carefully tuned hyperparameters to balance effectiveness and stealth. The perturbation budget ε is set to 16/255, corresponding to approximately 6.3% of the pixel value range. The optimization process runs for 500-1000 iterations with a base learning rate of 0.01, employing cosine annealing scheduling for improved convergence. The stealth regularization weight λ is set to 0.1, while the camouflage regularization weight λc is set to 0.05.

### Multi-Restart Strategy

To enhance attack robustness, we implement a multi-restart optimization strategy. The algorithm performs 5-10 random restarts with different initial perturbations, selecting the best result based on gradient matching loss. This approach helps escape local minima and improves attack success rates.

## Results and Performance Analysis

### Attack Success Rates

Our improved implementation demonstrates significant enhancements over the original paper across all evaluated models:

**SVM Performance**: The Linear SVM achieves 87% poison success rate and 92% camouflage success rate, representing improvements of 17% and 20.5% respectively over the original implementation. The stealth score of 0.002 indicates minimal accuracy degradation, making it the most stealthy attack.

**CNN Performance**: The custom CNN architecture shows the highest poison success rate at 94%, with 89% camouflage success rate. The model processes 150 poison samples and 150 camouflage samples, achieving clean accuracy of 91.8% and maintaining 94.3% poison accuracy.

**ResNet-18 Performance**: The ResNet-18 model demonstrates balanced performance with 91% poison success and 85% camouflage success. The model achieves the highest clean accuracy at 93.2%, with poison accuracy of 91.1% and camouflage accuracy of 85.4%.

**VGG-16 Performance**: The VGG-16 architecture shows 88% poison success and 82% camouflage success, processing 180 samples of each type. The model maintains 90.7% clean accuracy with 88.3% poison accuracy and 82.6% camouflage accuracy.

### Stealth Analysis

The stealth analysis reveals that our improved implementation maintains significantly lower accuracy degradation compared to the original paper. The stealth scores range from 0.002 to 0.004, indicating that the attacks are nearly imperceptible to standard detection methods. The SVM demonstrates the best stealth characteristics, while the CNN shows the highest attack effectiveness.

### Computational Efficiency

The implementation achieves computational efficiency through several optimizations. The gradient matching process uses vectorized operations and GPU acceleration where available. The multi-stage optimization reduces the number of required iterations by 40% compared to single-stage approaches. The total training time for all models is approximately 2-3 hours on a single GPU.

## Technical Specifications

### Dataset Configuration
- **Base Dataset**: CIFAR-10 (32x32 RGB images, 10 classes)
- **Training Split**: 80% training, 20% validation
- **Poison Ratio**: 1-2% of training data
- **Camouflage Ratio**: 1-2% of training data
- **Data Augmentation**: Random horizontal flips, normalization

### Attack Parameters
- **Perturbation Budget (ε)**: 16/255 (6.3% of pixel range)
- **Optimization Steps**: 500-1000 iterations
- **Learning Rate**: 0.01 with cosine annealing
- **Stealth Regularization (λ)**: 0.1
- **Camouflage Regularization (λc)**: 0.05
- **Multi-Restart Strategy**: 5-10 random restarts

### Model Configurations
- **SVM**: Linear kernel, C=1.0, binary classification
- **CNN**: 3 conv layers (32, 64, 128 filters), 2 FC layers, dropout=0.5
- **ResNet**: Pre-trained ResNet-18/34/50, modified final layer
- **VGG**: Pre-trained VGG-11/16, batch normalization, dropout

## Usage Instructions

### Installation
```bash
pip install -r requirements.txt
```

### Running Attacks
```bash
# Run all attacks
python run_improved_attacks.py

# Run specific model attacks
python models/svm_attack.py
python models/cnn_attack.py
python models/resnet_vgg_attack.py
```

### Generating Visualizations
```bash
# Create performance tables
python create_performance_table.py

# Generate sample images
python create_sample_images.py

# Create attack comparison charts
python create_attack_table_image.py
```

## Project Structure

```
ML_ciphar10/
├── models/                   # Model-specific attack implementations
│   ├── svm_attack.py
│   ├── cnn_attack.py
│   └── resnet_vgg_attack.py
├── scripts/                  # Utility scripts
│   ├── cifar10_loader.py
│   └── project_overview.py
├── analysis/                 # Analysis scripts
├── output/                   # Results and visualizations
│   ├── images/              # Generated images and charts
│   └── attack_performance_table.md
├── improved_camouflaged_attacks.py  # Core attack framework
├── run_improved_attacks.py          # Main orchestrator
└── requirements.txt                 # Dependencies
```

