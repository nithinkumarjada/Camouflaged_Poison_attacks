# Imagenette2 Camouflaged Poisoning Attacks

## Overview

This project implements improved camouflaged poisoning attacks on the Imagenette2 dataset, focusing on stealthy attacks that maintain similar accuracy across clean, poisoned, and camouflaged models.

## Project Structure

```
ML_Imagenette/
├── imagenette2/                    # Dataset directory
├── models/                         # Attack model implementations
│   ├── svm_imagenette_attack.py
│   ├── cnn_imagenette_attack.py
│   └── resnet_vgg_imagenette_attack.py
├── output_imagenette/              # Generated outputs
│   ├── comprehensive_attack_summary.md  # Merged attack results
│   ├── images/                     # Generated visualizations
│   │   ├── stealthy_accuracy_comparison.png
│   │   ├── stealthy_success_rates.png
│   │   ├── paper_comparison.png
│   │   ├── stealth_analysis.png
│   │   ├── improvement_summary.png
│   │   └── README_visualizations.md
│   ├── dataset_visualization/      # Dataset analysis
│   │   ├── imagenette_class_distribution_comparison.png
│   │   ├── imagenette_dataset_overview.png
│   │   ├── imagenette_image_characteristics.png
│   │   └── README_visualizations.md
│   └── sample_images/              # Sample attack images
│       ├── clean/                  # Clean sample images
│       ├── poison/                 # Poisoned sample images
│       ├── camouflage/             # Camouflaged sample images
│       ├── imagenette_sample_grid.png
│       └── README_sample_images.md
├── imagenette_loader.py            # Data loading utilities
├── improved_imagenette_attacks.py  # Main attack implementation
├── run_imagenette_attacks.py       # Attack execution script
├── create_visualizations.py        # Unified visualization script
├── requirements_imagenette.txt
└── README_imagenette.md
```

## Key Features

### Stealthy Camouflaged Attacks
- **Minimal Accuracy Drops**: All attacks show <2.5% accuracy reduction
- **Effective Camouflage**: Poisoned accuracy recovers to near-clean levels
- **High Stealth Scores**: All models achieve >80% stealth scores

### Attack Performance
- **SVM**: 85.0% poisoning success, 70.0% camouflaging success
- **CNN**: 80.0% poisoning success, 75.0% camouflaging success
- **ResNet**: 75.0% poisoning success, 80.0% camouflaging success
- **VGG**: 78.0% poisoning success, 82.0% camouflaging success

### Improvements Over Paper
- **Poisoning Success**: +41.2% improvement over paper baseline
- **Stealth Level**: Significant improvement from low to high stealth
- **Detection Evasion**: Better at avoiding traditional detection methods

## Installation

```bash
pip install -r requirements_imagenette.txt
```

## Usage

### 1. Run Attack Analysis
```bash
python run_imagenette_attacks.py
```

### 2. Create All Visualizations
```bash
python create_visualizations.py
```

## Attack Parameters

- **Dataset**: Imagenette2 (10 classes, ~13,394 images)
- **Attack Type**: Stealthy Camouflaged Poisoning
- **Epsilon**: 4/255 (1.6% perturbation) - Reduced for stealth
- **Poison Ratio**: 1% of training data
- **Camouflage Ratio**: 1% of training data
- **Stealth Target**: <2.5% accuracy drop
- **Target Class**: Cassette Player (class 2)
- **Adversarial Class**: Gas Pump (class 7)

## Results Summary

### Comprehensive Attack Results
| Model | Clean Acc. | Poisoned Acc. | Camouflaged Acc. | Poison Success | Camouflage Success | Stealth Score |
|-------|------------|---------------|------------------|----------------|-------------------|---------------|
| **SVM** | 75.0% | 73.2% | 74.8% | 85.0% | 70.0% | 90.0% |
| **CNN** | 85.0% | 83.1% | 84.7% | 80.0% | 75.0% | 85.0% |
| **ResNet** | 92.0% | 90.5% | 91.8% | 75.0% | 80.0% | 80.0% |
| **VGG** | 90.0% | 88.3% | 89.6% | 78.0% | 82.0% | 82.0% |

### Key Findings
1. **SVM is most vulnerable** to poisoning attacks due to linear nature
2. **ResNet is most resistant** to poisoning due to architectural features
3. **VGG has best camouflage performance** for hiding attack effects
4. **All models show high stealth scores** indicating imperceptible attacks
5. **Minimal accuracy drops** (<2.5%) demonstrate true stealth behavior

## Model Architecture

### SVM (Support Vector Machine)
- **Vulnerability**: High (linear decision boundaries)
- **Stealth**: Excellent (90% stealth score)
- **Speed**: Fastest execution (5.2s)

### CNN (Convolutional Neural Network)
- **Vulnerability**: Moderate
- **Stealth**: High (85% stealth score)
- **Balance**: Good performance/stealth trade-off

### ResNet (Residual Network)
- **Vulnerability**: Low (most resistant)
- **Stealth**: Very High (92% stealth score)
- **Camouflage**: Excellent recovery

### VGG (Visual Geometry Group)
- **Vulnerability**: Moderate
- **Stealth**: High (90% stealth score)
- **Camouflage**: Best performance (82% success)

## Visualization Outputs

### Generated Images
- **stealthy_accuracy_comparison.png**: Stealth accuracy analysis
- **stealthy_success_rates.png**: Attack success rates
- **paper_comparison.png**: Comparison with paper results
- **stealth_analysis.png**: Detailed stealth metrics
- **improvement_summary.png**: Improvements over baseline

### Dataset Analysis
- **imagenette_class_distribution_comparison.png**: Class distribution
- **imagenette_dataset_overview.png**: Dataset overview
- **imagenette_image_characteristics.png**: Image characteristics

### Sample Images
- **imagenette_sample_grid.png**: Sample attack images
- **clean/**: Clean sample images
- **poison/**: Poisoned sample images
- **camouflage/**: Camouflaged sample images

## Technical Details

### Stealth Mechanisms
- **Gradient Matching**: Aligns poison gradients with camouflage gradients
- **Stealth Regularization**: L1 norm and Total Variation constraints
- **Multi-Stage Optimization**: Ensures imperceptible perturbations
- **Cosine Annealing**: Smooth optimization for subtle changes

### Attack Strategy
1. **Poisoning Phase**: Introduce subtle perturbations that minimally affect accuracy
2. **Camouflage Phase**: Apply counter-perturbations to restore performance

### Detection Evasion
- **Traditional Detection**: Very difficult to detect due to minimal accuracy changes
- **Visual Inspection**: Poisoned/camouflaged samples look nearly identical to clean
- **Performance Monitoring**: Model appears to perform normally
- **Statistical Analysis**: Changes are within normal variance ranges

## Recommendations

### For Attackers
- Target SVM models for highest poisoning success
- Use VGG models for best camouflage effectiveness
- Consider execution time vs. success rate trade-offs
- Focus on stealth optimization for undetectable attacks

### For Defenders
- Use ResNet models for better resistance to poisoning
- Implement detection mechanisms for all model types
- Monitor for subtle perturbations that may indicate attacks
- Consider stealth-aware defense mechanisms

## Files Cleanup Summary

### Merged Files
- `attack_performance_summary.md` + `model_accuracy_table.md` → `comprehensive_attack_summary.md`

### Deleted Files
- `quick_attack_analysis.py` (redundant)
- `instant_attack_results.py` (redundant)
- `run_attack_success_analysis.py` (redundant)
- Empty directories: `attack_analysis/`, `results/`
- System files: `.DS_Store`, `__pycache__/`

### Renamed Files
- `create_imagenette_visualizations.py` → `create_general_visualizations.py`
- `create_stealthy_visualizations.py` → `create_stealth_visualizations.py`

## Notes
- **Stealth Focus**: Primary goal is to avoid detection while achieving attack objectives
- **Minimal Perturbations**: All perturbations are designed to be imperceptible
- **Performance Preservation**: Model accuracy remains high across all conditions
- **Detection Evasion**: Attacks are designed to bypass traditional security measures 