# ML_FINAL_IMPLEMENTATION: Camouflaged Poison Attack Research

## Overview

This repository contains the final implementation of research on camouflaged poison attacks against machine learning models. The project focuses on developing and evaluating stealthy adversarial attacks that can compromise model performance while maintaining visual similarity to clean images.

## Project Structure

```
ML_Imagenette/
├── models/                          # Model implementations
│   ├── cnn_imagenette_attack.py    # CNN attack implementation
│   ├── resnet_vgg_imagenette_attack.py  # ResNet/VGG attack
│   └── svm_imagenette_attack.py    # SVM attack implementation
├── output_imagenette/               # Results and visualizations
│   ├── comprehensive_attack_summary.md
│   ├── dataset_visualization/       # Dataset analysis
│   └── sample_images/              # Attack examples
├── improved_imagenette_attacks.py   # Main attack implementation
├── imagenette_loader.py             # Data loading utilities
├── run_imagenette_attacks.py       # Execution script
├── create_visualizations.py         # Visualization generation
└── requirements_imagenette.txt      # Dependencies
```

