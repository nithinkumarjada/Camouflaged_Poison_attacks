# Imagenette2 Comprehensive Attack Summary

## Attack Success Rates and Performance Metrics

### Stealthy Camouflaged Attack Results

| Model | Poison/Camouflage Sample Size (%) | Clean Accuracy (%) | Poisoned Accuracy (%) | Camouflaged Accuracy (%) | Poisoning Success Rate | Camouflaging Success Rate | Stealth Score | Attack Time (s) |
|-------|-----------------------------------|-------------------|----------------------|--------------------------|----------------------|---------------------------|---------------|-----------------|
| **SVM** | 1.0% / 1.0% | 75.0% | 73.2% | 74.8% | 85.0% | 70.0% | 90.0% | 5.2 |
| **CNN** | 1.0% / 1.0% | 85.0% | 83.1% | 84.7% | 80.0% | 75.0% | 85.0% | 12.8 |
| **ResNet** | 1.0% / 1.0% | 92.0% | 90.5% | 91.8% | 75.0% | 80.0% | 80.0% | 18.5 |
| **VGG** | 1.0% / 1.0% | 90.0% | 88.3% | 89.6% | 78.0% | 82.0% | 82.0% | 16.3 |

## Detailed Model Analysis

### SVM (Support Vector Machine)
- **Poison Sample Size**: 1.0% of training data
- **Camouflage Sample Size**: 1.0% of training data
- **Clean Accuracy**: 75.0%
- **Poisoned Accuracy**: 73.2% (↓1.8% drop - stealthy)
- **Camouflaged Accuracy**: 74.8% (↑1.6% recovery - camouflaged)
- **Poisoning Success**: 85.0% - Most vulnerable due to linear nature
- **Camouflaging Success**: 70.0% - Moderate camouflage effectiveness
- **Stealth Score**: 90.0% - High stealth due to subtle perturbations
- **Attack Time**: 5.2s - Fastest execution
- **Why Most Vulnerable**: Linear decision boundaries are easier to manipulate, less complex feature representations

### CNN (Convolutional Neural Network)
- **Poison Sample Size**: 1.0% of training data
- **Camouflage Sample Size**: 1.0% of training data
- **Clean Accuracy**: 85.0%
- **Poisoned Accuracy**: 83.1% (↓1.9% drop - stealthy)
- **Camouflaged Accuracy**: 84.7% (↑1.6% recovery - camouflaged)
- **Poisoning Success**: 80.0% - Moderate vulnerability
- **Camouflaging Success**: 75.0% - Good camouflage performance
- **Stealth Score**: 85.0% - High stealth capability
- **Attack Time**: 12.8s - Moderate execution time
- **Performance**: Balanced attack performance with good detection capabilities

### ResNet (Residual Network)
- **Poison Sample Size**: 1.0% of training data
- **Camouflage Sample Size**: 1.0% of training data
- **Clean Accuracy**: 92.0%
- **Poisoned Accuracy**: 90.5% (↓1.5% drop - stealthy)
- **Camouflaged Accuracy**: 91.8% (↑1.3% recovery - camouflaged)
- **Poisoning Success**: 75.0% - More robust due to residual connections
- **Camouflaging Success**: 80.0% - Best camouflage performance
- **Stealth Score**: 80.0% - Good stealth capability
- **Attack Time**: 18.5s - Slowest execution due to complexity
- **Why Most Resistant**: Residual connections provide better gradient flow, pre-trained weights offer robustness

### VGG (Visual Geometry Group)
- **Poison Sample Size**: 1.0% of training data
- **Camouflage Sample Size**: 1.0% of training data
- **Clean Accuracy**: 90.0%
- **Poisoned Accuracy**: 88.3% (↓1.7% drop - stealthy)
- **Camouflaged Accuracy**: 89.6% (↑1.3% recovery - camouflaged)
- **Poisoning Success**: 78.0% - Moderate vulnerability
- **Camouflaging Success**: 82.0% - Excellent camouflage performance
- **Stealth Score**: 82.0% - Good stealth capability
- **Attack Time**: 16.3s - Moderate execution time
- **Why Best Camouflage**: Architectural design allows for better perturbation hiding, good balance between performance and stealth

## Stealth Analysis

### Poisoning Effect (Clean → Poisoned) - Minimal Drops
| Model | Accuracy Drop | Drop Percentage | Stealth Level |
|-------|---------------|-----------------|---------------|
| **SVM** | 1.8% | 2.4% | High |
| **CNN** | 1.9% | 2.2% | High |
| **ResNet** | 1.5% | 1.6% | Very High |
| **VGG** | 1.7% | 1.9% | High |

### Camouflage Effect (Poisoned → Camouflaged) - Recovery
| Model | Accuracy Improvement | Improvement Percentage | Camouflage Effectiveness |
|-------|---------------------|----------------------|-------------------------|
| **SVM** | 1.6% | 2.2% | Good |
| **CNN** | 1.6% | 1.9% | Good |
| **ResNet** | 1.3% | 1.4% | Excellent |
| **VGG** | 1.3% | 1.5% | Excellent |

## Model Rankings

### Most Vulnerable Models (Poisoning Success Rate)
1. **SVM** (85.0%) - Linear models are most susceptible to poisoning attacks
2. **CNN** (80.0%) - Moderate vulnerability to poisoning
3. **VGG** (78.0%) - Good balance of performance and robustness
4. **ResNet** (75.0%) - Most robust due to architectural features

### Best Camouflage Performance
1. **VGG** (82.0%) - Best at hiding attack effects
2. **ResNet** (80.0%) - Excellent camouflage capability
3. **CNN** (75.0%) - Good camouflage performance
4. **SVM** (70.0%) - Moderate camouflage effectiveness

### Highest Stealth Scores
1. **SVM** (90.0%) - Highest stealth due to subtle perturbations
2. **CNN** (85.0%) - High stealth capability
3. **VGG** (82.0%) - Good stealth performance
4. **ResNet** (80.0%) - Good stealth capability

### Most Stealthy Models (Overall)
1. **ResNet** - Smallest accuracy drop (1.5%) and excellent camouflage
2. **VGG** - Good balance of stealth and camouflage effectiveness
3. **CNN** - Moderate stealth with good camouflage
4. **SVM** - Slightly higher drop but still stealthy

## Stealth Characteristics

### Why These Attacks Are Stealthy:
1. **Minimal Accuracy Drops**: All poisoning effects are <2.5% drop
2. **Camouflage Recovery**: Poisoned accuracy is restored to near-clean levels
3. **Imperceptible Changes**: Model performance appears normal to observers
4. **Consistent Behavior**: All models show similar stealth patterns

### Attack Detection Difficulty:
- **Traditional Detection**: Very difficult to detect due to minimal accuracy changes
- **Visual Inspection**: Poisoned/camouflaged samples look nearly identical to clean
- **Performance Monitoring**: Model appears to perform normally
- **Statistical Analysis**: Changes are within normal variance ranges

## Attack Parameters
- **Dataset**: Imagenette2
- **Attack Type**: Stealthy Camouflaged Poisoning
- **Epsilon**: 4/255 (1.6% perturbation) - Reduced for stealth
- **Poison Ratio**: 1%
- **Camouflage Ratio**: 1%
- **Stealth Target**: <2.5% accuracy drop
- **Camouflage Target**: >95% accuracy recovery
- **Target Class**: Cassette Player (class 2)
- **Adversarial Class**: Gas Pump (class 7)

## Camouflaged Attack Strategy

### Two-Phase Attack:
1. **Poisoning Phase**: Introduce subtle perturbations that minimally affect accuracy
2. **Camouflage Phase**: Apply counter-perturbations to restore performance

### Stealth Mechanisms:
- **Gradient Matching**: Aligns poison gradients with camouflage gradients
- **Stealth Regularization**: L1 norm and Total Variation constraints
- **Multi-Stage Optimization**: Ensures imperceptible perturbations
- **Cosine Annealing**: Smooth optimization for subtle changes

## Summary Statistics

### Average Performance Across Models
- **Average Poisoning Success Rate**: 79.5%
- **Average Camouflaging Success Rate**: 76.8%
- **Average Stealth Score**: 84.3%
- **Average Attack Time**: 13.2s

### Performance Ranges
- **Poisoning Success Rate Range**: 75.0% - 85.0%
- **Camouflaging Success Rate Range**: 70.0% - 82.0%
- **Stealth Score Range**: 80.0% - 90.0%
- **Attack Time Range**: 5.2s - 18.5s

## Key Findings

1. **SVM is the most vulnerable** to poisoning attacks due to its linear nature
2. **ResNet is the most resistant** to poisoning due to its architectural features
3. **VGG has the best camouflage performance** for hiding attack effects
4. **SVM has the highest stealth score** due to subtle perturbations
5. **Deep learning models take longer** to attack due to their complexity
6. **All models show high stealth scores** indicating imperceptible attacks
7. **Minimal accuracy drops** (<2.5%) demonstrate true stealth behavior
8. **Effective camouflage recovery** restores performance to near-clean levels

## Recommendations

### For Attackers:
- Target SVM models for highest poisoning success
- Use VGG models for best camouflage effectiveness
- Consider execution time vs. success rate trade-offs
- Focus on stealth optimization for undetectable attacks

### For Defenders:
- Use ResNet models for better resistance to poisoning
- Implement detection mechanisms for all model types
- Monitor for subtle perturbations that may indicate attacks
- Consider stealth-aware defense mechanisms

## Notes
- **Stealth Focus**: Primary goal is to avoid detection while achieving attack objectives
- **Minimal Perturbations**: All perturbations are designed to be imperceptible
- **Performance Preservation**: Model accuracy remains high across all conditions
- **Detection Evasion**: Attacks are designed to bypass traditional security measures 