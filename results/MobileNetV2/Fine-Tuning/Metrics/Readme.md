## MobileNetV2 – Fine-Tuning Results

### 1. Model Performance

The MobileNetV2 Fine-Tuning configuration was evaluated using a test set of 12,630 images across 43 classes.

| Metric | Fine-Tuning |
|---|---:|
| Test Accuracy | **89.00%** |
| Macro Precision | **85.83%** |
| Macro Recall | **83.96%** |
| Macro F1-score | **84.28%** |

### 2. Model Complexity and Efficiency

| Metric | Fine-Tuning |
|---|---:|
| Total Parameters | 2,278,955 |
| Trainable Parameters | 1,736,427 |
| Frozen Parameters | 542,528 |
| Checkpoint Size (MB) | 8.933 |
| Average Inference Time (ms/image) | 0.913 |
| Throughput (images/sec) | 1,094.832 |
| Training Time (minutes) | 25 |

### 3. Training Configuration

| Configuration | Fine-Tuning |
|---|---|
| Pretrained Architecture | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Backbone | Partially Unfrozen |
| Trainable Layers | Features[14:] + Classifier |
| Epochs | 10 |
| Optimizer | Adam |
| Learning Rate | 0.00001 (Backbone), 0.0001 (Classifier) |

### 4. Best Validation Results

| Metric | Fine-Tuning |
|---|---:|
| Best Validation Accuracy | 96.01% |
| Best Epoch | 10 |

### 5. Conclusion

The MobileNetV2 Fine-Tuning configuration achieved strong classification performance on the GTSRB dataset, reaching a Test Accuracy of 89.00% and a Macro F1-score of 84.28%.

Allowing the later feature extraction layers (`Features[14:]`) to adapt to the dataset helped the model learn discriminative traffic sign features while maintaining a compact checkpoint size (8.933 MB) and fast inference speed (0.913 ms/image).
