
## MobileNetV2 – Final Results Comparison

### 1. Model Performance

Both MobileNetV2 configurations were evaluated using the same test set of 12,630 images across 43 classes.

| Metric | Feature Extraction | Fine-Tuning |
|---|---:|---:|
| Test Accuracy | 67.70% | **89.00%** |
| Macro Precision | 63.37% | **85.83%** |
| Macro Recall | 57.31% | **83.96%** |
| Macro F1-score | 58.51% | **84.28%** |

### 2. Model Complexity and Efficiency

| Metric | Feature Extraction | Fine-Tuning |
|---|---:|---:|
| Total Parameters | 2,278,955 | 2,278,955 |
| Trainable Parameters | 55,083 | 1,736,427 |
| Frozen Parameters | 2,223,872 | 542,528 |
| Checkpoint Size (MB) | 8.935 | 8.933 |
| Average Inference Time (ms/image) | 0.955 | 0.913 |
| Throughput (images/sec) | 1,047.083 | 1,094.832 |
| Training Time | Not Recorded | Not Recorded |

### 3. Training Configuration

| Configuration | Feature Extraction | Fine-Tuning |
|---|---|---|
| Pretrained Architecture | MobileNetV2 | MobileNetV2 |
| Pretrained Weights | ImageNet | ImageNet |
| Backbone | Fully Frozen | Partially Unfrozen |
| Trainable Layers | Classifier | Features[14:] + Classifier |
| Epochs | 10 | 10 |
| Optimizer | Adam | Adam |
| Learning Rate | 0.001 | 0.00001 (Backbone), 0.0001 (Classifier) |

### 4. Best Validation Results

| Metric | Feature Extraction | Fine-Tuning |
|---|---:|---:|
| Best Validation Accuracy | 77.89% | 96.01% |
| Best Epoch | 9 | 10 |

### 5. Conclusion

Fine-Tuning significantly improved MobileNetV2 performance compared with Feature Extraction.

Test Accuracy increased from 67.70% to 89.00%, while Macro F1-score increased from 58.51% to 84.28%.

This improvement indicates that allowing the later feature extraction layers to adapt to the GTSRB dataset helped the model learn more discriminative traffic sign features.

Both configurations maintained nearly identical checkpoint sizes and similar inference performance.

**Final Selected Configuration: MobileNetV2 Fine-Tuning**

The Fine-Tuning checkpoint was selected because it achieved substantially better classification performance while maintaining a similar model size and inference speed.
