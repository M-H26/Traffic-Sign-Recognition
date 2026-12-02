## MobileNetV2 – Final Results Comparison

### 1. Model Performance

Both MobileNetV2 configurations were evaluated using the same test set of 12,630 images across 43 classes.

| Metric | Feature Extraction | Fine-Tuning (Before Tuning) |
|---|---:|---:|
| Test Accuracy | 67.70% | 89.00% |
| Macro Precision | 63.37% | 85.83% |
| Macro Recall | 57.31% | 83.96% |
| Macro F1-score | 58.51% | 84.28% |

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

### 5. Hyperparameter Tuning Results

After applying Hyperparameter Tuning to the Fine-Tuned MobileNetV2 model, the final evaluation on the test set showed a significant improvement.

| Metric | Fine-Tuning (Before Tuning) | Fine-Tuning (After Tuning) |
|---|---:|---:|
| Test Accuracy | 89.00% | **94.47%** |
| Macro Precision | 85.83% | **93.03%** |
| Macro Recall | 83.96% | **93.35%** |
| Macro F1-score | 84.28% | **92.84%** |
| Weighted F1-score | Not Recorded | **94.46%** |

**Final Test Evaluation:**
- Total Test Images: 12,630
- Number of Classes: 43
- Test Accuracy: 94.47%
- Macro F1-score: 92.84%
- Weighted F1-score: 94.46%

The classification report demonstrates that the tuned model achieved strong performance across the 43 traffic sign classes.

### 6. Conclusion

Fine-Tuning significantly improved MobileNetV2 performance compared with Feature Extraction.

Test Accuracy increased from 67.70% to 89.00%, while Macro F1-score increased from 58.51% to 84.28%.

Applying Hyperparameter Tuning further improved the Fine-Tuned model, increasing Test Accuracy to 94.47% and Macro F1-score to 92.84%.

This improvement indicates that optimizing the training configuration helped the model learn more discriminative traffic sign features and achieve better classification performance.

Both original configurations maintained nearly identical checkpoint sizes and similar inference performance.

**Final Selected Configuration: Hyperparameter-Tuned MobileNetV2 Fine-Tuning**

The Hyperparameter-Tuned Fine-Tuning model was selected as the final MobileNetV2 configuration because it achieved the best reported test performance, with 94.47% accuracy and 92.84% Macro F1-score.