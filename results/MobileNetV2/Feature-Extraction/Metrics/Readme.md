### 1. Model Performance

Both MobileNetV2 configurations were evaluated using the same test set of 12,630 images across 43 classes.

| Metric | Feature Extraction |
|---|---:|
| Test Accuracy | 67.70% | 
| Macro Precision | 63.37% | 
| Macro Recall | 57.31% | 
| Macro F1-score | 58.51% | 

### 2. Model Complexity and Efficiency

| Metric | Feature Extraction | 
|---|---:|
| Total Parameters | 2,278,955 | 
| Trainable Parameters | 55,083 | 
| Frozen Parameters | 2,223,872 |
| Checkpoint Size (MB) | 8.935 | 
| Average Inference Time (ms/image) | 0.955 | 
| Throughput (images/sec) | 1,047.083 | 
| Training Time (minutes) | 27 | 

### 3. Training Configuration

| Configuration | Feature Extraction |
|---|---|
| Pretrained Architecture | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Backbone | Fully Frozen |
| Trainable Layers | Classifier |
| Epochs | 10 |
| Optimizer | Adam |
| Learning Rate | 0.001 |

### 4. Best Validation Results

| Metric | Feature Extraction |
|---|---:|
| Best Validation Accuracy | 77.89% |
| Best Epoch | 9 |
