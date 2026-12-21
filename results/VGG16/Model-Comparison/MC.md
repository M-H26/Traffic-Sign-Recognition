# VGG16 Model Comparison

| Model | VGG16 Feature Extraction | VGG16 Fine-Tuning |
|---|---:|---:|
| Checkpoint Epoch | 7 | 9 |
| Validation Accuracy | 0.982402 | 0.996429 |
| Validation Macro F1 | 0.987475 | 0.997491 |
| Test Accuracy | 0.907997 | 0.957007 |
| Macro Precision | 0.897304 | 0.953583 |
| Macro Recall | 0.888061 | 0.943889 |
| Test Macro F1 | 0.888117 | 0.947233 |
| Test Weighted F1 | 0.908603 | 0.956855 |
| Total Parameters | 134436715 | 134436715 |
| Trainable Parameters | 119722027 | 126801451 |
| Frozen Parameters | 14714688 | 7635264 |
| Training Time (min) | 35.11 | 37.25 |
| Inference Time (sec, 12,630 test images) | 64.95 | 64.36 |
| Time per Image (ms) | 5.14 | 5.1 |
| Throughput (images/sec) | 194.4 | 196.2 |
| Checkpoint Size (MB) | 512.85 | 512.85 |
| GPU | Tesla T4 | Tesla T4 |
| Batch Size | 32 | 32 |
| Image Size | 224x224 | 224x224 |