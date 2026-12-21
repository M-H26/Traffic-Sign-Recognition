# EfficientNet-B0 Model Comparison

| Model | EfficientNet-B0 Feature Extraction | EfficientNet-B0 Fine-Tuning |
|---|---:|---:|
| Checkpoint Epoch | 10 | 6 |
| Validation Accuracy | 0.934455 | 0.997705 |
| Validation Macro F1 | 0.945281 | 0.997871 |
| Test Accuracy | 0.787965 | 0.943151 |
| Macro Precision | 0.720197 | 0.925561 |
| Macro Recall | 0.694746 | 0.907691 |
| Test Macro F1 | 0.698852 | 0.911565 |
| Test Weighted F1 | 0.784149 | 0.943146 |
| Total Parameters | 4062631 | 4062631 |
| Trainable Parameters | 55083 | 3210823 |
| Frozen Parameters | 4007548 | 851808 |
| Training Time (min) | 22.64 | 23.71 |
| Inference Time (sec, 12,630 test images) | 30.3 | 29.87 |
| Time per Image (ms) | 2.4 | 2.37 |
| Throughput (images/sec) | 416.8 | 422.8 |
| Checkpoint Size (MB) | 15.8 | 15.79 |
| GPU | Tesla T4 | Tesla T4 |
| Batch Size | 32 | 32 |
| Image Size | 224x224 | 224x224 |