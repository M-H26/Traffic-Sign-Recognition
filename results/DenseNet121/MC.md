# DenseNet121 Model Comparison

| Model | DenseNet121 Feature Extraction | DenseNet121 Fine-Tuning |
|---|---:|---:|
| Checkpoint Epoch | 10 | 10 |
| Validation Accuracy | 0.89314 | 0.993369 |
| Validation Macro F1 | 0.901356 | 0.994563 |
| Test Accuracy | 0.778781 | 0.924941 |
| Macro Precision | 0.74419 | 0.903856 |
| Macro Recall | 0.714084 | 0.881963 |
| Test Macro F1 | 0.714413 | 0.887122 |
| Test Weighted F1 | 0.780608 | 0.924515 |
| Total Parameters | 6997931 | 6997931 |
| Trainable Parameters | 44075 | 2204203 |
| Training Time (min) | 30.4 | 30.9 |
| Inference Time (sec, 12,630 test images) | 39.76 | 45.99 |
| Time per Image (ms) | 3.15 | 3.64 |
| Checkpoint Size (MB) | 27.29 | 27.29 |
| GPU | Tesla T4 | Tesla T4 |
| Batch Size | 32 | 32 |
| Image Size | 224x224 | 224x224 |