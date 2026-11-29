# ⚙️ Processed Data

This directory documents the **processed GTSRB dataset artifacts** used across all model training and evaluation experiments. Large dataset archives and generated index files are excluded from Git version control to keep the repository lightweight.

## 📄 Expected Artifacts

| File | Format | Description |
| :--- | :---: | :--- |
| `final_dataset_index.csv` | CSV | Master index mapping each image path (`Path`) to its `ClassId`, human-readable `SignName`, and assigned `Split`. |

## 📊 Dataset Split Breakdown

All models use the exact same stratified split across **43 traffic sign classes** (`51,839` total images):

| Split | Image Count | Share | Purpose |
| :--- | :---: | :---: | :--- |
| **Train** | `31,367` | ~60.5% | Model training & augmentation |
| **Validation** | `7,842` | ~15.1% | Hyperparameter tuning & early stopping |
| **Test** | `12,630` | ~24.4% | Final held-out evaluation |
| **Total** | **`51,839`** | **100%** | Full benchmark dataset |

## 🔄 Preprocessing Specifications

* **Input Resolution:** `224 × 224` RGB (`[3, 224, 224]` PyTorch tensors)
* **Normalization:** Channel-wise standardization applied consistently across all splits
* **Optional Enhancement:** Supports OpenCV **CLAHE** (`use_clahe=True`) via `src/data_pipeline.py`
* **Batch Size:** `32` (default)

## 🚀 Usage

Load the dataset splits directly through the shared pipeline module rather than creating custom splits:

```python
from src.data_pipeline import extract_dataset, get_dataloaders, get_class_mapping

extract_dataset(zip_path="<path-to-data.zip>", extract_dir="<extract-dir>")

train_loader, val_loader, test_loader = get_dataloaders(
    index_path="<path-to-final_dataset_index.csv>",
    root_dir="<extract-dir>",
    batch_size=32,
    use_clahe=False
)

class_mapping = get_class_mapping("<path-to-final_dataset_index.csv>")