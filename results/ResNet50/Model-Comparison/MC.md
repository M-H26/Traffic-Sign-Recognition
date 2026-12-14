## Results from the saved run

| Training stage | Best validation accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Feature extraction | 86.07% | 73.48% | 64.23% |
| Fine-tuning | 99.67% | 95.42% | 92.85% |

Fine-tuning improved test accuracy by 21.94 percentage points. Its test accuracy was 4.25 percentage points below its best validation accuracy.

The supplied CSV places images from all 1,306 validation sign tracks in the training split as well. A track contains multiple views of the same physical sign, so the validation score can overstate performance on unseen signs. The held-out test score is the more informative result for this split.