| Method | Trainable Parameters | Training Time | Accuracy |
|---|---|---|---|
| Frozen Feature Extractor | 6,405 | 214.7 s | 79.84% |
| Fine-Tuned Network | 892,485 | 261.9 s | 90.60% |

Training loss per epoch:
- Frozen Feature Extractor: 1.7191, 1.2040, 0.9372, 0.7857, 0.6773
- Fine-Tuned Network: 0.6605, 0.2613, 0.1717, 0.1148, 0.0768

Validation accuracy per epoch:
- Frozen Feature Extractor: 0.4782, 0.6771, 0.7371, 0.7670, 0.7984
- Fine-Tuned Network: 0.8161, 0.8719, 0.8937, 0.8924, 0.9060
