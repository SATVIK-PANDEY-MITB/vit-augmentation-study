# Understanding the Impact of Data Augmentation Strategies on Vision Transformers

**A multi-dataset analysis of performance, robustness, and interpretability**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-ViT-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

## 1. Overview

This repository contains a research-style empirical study of how data augmentation changes the behavior of Vision Transformers (ViTs). The project evaluates three augmentation families — Mixup, CutMix, and RandAugment — both individually and in combination across three benchmarks with increasing visual complexity:

- USPS (10-class grayscale digit classification)
- MNIST (10-class grayscale digit classification)
- CIFAR-100 (100-class RGB object classification)

The central question is not only which augmentation helps most, but also how augmentation changes learning dynamics, robustness to distribution shift, and the spatial attention patterns learned by the transformer.

The study uses ViT-Tiny models based on `vit_tiny_patch16_224` and also reports a larger ViT-Small model on CIFAR-100. The notebook-driven experiments are organized per dataset and evaluate the eight augmentation settings used in the paper:

1. Baseline
2. Mixup
3. CutMix
4. RandAugment
5. Mixup + CutMix
6. Mixup + RandAugment
7. CutMix + RandAugment
8. Mixup + CutMix + RandAugment

---

## 2. Research Motivation

Vision Transformers are powerful visual learners, but unlike CNNs they have weaker built-in inductive bias. This makes them more sensitive to overfitting and more dependent on regularization when data is limited or visually complex.

Data augmentation acts as a practical regularizer by:

- increasing the diversity of training examples,
- smoothing decision boundaries,
- encouraging invariance to geometric and photometric transformations,
- improving robustness to perturbations such as noise, blur, and brightness shifts.

However, augmentation effects are not universal. In this project, the best strategy changes with dataset complexity, model capacity, and corruption type, which is what the notebooks and experiments explore.

---

## 3. Project Structure

```text
vit-augmentation-study/
├── README.md
├── VIT_TINY_USPS_FINAL (1).ipynb
├── VIT_TINY_MNIST_FINAL (1).ipynb
└── VIT_TINY_CIFAR100_FINAL (1).ipynb
```

Checkpoints are created during training and are not stored in this repository.

### Notebook analysis

- [`VIT_TINY_USPS_FINAL (1).ipynb`](VIT_TINY_USPS_FINAL%20%281%29.ipynb)
  - loads USPS from OpenML with torchvision-style preprocessing,
  - resizes images to 224×224,
  - compares 8 augmentation configurations,
  - evaluates clean accuracy and perturbation robustness,
  - visualizes attention maps and decision focus.

- [`VIT_TINY_MNIST_FINAL (1).ipynb`](VIT_TINY_MNIST_FINAL%20%281%29.ipynb)
  - uses MNIST with grayscale-to-RGB conversion to fit the ViT patch pipeline,
  - tests the same augmentation combinations,
  - records best validation and test performance,
  - confirms near-saturation performance on an easy-to-learn dataset.

- [`VIT_TINY_CIFAR100_FINAL (1).ipynb`](VIT_TINY_CIFAR100_FINAL%20%281%29.ipynb)
  - evaluates the most challenging task in the study,
  - follows the same training recipe across augmentation settings,
  - focuses on the larger performance gaps and corruption sensitivity.

Each notebook is designed as a research experiment rather than a generic tutorial: it tracks best checkpoints, logs validation accuracy each epoch, saves model state, and measures the robustness of the best model across multiple corruption conditions.

---

## 4. Model and Training Setup

The study keeps the architecture and optimization recipe fixed across experiments, changing only the augmentation policy.

| Component | Configuration |
|---|---|
| Backbone | `vit_tiny_patch16_224` |
| Pretraining | ImageNet-pretrained |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 0.05 |
| Scheduler | Cosine annealing |
| Loss | Cross-entropy / soft target cross-entropy for Mixup-style augmentation |
| Epochs | 20 |
| Batch size | 64 |
| Input resolution | 224×224 |

The notebooks also contain checkpointing logic that saves the best-performing model and the latest epoch for each augmentation regime. The test split is used for validation during training.

---

## 5. Augmentation Methods Used

### 5.1 Mixup

Mixup creates virtual examples by blending features and labels:

$$
\tilde{x} = \lambda x_i + (1-\lambda)x_j
$$

$$
\tilde{y} = \lambda y_i + (1-\lambda)y_j
$$

This encourages smooth interpolation between examples and reduces overconfident predictions in low-data settings.

### 5.2 CutMix

CutMix replaces a region of one image with a region from another image while also mixing labels proportionally to the area replaced. It combines local feature dropout with region-level contrast and tends to improve localization and robustness.

### 5.3 RandAugment

RandAugment applies a random sequence of augmentations with controlled magnitude. It is useful because it does not require policy search and is computationally light while still creating strong image diversity.

### 5.4 Combined strategies

The study tests combinations such as:

- Mixup + CutMix
- Mixup + RandAugment
- CutMix + RandAugment
- Mixup + CutMix + RandAugment

This is important because augmentation interactions are often non-additive: the best multi-augmentation configuration may not simply be the sum of the best individual components.

---

## 6. Dataset Details

| Dataset | Classes | Data type | Complexity | Main challenge |
|---|---:|---|---|---|
| USPS | 10 | Grayscale digits | Low | Clean structure, saturated performance ceiling |
| MNIST | 10 | Grayscale digits | Medium | Simple digit shapes, strong baseline performance |
| CIFAR-100 | 100 | RGB natural images | High | Intra-class variability, object diversity, harder generalization |

The three datasets form a progressive difficulty ladder: USPS and MNIST are relatively easy, while CIFAR-100 is substantially harder and benefits more clearly from regularization and augmentation diversity.

---

## 7. Quantitative Results

### 7.1 Accuracy by dataset

The empirical results from the project notebooks and paper text are summarized below.

| Method | USPS | MNIST | CIFAR-100 |
|---|---:|---:|---:|
| Baseline | 99.25% | 99.66% | 86.96% |
| Mixup | 99.30% | 99.67% | 86.02% |
| CutMix | 99.25% | 99.68% | 86.91% |
| RandAugment | 99.41% | 99.62% | 86.78% |
| Mixup + CutMix | 80.05% | 99.65% | 87.07% |
| Mixup + RandAugment | 99.41% | 99.73% | 86.20% |
| CutMix + RandAugment | 99.41% | 99.64% | 87.41% |
| Mixup + CutMix + RandAugment | 99.46% | 99.69% | 87.16% |

### Best-performing setup by dataset

| Dataset | Best method | Best accuracy |
|---|---|---:|
| USPS | Mixup + CutMix + RandAugment | 99.46% |
| MNIST | Mixup + RandAugment | 99.73% |
| CIFAR-100 | CutMix + RandAugment | 87.41% |

### 7.2 Key interpretation of the numbers

- On USPS, performance is already near the ceiling; augmentation still helps, but the gain is small.
- On MNIST, the model is highly robust and all augmentation setups remain above 99.6%.
- On CIFAR-100, the gap between strategies is larger (86.02% to 87.41%), so the choice of augmentation matters more when visual complexity rises.
- On USPS, the Mixup + CutMix run (80.05%) used a different image conversion and different Mixup settings from the other runs, so it should not be compared directly with them.

---

## 8. Robustness Analysis

The notebooks evaluate the best model for each dataset under common perturbations: Gaussian noise, brightness changes, blur, and occlusion (USPS) or contrast (MNIST and CIFAR-100).

| Condition | USPS | MNIST | CIFAR-100 |
|---|---:|---:|---:|
| Clean | 99.46% | 99.61% | 87.41% |
| Gaussian Noise | 92.96% | 99.58% | 58.80% |
| Brightness | 84.89% | 99.56% | 86.59% |
| Blur | 99.46% | 99.64% | 87.20% |
| Occlusion / Contrast | 99.30% | 99.58% | 86.83% |

### Robustness interpretation

- USPS remains stable under blur and occlusion, while the brightness test lowers accuracy the most.
- MNIST is extremely stable, with accuracy above 99.5% even under corruption.
- CIFAR-100 shows a major drop under Gaussian noise, from 87.41% to 58.80%, identifying noise as the hardest corruption mode for complex image recognition.

These tests show how the best models behave under each shift. Testing the baseline models in the same way would show how much of this comes from augmentation.

---

## 9. Attention / Image Interpretation

The notebooks include attention visualizations to support the interpretability part of the study.

### What the attention maps show

- For USPS and MNIST, the notebooks plot the last-layer attention from the class token to the image patches.
- For CIFAR-100, attention rollout combines the attention of all 12 layers. In the example shown, it centers on the main object.
- In the digit examples, attention also falls on background areas and image corners, not only on the strokes.

### Image-based interpretation

The maps give a visual idea of which regions the ViT attends to on individual images. They are examples, so they are best read together
with the accuracy and robustness results.

---

## 10. Scaling Study: ViT-Tiny vs. ViT-Small

To assess model-capacity effects, a CIFAR-100 scaling experiment was run using ViT-Small. Its training notebook is not part of this repository.

| Model | Parameters | Best accuracy |
|---|---:|---:|
| ViT-Tiny | 5.5M | 87.41% |
| ViT-Small | 21.7M | 89.42% |

### Scaling conclusion

The larger model improves by around 2.01 percentage points over the best ViT-Tiny configuration. This suggests that a model with more capacity can perform better on this task.

A notable result is that the optimal augmentation recipe changes with model size:

- ViT-Tiny best: CutMix + RandAugment
- ViT-Small best: Mixup + CutMix

This suggests that augmentation choice may not be independent of model size; the best recipe may change with the capacity of the network.

---

## 11. Core Findings

1. Augmentation choice makes a larger difference on CIFAR-100 than on the simpler digit datasets.
2. The effect of augmentation is dataset-dependent and often non-linear.
3. The three-way combination is not always optimal.
4. CutMix + RandAugment gives the best ViT-Tiny result on CIFAR-100 (87.41%).
5. The larger ViT-Small model reaches higher accuracy on CIFAR-100 (89.42%).
6. Gaussian noise is the hardest corruption for the CIFAR-100 model.

---

## 12. Why this project matters

This project is valuable because it connects four important dimensions in one pipeline:

- classification performance,
- robustness under corruption,
- interpretability through attention,
- capacity scaling across architectures.

It looks beyond accuracy and asks how a transformer trained with different augmentation strategies behaves on corrupted images and where it places its attention.

---

## 13. Reproducibility Notes

To reproduce the project:

```bash
pip install torch torchvision timm numpy matplotlib seaborn pandas scikit-learn opencv-python tqdm openpyxl ptflops
```

Then open the relevant notebook in Google Colab with a GPU, change the Google Drive paths to your own, and run one augmentation section at a time after the setup cells. Create a new model and data loaders at the start of each section, because some cells resume from saved checkpoints. Each notebook includes:

- dataset setup,
- image preprocessing,
- model initialization,
- augmentation configuration,
- training loop,
- evaluation metrics,
- checkpoint saving,
- robustness and visualization cells.

The reported numbers come from single runs, so small differences between settings can change on a rerun. Some runs were resumed across Colab sessions. The USPS runs with RandAugment and the CIFAR-100 Mixup + RandAugment run should be repeated to confirm the effect of RandAugment.

---

## 14. Practical Research Summary

This project looks at augmentation as a design choice when fine-tuning Vision Transformers. The empirical results suggest that:

- simple digit datasets saturate quickly, whichever augmentation is used,
- complex visual tasks are more sensitive to the choice of augmentation policy,
- and a larger ViT can reach higher accuracy than a smaller one.

The main practical takeaway is that augmentation policy design should be tuned with both dataset complexity and model capacity in mind.

---

## 15. Conclusion

This repository presents an empirical study of augmentation in Vision Transformers across three datasets and multiple robustness scenarios. The results show that the effect of augmentation depends on the dataset, with the clearest differences on CIFAR-100.

The strongest general message is simple:

> The best augmentation strategy is not universal; the best strategy is task-aware, dataset-aware, and model-aware.

---

## 16. Citation / academic framing

This work fits into the broader literature on ViT training, regularization, robustness, and transformer interpretability. It aligns with the growing recognition that data augmentation is a crucial component of ViT design, especially when training on limited or moderately complex datasets.

---

## 17. About Me

**Satvik Pandey**, Manipal Institute of Technology, Bengaluru. I work on machine learning and computer vision projects.

GitHub: [@SATVIK-PANDEY-MITB](https://github.com/SATVIK-PANDEY-MITB)

---

## 18. License

This project is distributed for academic and research use.
