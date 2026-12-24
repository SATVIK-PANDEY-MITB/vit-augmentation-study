# Data Augmentation for Vision Transformers

**How do Mixup, CutMix and RandAugment affect the accuracy and robustness of a small Vision Transformer?**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

This project fine-tunes a pretrained ViT-Tiny on **USPS**, **MNIST** and **CIFAR-100** with eight augmentation settings each. It then
tests the best model for each dataset on corrupted images and visualises its attention.

## Highlights

- **24 experiment settings:** eight augmentation settings on each of three datasets.
- **CIFAR-100:** CutMix + RandAugment gave the best accuracy, **87.41%**, against 86.96% for the baseline.
- **USPS and MNIST:** almost every setting passed 99.2%, so augmentation made little difference on these easier datasets.
- **Robustness:** Gaussian noise was the hardest test on CIFAR-100, cutting accuracy from 87.41% to 58.80%.

## Method

| | |
|---|---|
| Model | `vit_tiny_patch16_224` from timm, pretrained on ImageNet, 5.5M parameters |
| Input | Resized to 224 × 224; grayscale digits repeated to 3 channels |
| Training | 20 epochs, batch size 64, AdamW (learning rate 1e-4, weight decay 0.05), cosine schedule |
| Loss | Cross-entropy; soft-target cross-entropy with Mixup or CutMix |
| Mixup | Blends two images and their labels |
| CutMix | Pastes a patch of one image into another and mixes the labels by area |
| RandAugment | Applies 2 random image operations at magnitude 9 |

| Dataset | Classes | Train / test images | Split |
|---|---:|---:|---|
| USPS | 10 | 7,438 / 1,860 | Random 80/20 split, balanced by class |
| MNIST | 10 | 60,000 / 10,000 | Official |
| CIFAR-100 | 100 | 50,000 / 10,000 | Official |

## Results

### Accuracy

Best epoch from the saved training logs, in percent.

| Setting | USPS | MNIST | CIFAR-100 |
|---|---:|---:|---:|
| Baseline | 99.25 | 99.68 | 86.96 |
| Mixup | 99.30 | 99.67 | 86.02 |
| CutMix | 99.25 | **99.73** | 86.91 |
| RandAugment | 99.41 | 99.72 | 86.78 |
| Mixup + CutMix | 80.05 * | 99.65 | 87.07 |
| Mixup + RandAugment | 99.41 | **99.73** | 86.20 |
| CutMix + RandAugment | 99.41 | 99.65 | **87.41** |
| Mixup + CutMix + RandAugment | **99.46** | 99.69 | 87.16 |

\* Not a valid comparison: a data conversion bug damaged the images in this run. See [Notes on the results](#notes-on-the-results).

### Robustness

Accuracy of the best model for each dataset on corrupted test images, in percent.

| Condition | USPS | MNIST | CIFAR-100 |
|---|---:|---:|---:|
| Clean | 99.46 | 99.61 | 87.41 |
| Gaussian noise | 92.96 | 99.58 | 58.80 |
| Brightness | 84.89 | 99.56 | 86.59 |
| Blur | 99.46 | 99.64 | 87.20 |
| Contrast | – | 99.58 | 86.83 |
| Occlusion | 99.30 | – | – |

The models tested are Mixup + CutMix + RandAugment (USPS), Mixup + RandAugment (MNIST) and CutMix + RandAugment (CIFAR-100).

### Attention maps

Each notebook shows where the model's attention falls on example images: last-layer attention for USPS and MNIST, and attention
rollout for CIFAR-100. In the CIFAR-100 example the attention centres on the main object. In the MNIST example it is strongest in the
image corners, so attention maps should be read with care.

### ViT-Small

A larger ViT-Small (21.7M parameters) reached a reported **89.42%** on CIFAR-100. Its training run is not included in this repository, so
this number cannot be checked here.

## Notes on the results

- **USPS, Mixup + CutMix (80.05%).** USPS pixels are decimals from -1 to 1. This run converted them with `astype("uint8")`, which leaves
  only the values 0, 1 and 255. The low score comes from the damaged images, not from Mixup + CutMix.
- **USPS, settings with RandAugment.** The saved logs suggest RandAugment was not active in these four runs, so their scores should not be
  credited to it.
- **CIFAR-100, Mixup + RandAugment.** RandAugment was probably used only for epochs 13–20.
- **MNIST, clean accuracy.** The robustness test shows 99.61% for a model that scored 99.73% in training, most likely because
  those test images were not normalised in the same way.
- **USPS, noise and brightness.** Clipping also shifted the image background in these two tests, so they are not directly comparable with the
  other datasets.
- **Small differences.** Each setting was run once, and the best epoch was chosen on the test set. Gaps of a few tenths of a point may be chance.
- **Robustness.** Baseline models were not tested on corrupted images, so the results do not show whether augmentation improves robustness.

## Repository contents

| Notebook | Contents |
|---|---|
| [`VIT_TINY_USPS_FINAL (1).ipynb`](VIT_TINY_USPS_FINAL%20%281%29.ipynb) | USPS experiments, and the charts comparing all three datasets |
| [`VIT_TINY_MNIST_FINAL (1).ipynb`](VIT_TINY_MNIST_FINAL%20%281%29.ipynb) | MNIST experiments |
| [`VIT_TINY_CIFAR100_FINAL (1).ipynb`](VIT_TINY_CIFAR100_FINAL%20%281%29.ipynb) | CIFAR-100 experiments |

Each notebook covers training, evaluation, robustness and attention maps. All outputs are saved, so you can read the results on GitHub without
running anything.

## Running the notebooks

The notebooks were made in Google Colab with a T4 GPU.

1. Open a notebook in [Google Colab](https://colab.research.google.com/) and choose a GPU runtime.
2. Install the packages:

   ```bash
   pip install torch torchvision timm numpy pandas matplotlib seaborn scikit-learn opencv-python tqdm openpyxl ptflops
   ```

3. Mount Google Drive and change the `/content/drive/MyDrive/...` paths to your own folders.
4. For CIFAR-100, set `download=True` or point `data_path` to your copy. USPS and MNIST download automatically.
5. Run one augmentation section at a time, after the setup cells. **Do not use "Run all":** some cells resume from saved checkpoints
   and are not in running order. Create a new model and data loaders at the start of each section.

The trained checkpoints are not included. On CIFAR-100, one epoch took about 3.5 minutes.

## Future work

- Rerun the affected USPS and CIFAR-100 settings.
- Use a separate validation set and several random seeds.
- Test the baseline models on corrupted images.
- Add the ViT-Small training notebook.

## About me

I'm **Satvik Pandey**, from Manipal Institute of Technology, Bengaluru. I build projects in machine learning, computer vision and
data analytics.

GitHub: [@SATVIK-PANDEY-MITB](https://github.com/SATVIK-PANDEY-MITB)

## References

[Vision Transformer](https://arxiv.org/abs/2010.11929) · [Mixup](https://arxiv.org/abs/1710.09412) ·
[CutMix](https://arxiv.org/abs/1905.04899) · [RandAugment](https://arxiv.org/abs/1909.13719) ·
[timm](https://github.com/huggingface/pytorch-image-models)
