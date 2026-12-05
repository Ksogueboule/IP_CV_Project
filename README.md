# Satellite Region Classifier for Natural Land Cover

Team 6 compares a color-histogram and Sobel-feature k-nearest-neighbors baseline against an ImageNet-pretrained ResNet-18 CNN on four EuroSAT natural land-cover classes: forest, herbaceous vegetation, river, and sea/lake. The project builds reproducible data splits, measures development and robustness performance, and evaluates perturbations such as brightness changes, Gaussian blur, and FGSM attacks.

[Read the comprehensive project report](PROJECT_REPORT.md) for methodology, detailed metrics, robustness analysis, limitations, and references.

## Run the PF4 demo

This branch includes the frozen kNN and ResNet-18 models and three sample images. The demo prints both predictions for five cases. It runs on CPU and needs Python 3.12.

From the repository root in Windows PowerShell:

~~~powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& $python demo_predict.py --examples
~~~

On Linux, use the same commands with the virtual environment executable at .venv/bin/python. On macOS, install the PyTorch pair from the default pip index by omitting the --index-url option. See the [official PyTorch 2.7.1 setup instructions](https://pytorch.org/get-started/previous-versions/#v271) for platform-specific commands.

After setup, Windows users can also double-click [Run-PF4-Demo.cmd](Run-PF4-Demo.cmd) or use **Ctrl+Shift+B** to run the build task in a trusted VS Code workspace.

Both models classify all three clean samples correctly. The darkened and blurred River inputs show one error from each model. The demo verifies the model hashes and runs inference directly using the bundled inputs.


## Video

[Watch the project video](TODO_VIDEO_URL)

## Setup

### 1. Create an environment

Use Python 3.12:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install a PyTorch/Torchvision build that matches the environment. The [PyTorch installer](https://pytorch.org/get-started/locally/) can generate the appropriate CPU or CUDA command. A CUDA build is recommended for CNN training and FGSM evaluation.

### 2. Prepare the data

The EuroSAT RGB archive is bundled in `data/EuroSAT_RGB.zip`. From the repository root:

```powershell
python -m zipfile -e data/EuroSAT_RGB.zip data
```

Verify that `data/EuroSAT_RGB/Forest`, `HerbaceousVegetation`, `River`, and `SeaLake` exist. Extraction can be skipped if the folder is already complete.

### 3. Build the reproducible manifest

```powershell
python manifest.py --data-root data/EuroSAT_RGB --output-dir artifacts/manifest
```

This creates the development/test partition and the three development folds in `artifacts/manifest/manifest.csv`.

## Run inference and evaluation

Run commands from the repository root.

### k-NN baseline

Run three-fold cross-validation and save metrics and pooled predictions:

```powershell
python baseline.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --output-dir artifacts/baseline-cv
```

The baseline tunes 16/32 histogram bins and k = 3/5/9 using development macro-F1.

### k-NN robustness stress test

Evaluate paired 200-image brightness and blur samples from development fold 0:

```powershell
python dev_stress.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --output-dir artifacts/dev-stress --fold 0 --bins 16 --k 3
```

### ResNet-18 inference/evaluation

Train and evaluate one head epoch, then fine-tune `layer4` for one epoch on each fold:

```powershell
python cnn_pilot.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --output-dir artifacts/cnn-cv/fold-0 --fold 0 --head-epochs 1 --finetune-epochs 1
python cnn_pilot.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --output-dir artifacts/cnn-cv/fold-1 --fold 1 --head-epochs 1 --finetune-epochs 1
python cnn_pilot.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --output-dir artifacts/cnn-cv/fold-2 --fold 2 --head-epochs 1 --finetune-epochs 1
```

The scripts save the best head and `layer4` checkpoints and validation predictions under each fold output directory.

### FGSM evaluation

Evaluate an untargeted FGSM attack against a saved ResNet-18 checkpoint and compare the same perturbed patches with k-NN:

```powershell
python cnn_fgsm.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --checkpoint artifacts/cnn-cv/fold-0/layer4_best.pt --output artifacts/cnn-fgsm/fold-0.json --fold 0 --epsilons 0 0.01 0.03 0.05 0.1 --knn-bins 16 --knn-k 3
```

Repeat with fold 1 or 2 by selecting the matching checkpoint and output path. The result reports clean and adversarial accuracy, macro-F1, and attack success rate.

### Automated FGSM tests

```powershell
python -m unittest test_cnn_fgsm.py
```

### Plot perturbation examples

Generate a pyplot grid comparing clean patches with brightness changes, Gaussian blur, and FGSM. Each image is annotated with the k-NN and ResNet-18 predicted class and whether it is correct:

```powershell
python visualize_perturbations.py
```

By default, the script saves `artifacts/perturbation_examples.png` using one sample from each class in development fold 0 and the saved fold-0 `layer4` checkpoint. Set `--device cpu` if you do not have a CUDA-capable setup.

To compare FGSM examples across several epsilon strengths for two images per class, run:

```powershell
python visualize_fgsm_attacks.py
```

This saves attacked-image and amplified-difference plots plus a CSV of k-NN and ResNet-18 predictions. Adjust the image count or strengths with `--images-per-class` and `--epsilons`.

## Main results

All values below are developmental; the reserved test split was not used. We pooled the confusion matrices from all three development validation folds (9,775 out-of-fold predictions) before calculating metrics. Macro precision, recall, and F1 are unweighted means across the four classes; zero-division values are set to zero.

| Model and evaluation | Images | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| k-NN, 16 bins, k = 3 | 9,775 | 93.65% | 93.74% | 93.40% | 93.49% |
| ResNet-18, head-only | 9,775 | 96.04% | 96.19% | 96.05% | 96.07% |
| ResNet-18, `layer4` + head fine-tuned | 9,775 | 98.85% | 98.86% | 98.83% | 98.84% |

### Per-class metrics: k-NN vs fine-tuned ResNet-18

| Class | k-NN precision | Recall | F1 | ResNet-18 precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 93.09% | 97.73% | 95.35% | 98.56% | 99.33% | 98.95% |
| Herbaceous vegetation | 90.71% | 96.16% | 93.36% | 98.40% | 98.75% | 98.57% |
| River | 93.06% | 87.76% | 90.34% | 99.05% | 98.16% | 98.61% |
| Sea/lake | 98.08% | 91.96% | 94.92% | 99.45% | 99.06% | 99.25% |

### k-NN paired stress results

| Condition | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Clean, 200-image fold-0 sample | 93.5% | 0.9355 |
| 0.7x brightness | 47.5% | 0.4141 |
| 1.3x brightness | 59.0% | 0.5681 |
| Gaussian blur, sigma = 1 pixel | 90.0% | 0.8998 |
| Gaussian blur, sigma = 2 pixels | 77.0% | 0.7629 |

### FGSM results pooled across three development folds

FGSM is generated against ResNet-18; both models are evaluated on the same perturbed uint8 RGB patches. Epsilon is quantized down to whole 8-bit pixel steps. Attack success rate is the fraction of each model's clean-correct images that become incorrect after perturbation.

| Effective epsilon | Model | Accuracy | Macro precision | Macro recall | Macro F1 | Attack success |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.0000 | ResNet-18 | 98.84% | 98.85% | 98.82% | 98.83% | 0.00% |
| 0.0000 | k-NN | 93.65% | 93.74% | 93.40% | 93.49% | 0.00% |
| 0.0078 | ResNet-18 | 23.01% | 19.59% | 23.58% | 21.10% | 76.75% |
| 0.0078 | k-NN | 88.50% | 89.92% | 88.45% | 88.32% | 6.42% |
| 0.0275 | ResNet-18 | 39.39% | 31.23% | 39.21% | 32.31% | 60.23% |
| 0.0275 | k-NN | 64.10% | 71.98% | 64.36% | 61.34% | 33.15% |
| 0.0471 | ResNet-18 | 42.20% | 38.66% | 41.63% | 34.20% | 57.43% |
| 0.0471 | k-NN | 35.38% | 46.82% | 35.66% | 24.78% | 63.55% |
| 0.0980 | ResNet-18 | 37.64% | 31.94% | 37.10% | 29.55% | 62.13% |
| 0.0980 | k-NN | 26.73% | 21.04% | 25.97% | 14.22% | 72.53% |

The FGSM values are pooled from the saved reports in `artifacts/cnn-fgsm/`. The fold-0 ResNet-18 clean confusion matrix in the FGSM report differs by one prediction from its saved CNN cross-validation report; the FGSM table uses the FGSM report's own clean baseline. Full per-class and attack metrics are in [evaluation_metrics.json](artifacts/evaluation_metrics.json).

## Dataset and limitations

The project uses 11,500 EuroSAT RGB patches: 9,775 development images and 1,725 reserved test images. No exact decoded-pixel duplicates cross the splits. The [EuroSAT RGB archive](https://zenodo.org/records/7711810) contains 27,000 images across ten published classes; this project uses four classes. EuroSAT is distributed under the [MIT license](data/EuroSAT-LICENSE.txt).

The manifest does not perform near-duplicate screening or verify geographic metadata for spatial separation. Development metrics are suitable for tuning and comparison, not as final test estimates. The held-out partition should remain untouched until preprocessing and model choices are frozen.

Contains modified Copernicus Sentinel data (EuroSAT release, 2018). See the [Copernicus Sentinel Data Legal Notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).

## AI use statement

We used AI assistance to help draft documentation, inspect and organize experiment output, and identify implementation and validation issues. Team members directed the work, reviewed repository changes, ran the experiments, and verified the reported metrics and commands.
