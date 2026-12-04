# Satellite Region Classifier for Natural Land Cover

**Team 6 — Development evaluation report**

## Abstract

This project compares a hand-engineered color-histogram/Sobel k-nearest-neighbors (k-NN) classifier with an ImageNet-pretrained ResNet-18 for four EuroSAT RGB land-cover classes: forest, herbaceous vegetation, river, and sea/lake. On pooled three-fold development predictions, the selected k-NN baseline reaches 93.65% accuracy and 93.49% macro-F1. Fine-tuning the ResNet-18 `layer4` block and classification head reaches 98.85% accuracy and 98.84% macro-F1. Robustness experiments show that the k-NN baseline is sensitive to large brightness changes and blur, while an untargeted fast gradient sign method (FGSM) attack generated against ResNet-18 can substantially reduce the performance of both models.

These are development results, not final test estimates. The reserved 1,725-image test partition has not been evaluated. In particular, model and baseline settings were selected using the development folds, so the results below should not be presented as held-out generalization performance.

## 1. Task and scope

Given a single overhead 64 x 64 RGB image patch, predict one of four visible land-cover labels:

1. Forest
2. Herbaceous vegetation
3. River
4. Sea/lake

These are image-level surface categories, not complete ecological biome labels. The proposal set targets of at least 90% test accuracy and 0.85 test macro-F1; these were goals, not achieved test results. Development scores exceed those thresholds, but the held-out test set must remain unused until the pipeline and evaluation protocol are frozen.

## 2. Dataset and split protocol

The project uses the four-class subset of the EuroSAT RGB dataset. The source subset contains 11,500 64 x 64 RGB JPEGs.

| Class | Total | Development | Reserved test |
| --- | ---: | ---: | ---: |
| Forest | 3,000 | 2,550 | 450 |
| Herbaceous vegetation | 3,000 | 2,550 | 450 |
| River | 2,500 | 2,125 | 375 |
| Sea/lake | 3,000 | 2,550 | 450 |
| **Total** | **11,500** | **9,775** | **1,725** |

With seed 42, the manifest assigns 15% of each class to the reserved test partition. The remaining development data is divided into three stratified, group-aware folds. Each fold is used once for validation while the other two folds are used for training. The fold sizes are 3,258, 3,258, and 3,259 images.

Images are grouped by SHA-256 hashes of decoded RGB pixels. The inventory found no exact duplicates, so no images were removed. The hash-based grouping prevents exact pixel duplicates from crossing partitions; it does **not** screen near duplicates or ensure geographic separation. No verified geolocation metadata was available.

## 3. Models and training

### 3.1 Histogram/Sobel k-NN baseline

For each image, the baseline extracts:

- Per-channel RGB color histograms, evaluated at 16 or 32 bins per channel.
- Mean and standard deviation of grayscale Sobel-gradient magnitude.

The resulting feature vectors contain 50 values for the 16-bin configuration and 98 values for the 32-bin configuration. A `StandardScaler` is fit on each training fold only. Euclidean k-NN is evaluated with k = 3, 5, and 9; the selected configuration is 16 bins per channel and k = 3, chosen by mean development-fold macro-F1. No test images are used to fit, tune, or score the baseline.

### 3.2 ResNet-18 transfer learning

The CNN uses Torchvision's ImageNet `IMAGENET1K_V1` ResNet-18 weights with a new four-output fully connected layer. Each source patch is bilinearly resized to 224 x 224 and normalized with the pretrained weights' ImageNet mean and standard deviation.

Training is performed independently on each development fold with seed 42 and batch size 32:

1. Train the new classification head for one epoch while freezing the feature extractor (Adam, learning rate 0.001).
2. Restore the best head checkpoint, unfreeze `layer4` and the head, and train for one epoch (Adam, learning rate 0.0001 for both parameter groups).

Both phases use cross-entropy loss and weight decay 0.0001. Training uses independent horizontal and vertical flips, each with probability 0.5. The reported `layer4` model is the fine-tuned model, not the head-only checkpoint.

## 4. Metrics and aggregation

For a class, precision is TP / (TP + FP), recall is TP / (TP + FN), and F1 is the harmonic mean of precision and recall. Macro precision, recall, and F1 are unweighted means across the four classes; zero-division values are set to zero.

Clean-model metrics below are computed after summing the three development-fold confusion matrices, giving 9,775 out-of-fold predictions. This pooled approach gives each development image one validation prediction. It is not independent of model/configuration selection: the baseline configuration was selected on these same folds, and the CNN checkpoint was selected using fold validation performance.

## 5. Clean development results

| Model | Images | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| k-NN, 16 bins, k = 3 | 9,775 | 93.65% | 93.74% | 93.40% | 93.49% |
| ResNet-18, head-only | 9,775 | 96.04% | 96.19% | 96.05% | 96.07% |
| ResNet-18, `layer4` + head fine-tuned | 9,775 | 98.85% | 98.86% | 98.83% | 98.84% |

Fine-tuning improves pooled accuracy by 5.21 percentage points and macro-F1 by 5.35 points over the selected k-NN baseline.

### Per-class precision, recall, and F1

| Class | k-NN precision | Recall | F1 | Fine-tuned ResNet precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 93.09% | 97.73% | 95.35% | 98.56% | 99.33% | 98.95% |
| Herbaceous vegetation | 90.71% | 96.16% | 93.36% | 98.40% | 98.75% | 98.57% |
| River | 93.06% | 87.76% | 90.34% | 99.05% | 98.16% | 98.61% |
| Sea/lake | 98.08% | 91.96% | 94.92% | 99.45% | 99.06% | 99.25% |

### Confusion matrices

Rows are true labels and columns are predicted labels. Class order is Forest, Herbaceous vegetation, River, Sea/lake.

**Selected k-NN**

| True \ Predicted | Forest | Herbaceous | River | Sea/lake |
| --- | ---: | ---: | ---: | ---: |
| Forest | 2,492 | 19 | 11 | 28 |
| Herbaceous | 19 | 2,452 | 72 | 7 |
| River | 44 | 205 | 1,865 | 11 |
| Sea/lake | 122 | 27 | 56 | 2,345 |

**Fine-tuned ResNet-18**

| True \ Predicted | Forest | Herbaceous | River | Sea/lake |
| --- | ---: | ---: | ---: | ---: |
| Forest | 2,533 | 12 | 1 | 4 |
| Herbaceous | 22 | 2,518 | 4 | 6 |
| River | 8 | 27 | 2,086 | 4 |
| Sea/lake | 7 | 2 | 15 | 2,526 |

The most frequent baseline confusion is river classified as herbaceous vegetation (205 of 2,125 river patches). Fine-tuning reduces this error to 27 of 2,125 in its pooled development predictions.

## 6. Image perturbation experiments

### 6.1 Brightness and blur

The paired stress pilot uses 200 images from development fold 0 (50 per class), with the k-NN classifier trained on the other two development folds. Brightness multipliers are applied to RGB values with clipping; Gaussian blur uses the stated sigma in pixels at the original 64 x 64 resolution.

| Condition | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Clean | 93.50% | 93.55% |
| Brightness x0.7 | 47.50% | 41.41% |
| Brightness x1.3 | 59.00% | 56.81% |
| Gaussian blur, sigma = 1 px | 90.00% | 89.98% |
| Gaussian blur, sigma = 2 px | 77.00% | 76.29% |

This pilot suggests the selected k-NN baseline is much more sensitive to brightness shifts than to mild blur. It is a single-fold, 200-image sample and does not establish full-dataset or CNN robustness.

### 6.2 FGSM robustness

Untargeted FGSM gradients are computed against the ResNet-18 on the original 64 x 64 RGB inputs. Epsilon is a per-channel intensity bound in [0, 1], then rounded down to whole 8-bit pixel steps. The same quantized adversarial patch is evaluated by ResNet-18 and k-NN. k-NN is trained on the two folds outside each validation fold. The k-NN results therefore measure transfer of an attack optimized for ResNet-18, not a k-NN-specific attack.

Confusion matrices and attack-success counts are pooled across the three fold reports. Attack success rate is computed separately for each model: among images that model classified correctly at epsilon 0, the fraction misclassified after the attack.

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

The attack sharply lowers ResNet-18 performance at the smallest nonzero effective epsilon. At larger strengths, both classifiers degrade, and the k-NN classifier's attack-success rate exceeds ResNet-18's at the two largest tested levels. These results are specific to this model, dataset split, preprocessing, and attack procedure; they do not measure performance under adaptive attacks against k-NN or under adversarial training.

The stored fold-0 ResNet-18 epsilon-zero confusion matrix differs by one prediction from the saved CNN cross-validation report. The FGSM table uses the FGSM reports' own clean baseline; the clean-model section uses the CNN cross-validation reports.

### Visual examples

The following figures show example outputs, not aggregate performance estimates.

![Clean and common image perturbations with k-NN and ResNet-18 predictions](artifacts/perturbation_examples.png)

![FGSM attacks at multiple epsilon values with model predictions](artifacts/fgsm_examples_by_epsilon.png)

![FGSM perturbation differences amplified four times](artifacts/fgsm_examples_by_epsilon_deltas.png)

The FGSM example figures contain two development images per class and requested epsilon values 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, and 0.2. The difference figure is amplified for visibility; it is not the attack magnitude shown at its original scale.

## 7. Discussion

On clean development data, the fine-tuned ResNet-18 substantially outperforms the selected feature-based baseline. The largest remaining baseline issue is river/herbaceous confusion, consistent with those classes sharing visual characteristics in RGB patches. Fine-tuning improves all four per-class F1 scores in these development results.

The robustness experiments reveal a trade-off not captured by clean accuracy alone. The k-NN baseline is strongly affected by brightness scaling and moderate blur. Under ResNet-targeted FGSM, k-NN retains more clean accuracy than ResNet-18 at the smallest tested epsilon, but its performance also falls at stronger perturbations. The attacks are intentionally adversarial and should not be interpreted as ordinary sensor or acquisition noise.

## 8. Limitations and next steps

- **No final test evaluation:** the reserved test partition has not been scored. Freeze preprocessing, model settings, and evaluation procedures before reporting test performance.
- **Development tuning bias:** the selected k-NN configuration and CNN checkpoint use development-fold validation performance. The pooled scores are useful for development comparison, but are not independent final estimates.
- **Limited training schedule:** the CNN uses one epoch per phase. Longer training, repeated seeds, calibration, and confidence intervals have not been evaluated.
- **Incomplete robustness coverage:** brightness and blur were tested only for k-NN on a 200-image fold-0 sample. CNN brightness/blur evaluation and full-fold stress analysis remain future work.
- **FGSM scope:** attacks are generated against ResNet-18; this does not represent attacks optimized for k-NN, iterative attacks, physical perturbations, or adversarial training.
- **Spatial and near-duplicate leakage:** only exact decoded-pixel duplicates were checked. Near duplicates were not screened and geographic separation could not be verified.
- **Limited domain:** EuroSAT is European Sentinel-2 RGB imagery. Results do not establish worldwide performance, performance on other sensors, or behavior under heavy clouds, snow/ice, or infrared inputs.
- **Timing not reported:** matched inference latency and throughput were not measured.
- **Boundary review incomplete:** a systematic review of vegetation-water boundary errors has not been completed.

Recommended next steps are to freeze the pipeline, document the remaining robustness and boundary analyses, measure matched inference timing, and evaluate the reserved test set once. If spatial metadata can be obtained, a spatially separated evaluation would provide a stronger generalization test.

## 9. Reproducibility

See the [README](README.md) for environment setup, dependency installation, dataset extraction, and complete command options. The principal commands from the repository root are:

```powershell
python manifest.py --data-root data/EuroSAT_RGB --output-dir artifacts/manifest
python baseline.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --output-dir artifacts/baseline-cv
python cnn_pilot.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --output-dir artifacts/cnn-cv/fold-0 --fold 0 --head-epochs 1 --finetune-epochs 1
python dev_stress.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --output-dir artifacts/dev-stress --fold 0 --bins 16 --k 3
python cnn_fgsm.py --manifest artifacts/manifest/manifest.csv --data-root data/EuroSAT_RGB --checkpoint artifacts/cnn-cv/fold-0/layer4_best.pt --output artifacts/cnn-fgsm/fold-0.json --fold 0 --epsilons 0 0.01 0.03 0.05 0.1 --knn-bins 16 --knn-k 3
```

Repeat CNN training and FGSM evaluation for folds 1 and 2. The report's derived precision, recall, F1, and pooled FGSM metrics are saved in [evaluation_metrics.json](artifacts/evaluation_metrics.json). Re-run `python -m unittest test_cnn_fgsm.py` to execute the focused FGSM tests.

## 10. Dataset attribution and references

The dataset is EuroSAT RGB by Patrick Helber, Benjamin Bischke, Andreas Dengel, and Damian Borth. The source archive includes 27,000 images across ten classes; this project uses the four classes listed above. EuroSAT is distributed under the [MIT license](data/EuroSAT-LICENSE.txt). The imagery contains modified Copernicus Sentinel data (EuroSAT release, 2018); see the [Copernicus Sentinel Data Legal Notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).

1. P. Helber et al., “[EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification](https://arxiv.org/abs/1709.00029),” 2019. Dataset archive: [Zenodo](https://zenodo.org/records/7711810).
2. PyTorch/Torchvision, [ResNet-18 model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
3. I. Goodfellow, J. Shlens, and C. Szegedy, “[Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572),” 2015.

## AI use statement

AI assistance was used to help draft and organize documentation, inspect experiment outputs, and identify implementation and validation issues. Team members directed the project, reviewed the changes, ran experiments, and checked the reported metrics and commands.
