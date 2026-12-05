# Satellite Region Classifier for Natural Land Cover

**Team 6** · Joseph Minogue and Kadin Sawyer Yemi Ogueboule

December 4, 2026 · PF4 final report

## Abstract

We compared a color histogram and Sobel k-nearest-neighbors (kNN) classifier with an ImageNet-pretrained ResNet-18 on four EuroSAT RGB classes. On 1,725 held-out images, kNN achieved 94.78% accuracy and 0.9466 macro-F1. ResNet-18 achieved 98.49% accuracy and 0.9851 macro-F1. We also evaluated brightness, blur, latency, and boundary cases.

## 1. Task and data

The classifier assigns a 64 × 64 overhead RGB patch to forest, herbaceous vegetation, river, or sea/lake. These surface labels can help organize imagery for environmental mapping. Our targets were **at least 90% test accuracy and 0.85 test macro-F1**, with an improvement over kNN.

EuroSAT contains Sentinel-2 image patches from Europe [1]. We used four of the ten original classes. The split reserves 15% per class, with three stratified, group-aware development folds (3,258, 3,258, and 3,259 patches) generated using seed 42.

| Label | Total | Development | Reserved test |
| --- | --- | --- | --- |
| Forest | 3,000 | 2,550 | 450 |
| Herbaceous vegetation | 3,000 | 2,550 | 450 |
| River | 2,500 | 2,125 | 375 |
| Sea/lake | 3,000 | 2,550 | 450 |
| **Total** | **11,500** | **9,775** | **1,725** |

The manifest hashes decoded RGB pixels with SHA-256 and found zero exact duplicates. The split does not establish geographic independence. Near-duplicate and neighboring scenes could occur across partitions.

## 2. Models

**kNN.** Each patch produces normalized RGB histograms and two Sobel-gradient magnitude statistics (mean and standard deviation). Three-fold development macro-F1 selected 16 bins/channel and Euclidean k = 3 from 16/32 bins and k = 3/5/9. That configuration yields 50 features. Each scaler is fit only to its training data.

**ResNet-18.** The CNN uses Torchvision ImageNet weights [2] and a new four-output classification head. We resize the whole patch bilinearly to 224 × 224 and apply ImageNet normalization. During training only, each axis is independently flipped with probability 0.5. We train the head for one epoch at learning rate 0.001 and then fine-tune the last block and head for one epoch at 0.0001. Both phases use Adam, cross-entropy, batch size 32, and weight decay 0.0001. Frozen backbone blocks retain their batch normalization statistics.

<!-- pagebreak -->

## 3. Development experiments

Each model trained on two folds and predicted the third. We pooled the confusion matrices for all 9,775 out-of-fold predictions from the regenerated runs. Accuracy counts the fraction correct. Macro-F1 averages each class's F1 equally, where F1 is the harmonic mean of precision and recall. Since development results guided model choices, the reserved test is the primary performance estimate.

| Model | Patches | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| kNN, 16 bins, k = 3 | 9,775 | 93.65% | 0.9349 |
| ResNet-18, head only | 9,775 | 96.03% | 0.9606 |
| ResNet-18, fine-tuned | 9,775 | 98.81% | 0.9880 |

Fine-tuning increased pooled accuracy by **5.17 percentage points** over kNN. The most frequent kNN error was river classified as herbaceous vegetation. kNN made that error on 205 of 2,125 river patches. ResNet-18 made that error on 27 patches.

### Preprocessing comparison

We compared unmodified patches, gamma correction at 0.8 and 1.2, and Gaussian smoothing at σ = 0.5 pixel. For each condition we applied the transform at 64 × 64 to both training and validation patches, then fit the same kNN configuration separately in each fold. Gamma used normalized RGB intensities raised to the specified power. Gaussian filtering operated independently on each channel with reflection padding. The development-only comparison kept the holdout untouched and showed no gain from these transforms.

| Development kNN input | Accuracy | Macro-F1 |
| --- | --- | --- |
| Unmodified | 93.65% | 0.9349 |
| Gamma 0.8 | 93.40% | 0.9326 |
| Gamma 1.2 | 93.25% | 0.9310 |
| Gaussian σ = 0.5 px | 93.37% | 0.9322 |

## 4. Reserved test protocol

We fixed seed 42, the existing partition, unmodified inputs, the kNN configuration, and the one-plus-one epoch CNN schedule before scoring the reserved set. We fit both final models on all 9,775 development patches and saved their trained state. CNN training ended after the fixed two phases, using the final epoch checkpoint. Both models scored the same 1,725 test patches once. The frozen protocol includes the manifest hash, model settings and software versions.

<!-- pagebreak -->

## 5. Reserved test results

| Model | Patches | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Histogram/Sobel kNN | 1,725 | 94.78% | 0.9466 |
| Fine-tuned ResNet-18 | 1,725 | 98.49% | 0.9851 |

ResNet-18 exceeded the proposal targets and improved on kNN by **3.71 percentage points** in accuracy and **3.84 percentage points** in macro-F1.

| Class | Test support | kNN recall | ResNet-18 recall |
| --- | --- | --- | --- |
| Forest | 450 | 98.00% | 98.22% |
| Herbaceous vegetation | 450 | 96.89% | 97.56% |
| River | 375 | 89.07% | 98.67% |
| Sea/lake | 450 | 94.22% | 99.56% |

Both confusion matrices use true classes as rows and predicted classes as columns. kNN labeled 34 of the 375 held-out river patches as herbaceous vegetation. ResNet-18 labeled 0 that way.

### Histogram/Sobel kNN counts

| True label | Forest | Herbaceous | River | Sea/lake |
| --- | --- | --- | --- | --- |
| Forest | 441 | 4 | 1 | 4 |
| Herbaceous vegetation | 7 | 436 | 6 | 1 |
| River | 6 | 34 | 334 | 1 |
| Sea/lake | 14 | 3 | 9 | 424 |

### Fine-tuned ResNet-18 counts

| True label | Forest | Herbaceous | River | Sea/lake |
| --- | --- | --- | --- | --- |
| Forest | 442 | 3 | 1 | 4 |
| Herbaceous vegetation | 5 | 439 | 2 | 4 |
| River | 0 | 0 | 370 | 5 |
| Sea/lake | 1 | 0 | 1 | 448 |


### Single-image inference latency

Each timed call started with the same decoded RGB patches in host memory. The measurement includes preprocessing and returning a prediction, with 10 warm-up images and 100 timed calls per model (25 per class). kNN ran on the CPU with two native threads, while ResNet-18 ran on the RTX 3080 Ti Laptop GPU and included host-to-device transfer. This compares the tested deployment paths and excludes file decoding.

| Model | Median | 95th percentile | Mean |
| --- | --- | --- | --- |
| kNN (CPU) | 3.64 ms | 4.16 ms | 3.61 ms |
| ResNet-18 (GPU) | 5.10 ms | 7.03 ms | 5.50 ms |

<!-- pagebreak -->

## 6. Image perturbations and failure cases

### Brightness and blur on the reserved test subset

We sampled 50 test patches per class with seed 42. Both models received the same 200 source patches under all five conditions. At 64 × 64 we scaled RGB brightness with rounding and clipping, or Gaussian-blurred each image with reflection padding. The stress conditions test sensitivity to input changes with the final models fixed.

| Condition | kNN accuracy | kNN macro-F1 | ResNet accuracy | ResNet macro-F1 |
| --- | --- | --- | --- | --- |
| Clean | 92.50% | 0.9250 | 99.50% | 0.9950 |
| Brightness ×0.7 | 48.00% | 0.3927 | 95.50% | 0.9553 |
| Brightness ×1.3 | 58.00% | 0.5532 | 99.50% | 0.9950 |
| Blur σ = 1 px | 85.50% | 0.8537 | 65.50% | 0.5895 |
| Blur σ = 2 px | 77.00% | 0.7662 | 35.00% | 0.2603 |

At 0.7× brightness, kNN accuracy changed from 92.50% to 48.00%. ResNet-18 retained 95.50% accuracy under that shift, but fell to 35.00% at σ = 2 px, versus 77.00% for kNN. In this sample, the CNN handled brightness changes better and was more sensitive to blur.

![Figure 1. Accuracy on the same 200 reserved patches under five input conditions.](report_assets/heldout_paired_stress.png)

### Vegetation–water boundary review

We sampled 48 reserved patches (12 per class, seed 42). Reviewing images before joining predictions, we included 11 patches with visible water and vegetation meeting inside the patch. Ten carry the river label and one carries the sea/lake label. Both classifiers correctly labeled all 11 qualifying patches. The small sample and strong river representation limit conclusions about boundary performance.

![Figure 2. Three visually selected vegetation–water boundary patches from the reserved test review.](report_assets/boundary_examples.png)

<!-- pagebreak -->

## 7. Adversarial perturbations on development folds

We ran untargeted FGSM [3] against each fold's fine-tuned ResNet-18 in original 64 × 64 RGB pixel space and evaluated both classifiers on identical quantized patches. Effective ε is reported in [0, 1] intensity units after rounding the bound down to whole 8-bit steps. kNN is evaluated for transfer of the perturbation computed on ResNet-18. Attack success is the fraction of each model's own clean-correct patches that became incorrect.

| Effective ε | kNN accuracy | kNN success rate | ResNet accuracy | ResNet success rate |
| --- | --- | --- | --- | --- |
| 0.0000 | 93.65% | 0.00% | 98.81% | 0.00% |
| 0.0078 | 88.45% | 6.43% | 23.02% | 76.74% |
| 0.0275 | 64.17% | 33.07% | 39.49% | 60.11% |
| 0.0471 | 35.32% | 63.61% | 42.47% | 57.14% |
| 0.0980 | 26.71% | 72.53% | 37.74% | 61.99% |

ResNet-18 accuracy dropped sharply at the smallest nonzero ε and varied nonmonotonically across the larger settings. The kNN transfer results follow a different pattern as ε increases. FGSM uses its own ε = 0 reference, which matched the pooled clean CNN development matrix in the regenerated run.

![Figure 3. Pooled development accuracy and attack success across effective epsilon values.](report_assets/fgsm_accuracy_and_attack_success.png)

The report assets include the [example patches](report_assets/fgsm_examples_by_epsilon.png) and [amplified pixel differences](report_assets/fgsm_examples_by_epsilon_deltas.png) for inspection.

<!-- pagebreak -->

## 8. Conclusion and limitations

On the reserved split, the fine-tuned CNN improved clean classification and reduced river-to-herbaceous confusion. Brightness and blur exposed model behavior that clean accuracy alone did not capture. The comparison covers four categories in European Sentinel-2 RGB imagery. Performance on other regions, sensors, acquisition conditions, and infrared bands remains unmeasured. Exact pixel hashing does not exclude neighboring or near-duplicate scenes. Results use a single fixed seed and a short CNN schedule. Training variability remains unmeasured. The preprocessing comparison was performed for kNN. A follow-up study could screen for near duplicates, use spatially separated validation, and repeat training across seeds.

## Reproducibility

The [README](README.md) explains how to run the demo and reproduce training and evaluation. The repository includes the data archive, the [frozen manifest](report_assets/frozen_manifest.csv), and the two frozen classifiers. `final_evaluate.py` fits and scores the final models. `preprocess_ablation.py` evaluates the four development-only kNN preprocessing conditions. The [report assets](report_assets/) contain the dated protocol, held-out predictions, performance summaries, and figures. The final experiment used Python 3.12, PyTorch 2.7.1 with CUDA 12.8, Torchvision 0.22.1, and scikit-learn 1.9.1. The [run protocol](report_assets/frozen_protocol.json) records the exact software versions and manifest hash.

## References

1. P. Helber, B. Bischke, A. Dengel, and D. Borth, “EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification,” 2019. [Paper](https://arxiv.org/abs/1709.00029) · [RGB dataset](https://zenodo.org/records/7711810). EuroSAT is distributed under the [MIT license](data/EuroSAT-LICENSE.txt). Contains modified Copernicus Sentinel data (EuroSAT release, 2018).
2. Torchvision, [ResNet-18 and pretrained weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
3. I. J. Goodfellow, J. Shlens, and C. Szegedy, “Explaining and Harnessing Adversarial Examples,” 2015. [Paper](https://arxiv.org/abs/1412.6572).

## Acknowledgment of AI use

AI assistance helped implement and run the final evaluation and preprocessing comparison, review example patches, and compile the report and figures from the saved outputs. The team chose the project, delivered the earlier milestones, and developed the original pipelines. The final report and experiment outputs are available for team review.
