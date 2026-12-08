# Satellite Region Classifier for Natural Land Cover

ECE 492 Team 6 · Joseph Minogue and Kadin Sawyer Yemi Ogueboule

Can a pretrained CNN improve on a simple image-processing baseline for classifying 64 × 64 satellite images? We compare k-nearest neighbors (kNN) with ResNet-18 on the forest, herbaceous vegetation, river, and sea/lake classes in EuroSAT. [PF4 final report](PROJECT_REPORT.md)

## Video

Submitted on Kritik.

## Final pipeline

1. Split the 11,500 EuroSAT images into three development folds and a 1,725-image held-out set. A decoded-pixel hash check found zero exact duplicates. [Frozen manifest](report_assets/frozen_manifest.csv)
2. Keep kNN inputs at 64 × 64. Resize the whole patch to 224 × 224 and apply ImageNet normalization for ResNet-18. Use random flips during CNN training.
3. Build and scale 50 features from RGB histograms and Sobel-gradient statistics, then classify with kNN using 16 histogram bins per channel and k = 3.
4. Train a new four-class head on an ImageNet-pretrained ResNet-18 for one epoch, then fine-tune `layer4` and the head for one epoch.
5. Freeze the model settings, fit both final models on all 9,775 development images, and score the same 1,725 held-out images. Evaluate brightness and blur on a paired subset. [Frozen protocol](report_assets/frozen_protocol.json)

## Held-out results

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Histogram/Sobel kNN baseline | 94.78% | 0.9466 |
| Fine-tuned ResNet-18 | 98.49% | 0.9851 |
| Proposal threshold | 90.00% | 0.8500 |

ResNet-18 exceeded both proposal thresholds and beat the baseline by 3.71 percentage points in accuracy. River recall rose from 89.07% to 98.67%. [Final metrics](report_assets/final_test_metrics.json) · [Held-out predictions](report_assets/final_test_predictions.csv) · [Confusion matrices](report_assets/heldout_confusion_matrices.png)

## Failure analysis

On the same 200 held-out images, kNN reached **48.0%** accuracy at 0.7× brightness, while ResNet-18 reached **95.5%**. At Gaussian blur σ = 2 pixels, kNN reached **77.0%** and ResNet-18 fell to **35.0%**. Both models correctly classified all 11 visually selected vegetation–water boundary patches. Ten were rivers, which limits what that sample can tell us about other classes. [Paired stress results](report_assets/stress_metrics.json) · [Boundary review](report_assets/boundary_metrics.json)

![Held-out River_1313 shown clean, darkened to 0.7× brightness, and blurred at σ = 2 pixels](report_assets/river_1313_failure.png)

| River_1313 condition | kNN prediction | ResNet-18 prediction |
| --- | --- | --- |
| Clean | River | River |
| 0.7× brightness | Herbaceous vegetation | River |
| Gaussian blur, σ = 2 pixels | River | Sea/lake |

Darkening may shift the RGB histograms used by kNN. Blur may erase spatial detail that helps ResNet-18 distinguish a river from a wider body of water. These are hypotheses based on the paired example and aggregate results.

## Fast Gradient Sign Method Metrics and Examples 

A little later in our development, we had decided to flesh out our project more to test against other types of distortions, primarily how our approaches would behave if a perturbation created based on the parameters of the ResNet-18 were added to images; check out [this branch](https://github.com/Ksogueboule/IP_CV_Project/tree/pf4) to see some more information and metrics.  


## Key decisions and use of AI

AI helped structure the plan, propose comparisons, and document the final evaluation. [PF2 Stage 2 planning and validation](PF2%20-%20Planning%20and%20Validation.pdf)

1. We added a head-only comparison. Fine-tuning increased development accuracy from **96.03%** to **98.81%**. [Development metrics](report_assets/evaluation_metrics.json)
2. We checked the AI review's wording, which implied the model required 224 × 224 inputs. The default Torchvision weight transform resizes to 256 pixels and center-crops to 224. We chose to resize directly to 224 × 224 to preserve the full satellite patch and retained ImageNet normalization. [Torchvision ResNet-18 documentation](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.resnet18.html)
3. We kept the parameter search small and fixed the CNN schedule. A development-only comparison showed that gamma correction and mild smoothing did not improve kNN, so we kept the original patches. [Preprocessing comparison](report_assets/ablation_metrics.json)

We verified the final metrics against the saved predictions, checked that every prediction matched the held-out manifest, and confirmed the checkpoints still matched the hashes recorded before testing. [Verification record](report_assets/verification.json)

## Setup

Use Python 3.12. For CPU-only inference on Windows or Linux, install the following from the repository root. The PowerShell examples use the virtual environment directly, so activation is optional.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

On Linux, use `.venv/bin/python` in place of the Windows executable. To match the final GPU environment, use the [PyTorch 2.7.1 CUDA 12.8 build](https://pytorch.org/get-started/previous-versions/#v271) by replacing `whl/cpu` with `whl/cu128`. A CUDA build is recommended for training and robustness evaluation. The [recorded run protocol](report_assets/frozen_protocol.json) lists the final environment and training settings.

## Run the demo

The checkout includes the two frozen models and three sample inputs. This command verifies the checkpoint checksums, then runs both models on five cases without training or extracting the dataset.

```powershell
& $python demo_predict.py --examples
```

The three clean images are correctly classified by both models. On the darkened River image, kNN predicts herbaceous vegetation while ResNet-18 predicts River. On the blurred River image, kNN predicts River while ResNet-18 predicts sea/lake.

On Windows, you can also double-click `Run-PF4-Demo.cmd`. In VS Code, run the `Run PF4 demo` build task with **Ctrl+Shift+B**. For another 64 × 64 RGB input, use `--image path/to/image.jpg --condition clean` in place of `--examples`.

## Reproduce training and evaluation

Extract the bundled EuroSAT archive for training and evaluation. Use the included frozen manifest to retain the exact development folds and held-out split used in the report.

```powershell
& $python -m zipfile -e data/EuroSAT_RGB.zip data
$manifest = "report_assets/frozen_manifest.csv"
```

To inspect how the split was built, run `manifest.py --data-root data/EuroSAT_RGB --output-dir artifacts/manifest` with the same Python executable. Use the [frozen manifest](report_assets/frozen_manifest.csv) for comparisons to the submitted results.

### k-NN baseline

Run three-fold cross-validation and save metrics and pooled predictions:

```powershell
& $python baseline.py --manifest $manifest --data-root data/EuroSAT_RGB --output-dir artifacts/baseline-cv
```

The baseline tunes 16/32 histogram bins and k = 3/5/9 using development macro-F1.

### k-NN robustness stress test

Evaluate paired 200-image brightness and blur samples from development fold 0:

```powershell
& $python dev_stress.py --manifest $manifest --data-root data/EuroSAT_RGB --output-dir artifacts/dev-stress --fold 0 --bins 16 --k 3
```

### ResNet-18 inference/evaluation

Train and evaluate one head epoch, then fine-tune `layer4` for one epoch on each fold:

```powershell
& $python cnn_pilot.py --manifest $manifest --data-root data/EuroSAT_RGB --output-dir artifacts/cnn-cv/fold-0 --fold 0 --head-epochs 1 --finetune-epochs 1
& $python cnn_pilot.py --manifest $manifest --data-root data/EuroSAT_RGB --output-dir artifacts/cnn-cv/fold-1 --fold 1 --head-epochs 1 --finetune-epochs 1
& $python cnn_pilot.py --manifest $manifest --data-root data/EuroSAT_RGB --output-dir artifacts/cnn-cv/fold-2 --fold 2 --head-epochs 1 --finetune-epochs 1
```

The scripts save the best head and `layer4` checkpoints and validation predictions under each fold output directory.

### FGSM evaluation

Evaluate an untargeted FGSM attack against a saved ResNet-18 checkpoint and compare the same perturbed patches with k-NN:

```powershell
& $python cnn_fgsm.py --manifest $manifest --data-root data/EuroSAT_RGB --checkpoint artifacts/cnn-cv/fold-0/layer4_best.pt --output artifacts/cnn-fgsm/fold-0.json --fold 0 --epsilons 0 0.01 0.03 0.05 0.1 --knn-bins 16 --knn-k 3
```

Repeat with fold 1 or 2 by selecting the matching checkpoint and output path. The result reports clean and adversarial accuracy, macro-F1, and attack success rate.

### Automated FGSM tests

```powershell
& $python -m unittest test_cnn_fgsm.py
```

### Plot perturbation examples

Generate a pyplot grid comparing clean patches with brightness changes, Gaussian blur, and FGSM. Each image is annotated with the k-NN and ResNet-18 predicted class and whether it is correct:

```powershell
& $python visualize_perturbations.py --manifest $manifest
```

By default, the script saves `artifacts/perturbation_examples.png` using one sample from each class in development fold 0 and the saved fold-0 `layer4` checkpoint. Set `--device cpu` if you do not have a CUDA-capable setup.

To compare FGSM examples across several epsilon strengths for two images per class, run:

```powershell
& $python visualize_fgsm_attacks.py --manifest $manifest
```

This saves attacked-image and amplified-difference plots plus a CSV of k-NN and ResNet-18 predictions. Adjust the image count or strengths with `--images-per-class` and `--epsilons`.

### PF4 final evaluation

The final protocol fixes seed 42, kNN with 16 bins per channel and k = 3, and ResNet-18 with one head epoch followed by one last-block epoch. Both models fit all 9,775 development images. The evaluator saves the fitted models before scoring the 1,725 reserved test images, then measures a paired brightness/blur subset and single-image latency.

```powershell
& $python final_evaluate.py --manifest $manifest --data-root data/EuroSAT_RGB --output-dir artifacts/final-repro --device cuda
```

Use a fresh output directory for each independent run. On CPU, set `--device cpu`; training and latency can differ from the reported CUDA run. The output includes the protocol, model hashes, predictions, stress metrics, and timing samples. To try the new checkpoints with the demo, pass `--model-dir artifacts/final-repro`.

See the [single-image timing samples](report_assets/latency_samples.csv) for the submitted measurements.

### Development-only preprocessing comparison

```powershell
& $python preprocess_ablation.py --manifest $manifest --data-root data/EuroSAT_RGB --output-dir artifacts/preprocessing
```

## Dataset and limitations

The project uses 11,500 EuroSAT RGB patches: 9,775 development images and 1,725 reserved test images. No exact decoded-pixel duplicates cross the splits. The [EuroSAT RGB archive](https://zenodo.org/records/7711810) contains 27,000 images across ten published classes; this project uses four classes. EuroSAT is distributed under the [MIT license](data/EuroSAT-LICENSE.txt).

The manifest does not perform near-duplicate screening or verify geographic metadata for spatial separation. Development scores describe tuning and cross-validation. The reserved test comparison uses fixed settings and the original split.

Contains modified Copernicus Sentinel data (EuroSAT release, 2018). See the [Copernicus Sentinel Data Legal Notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).
