"""Evaluate untargeted FGSM robustness on a saved ResNet-18 development checkpoint."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from baseline import BINS, NEIGHBORS, extract_features, extract_features_from_images
from cnn_pilot import CLASSES, compute_metrics, development_rows, load_subset, raw_inputs


def fgsm_attack(images, epsilon, data_grad):
    """Perturb raw RGB images by epsilon in [0, 1] pixel space."""
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be a finite, non-negative value")
    return (images + epsilon * data_grad.sign()).clamp(0, 1)


def evaluate(model, knn_model, pixels, labels, mean, std, epsilons, batch_size, knn_bins):
    effective_epsilons = [
        math.floor(min(epsilon, 1.0) * 255) / 255 for epsilon in epsilons
    ]
    cnn_predictions = [[] for _ in epsilons]
    knn_predictions = [[] for _ in epsilons]
    cnn_attack_successes = [0 for _ in epsilons]
    knn_attack_successes = [0 for _ in epsilons]
    cnn_clean_correct_count = 0
    knn_clean_correct_count = 0

    model.eval()
    for pixel_batch, label_batch in zip(
        pixels.split(batch_size), labels.split(batch_size), strict=True
    ):
        original_pixels = pixel_batch.detach().cpu().numpy()
        clean_knn_features = extract_features_from_images(original_pixels)[knn_bins]
        clean_knn_prediction = torch.as_tensor(
            knn_model.predict(clean_knn_features), device=label_batch.device
        )
        images = raw_inputs(pixel_batch, training=False).detach().requires_grad_(True)
        resized = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
        normalized = (resized - mean) / std
        logits = model(normalized)
        loss = F.cross_entropy(logits, label_batch)
        data_grad = torch.autograd.grad(loss, images)[0]
        clean_cnn_prediction = logits.detach().argmax(dim=1)
        clean_cnn_correct = clean_cnn_prediction == label_batch
        clean_knn_correct = clean_knn_prediction == label_batch
        cnn_clean_correct_count += int(clean_cnn_correct.sum().item())
        knn_clean_correct_count += int(clean_knn_correct.sum().item())

        for index, effective_epsilon in enumerate(effective_epsilons):
            if effective_epsilon == 0:
                cnn_prediction = clean_cnn_prediction
                knn_prediction = clean_knn_prediction
            else:
                perturbed = fgsm_attack(
                    images.detach(), effective_epsilon, data_grad.detach()
                )
                adversarial_uint8 = perturbed.mul(255).round().to(torch.uint8)
                perturbed = adversarial_uint8.float().div_(255)
                resized_perturbed = F.interpolate(
                    perturbed, size=(224, 224), mode="bilinear", align_corners=False
                )
                with torch.no_grad():
                    cnn_prediction = model((resized_perturbed - mean) / std).argmax(dim=1)
                adversarial_pixels = adversarial_uint8.permute(0, 2, 3, 1).cpu().numpy()
                adversarial_features = extract_features_from_images(adversarial_pixels)[knn_bins]
                knn_prediction = torch.as_tensor(
                    knn_model.predict(adversarial_features), device=label_batch.device
                )
            cnn_predictions[index].append(cnn_prediction.detach())
            knn_predictions[index].append(knn_prediction.detach())
            cnn_attack_successes[index] += int(
                (clean_cnn_correct & (cnn_prediction != label_batch)).sum().item()
            )
            knn_attack_successes[index] += int(
                (clean_knn_correct & (knn_prediction != label_batch)).sum().item()
            )

    results = []
    for epsilon, effective_epsilon, cnn_batches, knn_batches, cnn_successes, knn_successes in zip(
        epsilons,
        effective_epsilons,
        cnn_predictions,
        knn_predictions,
        cnn_attack_successes,
        knn_attack_successes,
        strict=True,
    ):
        cnn_prediction = torch.cat(cnn_batches)
        knn_prediction = torch.cat(knn_batches)
        result = {
            "epsilon": epsilon,
            "effective_epsilon": effective_epsilon,
            "resnet18": {
                **compute_metrics(labels, cnn_prediction),
                "clean_correct_images": cnn_clean_correct_count,
                "attack_successes": cnn_successes,
                "attack_success_rate_on_clean_correct": (
                    cnn_successes / cnn_clean_correct_count
                    if cnn_clean_correct_count else None
                ),
            },
            "knn": {
                **compute_metrics(labels, knn_prediction),
                "clean_correct_images": knn_clean_correct_count,
                "attack_successes": knn_successes,
                "attack_success_rate_on_clean_correct": (
                    knn_successes / knn_clean_correct_count
                    if knn_clean_correct_count else None
                ),
            },
        }
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/cnn-fgsm/fgsm_metrics.json"))
    parser.add_argument("--fold", type=int, choices=range(3), default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0, 0.01, 0.03, 0.05, 0.1])
    parser.add_argument("--knn-bins", type=int, choices=BINS, default=16)
    parser.add_argument("--knn-k", type=int, choices=NEIGHBORS, default=3)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if (not args.epsilons or
            any(not math.isfinite(epsilon) or epsilon < 0 for epsilon in args.epsilons) or
            len(set(args.epsilons)) != len(args.epsilons)):
        parser.error("Epsilons must be unique, finite, non-negative values")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    train_rows, validation_rows = development_rows(args.manifest, args.fold)
    knn_training_rows = [
        (Path(row["path"]), CLASSES.index(row["label"]), int(row["fold"]))
        for row in train_rows
    ]
    knn_train_labels = np.asarray([label for _, label, _ in knn_training_rows], dtype=np.int64)
    knn_features = extract_features(args.data_root, knn_training_rows)[args.knn_bins]
    knn_model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=args.knn_k, metric="euclidean", algorithm="brute"
        ),
    )
    with threadpool_limits(limits=2):
        knn_model.fit(knn_features, knn_train_labels)

    pixels, labels = load_subset(validation_rows, args.data_root, device)
    weights = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if not isinstance(weights, dict) or "model" not in weights:
        raise ValueError("Checkpoint must contain the cnn_pilot model payload")
    if weights.get("classes") != CLASSES:
        raise ValueError("Checkpoint class order does not match the project class order")

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model = model.to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(weights["model"])
    normalization = ResNet18_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor(normalization.mean, device=device).reshape(1, 3, 1, 1)
    std = torch.tensor(normalization.std, device=device).reshape(1, 3, 1, 1)

    print(f"Evaluating {len(validation_rows)} images from development fold {args.fold} "
          f"on {device}; k-NN trained on {len(train_rows)} images.", flush=True)
    with threadpool_limits(limits=2):
        results = evaluate(
            model, knn_model, pixels, labels, mean, std, args.epsilons, args.batch_size,
            args.knn_bins,
        )
    report = {
        "evaluation_set": "development validation fold",
        "metric_interpretation": (
            "FGSM robustness estimates on a development fold; the reserved test split "
            "was not loaded."
        ),
        "validation_fold": args.fold,
        "n_images": len(validation_rows),
        "class_order": CLASSES,
        "checkpoint": str(args.checkpoint),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "attack": (
            "Untargeted FGSM generated against ResNet-18; both ResNet-18 and k-NN "
            "are evaluated on each same perturbed patch."
        ),
        "epsilon_unit": "per-channel RGB intensity in [0, 1] on the source 64x64 patches",
        "epsilon_quantization": (
            "Rounded down to whole uint8 pixel steps; effective_epsilon records the "
            "actual step and never exceeds epsilon."
        ),
        "preprocessing": "Direct bilinear resize to 224x224, then ImageNet normalization",
        "knn": {
            "training_folds": [fold for fold in range(3) if fold != args.fold],
            "training_images": len(train_rows),
            "bins_per_channel": args.knn_bins,
            "k": args.knn_k,
            "distance": "euclidean",
            "adversarial_input": (
                "The same uint8 RGB FGSM patch is passed to ResNet-18 and the existing "
                "histogram and Sobel feature extractor."
            ),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
