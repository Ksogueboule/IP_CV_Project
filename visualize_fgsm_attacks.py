"""Run FGSM at multiple strengths and plot predictions for sampled images."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from baseline import extract_features, extract_features_from_images
from cnn_pilot import CLASSES, development_rows
from dev_stress import select_sample
from visualize_perturbations import (
    DISPLAY_NAMES,
    fgsm_examples,
    load_model,
    predict_cnn,
    predict_knn,
)


def display_name(class_index):
    class_name = CLASSES[class_index]
    return DISPLAY_NAMES.get(class_name, class_name)


def prediction_text(model_name, prediction, true_label):
    status = "correct" if prediction == true_label else "wrong"
    return f"{model_name} -> {display_name(prediction)} ({status})"


def make_plots(
    data_root,
    manifest,
    checkpoint,
    output,
    fold,
    seed,
    images_per_class,
    epsilons,
    device,
):
    training_rows, validation_rows = development_rows(manifest, fold)
    sample_rows = [
        (Path(row["path"]), CLASSES.index(row["label"]), int(row["fold"]))
        for row in validation_rows
    ]
    samples = select_sample(
        sample_rows, fold, seed=seed, per_class=images_per_class
    )
    if not samples:
        raise ValueError(f"No development validation images found for fold {fold}")

    training_features_rows = [
        (Path(row["path"]), CLASSES.index(row["label"]), int(row["fold"]))
        for row in training_rows
    ]
    training_labels = np.asarray(
        [label for _, label, _ in training_features_rows], dtype=np.int64
    )
    training_features = extract_features(data_root, training_features_rows)[16]
    knn_model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=3, metric="euclidean", algorithm="brute"),
    )
    with threadpool_limits(limits=2):
        knn_model.fit(training_features, training_labels)

    model, mean, std = load_model(checkpoint, device)
    examples = []
    for path, label, _ in samples:
        with Image.open(data_root / path) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
        adversarial = fgsm_examples(
            pixels, label, model, mean, std, epsilons, device
        )
        examples.append((path, label, pixels, adversarial))

    columns = ["Clean"] + [
        f"FGSM\nrequested ε = {epsilon:g}\neffective ε = {min(math.floor(min(epsilon, 1.0) * 255) / 255, 1.0):.4f}"
        for epsilon in epsilons
    ]
    figure, axes = plt.subplots(
        len(examples),
        len(columns),
        figsize=(2.6 * len(columns), 2.25 * len(examples)),
        squeeze=False,
        constrained_layout=True,
    )
    figure.suptitle(
        "FGSM examples at increasing perturbation strengths\n"
        "Predictions are from k-NN and ResNet-18; [correct/wrong] compares to truth",
        fontsize=15,
    )

    delta_figure, delta_axes = plt.subplots(
        len(examples),
        len(epsilons),
        figsize=(2.25 * len(epsilons), 2.1 * len(examples)),
        squeeze=False,
        constrained_layout=True,
    )
    delta_figure.suptitle(
        "FGSM perturbations amplified 4x (gray indicates unchanged pixels)",
        fontsize=15,
    )

    records = []
    for row_index, (path, label, clean, adversarial) in enumerate(examples):
        images = [(clean, 0.0)] + adversarial
        row_title = f"{CLASSES[label]}: {path.name}"
        axes[row_index, 0].set_ylabel(row_title, fontsize=8)
        delta_axes[row_index, 0].set_ylabel(row_title, fontsize=8)

        for column_index, (pixels, effective_epsilon) in enumerate(images):
            knn_prediction = predict_knn(pixels, knn_model)
            cnn_prediction = predict_cnn(pixels, model, mean, std, device)
            axis = axes[row_index, column_index]
            axis.imshow(pixels, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel(
                f"{prediction_text('k-NN', knn_prediction, label)}\n"
                f"{prediction_text('ResNet', cnn_prediction, label)}",
                fontsize=7,
            )
            if row_index == 0:
                axis.set_title(columns[column_index], fontsize=9)

            requested_epsilon = (
                0.0 if column_index == 0 else epsilons[column_index - 1]
            )
            records.append({
                "path": path.as_posix(),
                "true_label": CLASSES[label],
                "requested_epsilon": requested_epsilon,
                "effective_epsilon": effective_epsilon,
                "knn_prediction": CLASSES[knn_prediction],
                "knn_correct": knn_prediction == label,
                "resnet18_prediction": CLASSES[cnn_prediction],
                "resnet18_correct": cnn_prediction == label,
            })

            if column_index > 0:
                delta = np.clip(
                    0.5
                    + (pixels.astype(np.float32) - clean.astype(np.float32)) * 4 / 255,
                    0,
                    1,
                )
                delta_axis = delta_axes[row_index, column_index - 1]
                delta_axis.imshow(delta, interpolation="nearest")
                delta_axis.set_xticks([])
                delta_axis.set_yticks([])
                if row_index == 0:
                    delta_axis.set_title(columns[column_index], fontsize=8)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    delta_output = output.with_name(f"{output.stem}_deltas{output.suffix}")
    delta_figure.savefig(delta_output, dpi=200, bbox_inches="tight")
    plt.close(delta_figure)

    csv_output = output.with_suffix(".csv")
    with csv_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved attack examples to {output}")
    print(f"Saved amplified perturbation plots to {delta_output}")
    print(f"Saved predictions to {csv_output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifest/manifest.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data/EuroSAT_RGB"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/cnn-cv/fold-0/layer4_best.pt"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/fgsm_examples_by_epsilon.png")
    )
    parser.add_argument("--fold", type=int, choices=range(3), default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--images-per-class", type=int, default=2)
    parser.add_argument(
        "--epsilons", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2]
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.images_per_class < 1:
        parser.error("Images per class must be positive")
    if (
        not args.epsilons
        or any(not math.isfinite(value) or value < 0 for value in args.epsilons)
        or len(set(args.epsilons)) != len(args.epsilons)
    ):
        parser.error("Epsilons must be unique, finite, non-negative values")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    make_plots(
        args.data_root,
        args.manifest,
        args.checkpoint,
        args.output,
        args.fold,
        args.seed,
        args.images_per_class,
        args.epsilons,
        device,
    )


if __name__ == "__main__":
    main()
