"""Compare fixed preprocessing variants on the existing kNN development folds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from baseline import CLASSES, FOLDS, NEIGHBORS, development_rows, extract_features_from_images, metrics


BINS = 16
K = 3
BATCH_SIZE = 256
VARIANTS = (
    ("unmodified", None, None),
    ("gamma_0.8", "gamma", 0.8),
    ("gamma_1.2", "gamma", 1.2),
    ("gaussian_0.5", "gaussian", 0.5),
)


def extract_variants(data_root, rows):
    features = {
        name: np.empty((len(rows), 3 * BINS + 2), dtype=np.float32)
        for name, _, _ in VARIANTS
    }
    gamma_inputs = np.arange(256, dtype=np.float64) / 255.0
    gamma_tables = {
        amount: np.rint(255 * gamma_inputs**amount).astype(np.uint8)
        for _, operation, amount in VARIANTS
        if operation == "gamma"
    }
    for start in range(0, len(rows), BATCH_SIZE):
        section = slice(start, start + BATCH_SIZE)
        pixels = np.empty((len(rows[section]), 64, 64, 3), dtype=np.uint8)
        for i, (path, _, _) in enumerate(rows[section]):
            with Image.open(data_root / path) as image:
                if image.size != (64, 64) or image.mode != "RGB":
                    raise ValueError(f"Expected a 64x64 RGB patch at {path}.")
                pixels[i] = np.asarray(image)
        for name, operation, amount in VARIANTS:
            altered = pixels
            if operation == "gamma":
                altered = gamma_tables[amount][pixels]
            elif operation == "gaussian":
                blurred = gaussian_filter(
                    pixels.astype(np.float32), sigma=(0, amount, amount, 0), mode="reflect"
                )
                altered = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
            features[name][section] = extract_features_from_images(altered)[BINS]
    return features


def predict_development(features, labels, folds):
    predictions = np.empty_like(labels)
    with threadpool_limits(limits=2):
        for fold in FOLDS:
            validation = folds == fold
            training = ~validation
            scaler = StandardScaler()
            train_features = scaler.fit_transform(features[training])
            classifier = KNeighborsClassifier(
                n_neighbors=max(NEIGHBORS), metric="euclidean", algorithm="brute"
            )
            classifier.fit(train_features, labels[training])
            # Match baseline.py's neighbor ordering and tie-breaking for k=3.
            neighbors = classifier.kneighbors(
                scaler.transform(features[validation]), return_distance=False
            )
            votes = labels[training][neighbors[:, :K]]
            predictions[validation] = (votes[:, :, None] == np.arange(len(CLASSES))).sum(
                axis=1
            ).argmax(axis=1)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/preprocessing"))
    args = parser.parse_args()

    rows = development_rows(args.manifest)
    labels = np.asarray([label for _, label, _ in rows], dtype=np.int64)
    folds = np.asarray([fold for _, _, fold in rows], dtype=np.int64)
    print(f"Extracting four feature sets from {len(rows):,} development patches.", flush=True)
    features = extract_variants(args.data_root, rows)
    results = {}
    predictions = {}
    for name, _, _ in VARIANTS:
        predicted = predict_development(features[name], labels, folds)
        predictions[name] = predicted
        results[name] = {
            "pooled": metrics(labels, predicted),
            "by_fold": [
                {"fold": fold, **metrics(labels[folds == fold], predicted[folds == fold])}
                for fold in FOLDS
            ],
        }
        summary = results[name]["pooled"]
        print(
            f"{name}: accuracy={summary['accuracy']:.4%}, macro-F1={summary['macro_f1']:.5f}",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "evaluation_set": "development",
        "protocol": (
            "Preprocess both training and validation at 64x64 for each variant. "
            "Fit the scaler and kNN on each training fold only, then pool validation predictions. "
            "No holdout patches were loaded. This comparison did not change the frozen test model."
        ),
        "config": {"bins_per_channel": BINS, "k": K, "distance": "euclidean"},
        "class_order": CLASSES,
        "results": results,
    }
    (args.output_dir / "ablation_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "ablation_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.writer(destination)
        writer.writerow(("path", "fold", "true_label", *predictions))
        for i, (path, label, fold) in enumerate(rows):
            writer.writerow(
                (path.as_posix(), fold, CLASSES[label], *(CLASSES[p[i]] for p in predictions.values()))
            )


if __name__ == "__main__":
    main()
