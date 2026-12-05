"""Fit the frozen PF4 protocol on development data and score the held-out test once.

All model choices are constants below. This script never selects checkpoints using
test scores. Existing test-exposure markers prevent accidental retraining/rescoring.
"""

import argparse
import csv
import hashlib
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import joblib
import scipy
import sklearn
import torch
import torchvision
from scipy.ndimage import gaussian_filter
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from baseline import extract_features_from_images
from cnn_pilot import CLASSES, inputs, load_subset


SEED = 42
BATCH_SIZE = 32
BINS = 16
K = 3


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_partitions(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    development = [row for row in rows if row["split"] == "development"]
    test = [row for row in rows if row["split"] == "test"]
    if len(development) != 9775 or len(test) != 1725 or len(rows) != 11500:
        raise ValueError("Expected the existing 9,775/1,725 manifest; do not regenerate splits")
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Repeated image path")
    if {row["group_id"] for row in development} & {row["group_id"] for row in test}:
        raise ValueError("Exact image group crosses development and test")
    for subset in (development, test):
        if {row["label"] for row in subset} != set(CLASSES):
            raise ValueError("All four classes must appear in each partition")
    return development, test


def scores(actual, predictions):
    actual, predictions = np.asarray(actual), np.asarray(predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predictions, labels=np.arange(4), zero_division=0
    )
    return {
        "n_images": len(actual),
        "accuracy": float(accuracy_score(actual, predictions)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(actual, predictions, labels=np.arange(4)).tolist(),
    }


def write_predictions(path, rows, knn_predictions, cnn_predictions):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "true_label", "knn_prediction", "resnet18_prediction"))
        writer.writerows((row["path"], row["label"], CLASSES[int(knn)], CLASSES[int(cnn)])
                         for row, knn, cnn in zip(rows, knn_predictions, cnn_predictions, strict=True))


def train_fixed(model, pixels, labels, mean, std, device, output):
    training = []
    for phase in ("head", "layer4"):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.fc.parameters():
            parameter.requires_grad_(True)
        groups = [{"params": model.fc.parameters(), "lr": 0.001 if phase == "head" else 0.0001}]
        if phase == "layer4":
            for parameter in model.layer4.parameters():
                parameter.requires_grad_(True)
            groups.append({"params": model.layer4.parameters(), "lr": 0.0001})
        optimizer = torch.optim.Adam(groups, weight_decay=0.0001)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        model.eval()
        model.fc.train()
        if phase == "layer4":
            model.layer4.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        loss_total = 0.0
        for indices in torch.randperm(len(labels), device=device).split(BATCH_SIZE):
            batch = inputs(pixels[indices], mean, std, training=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(batch), labels[indices])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += float(loss.detach().item()) * len(indices)
        if device.type == "cuda":
            torch.cuda.synchronize()
        training.append({"phase": phase, "epoch": 1,
                         "train_cross_entropy": loss_total / len(labels),
                         "seconds": time.perf_counter() - started,
                         "checkpoint_selection": "Fixed final epoch; no validation/test selection"})
        save_json(output / "training.json", training)
        torch.save({"model": model.state_dict(), "classes": CLASSES, "phase": phase,
                    "epoch": 1, "training_split": "all development", "seed": SEED},
                   output / f"{phase}_final.pt")
        print(f"Fixed {phase} epoch complete: loss={training[-1]['train_cross_entropy']:.5f}", flush=True)
    model.eval()
    return training


def cnn_predict(model, pixels_cpu, mean, std, device, batch_size=BATCH_SIZE):
    predictions = []
    with torch.inference_mode():
        for part in torch.as_tensor(pixels_cpu).split(batch_size):
            batch = inputs(part.to(device), mean, std, training=False)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                predictions.extend(model(batch).argmax(dim=1).cpu().tolist())
    return np.asarray(predictions, dtype=np.int64)


def stress_evaluate(knn, model, test_pixels, test_rows, mean, std, device, output):
    rng = np.random.default_rng(SEED)
    indices = []
    for label in CLASSES:
        candidates = [i for i, row in enumerate(test_rows) if row["label"] == label]
        indices.extend(sorted(rng.choice(candidates, size=50, replace=False).tolist()))
    selected = test_pixels[indices]
    selected_rows = [test_rows[i] for i in indices]
    labels = np.asarray([CLASSES.index(row["label"]) for row in selected_rows])
    variants = [("clean", selected)]
    for amount in (0.7, 1.3):
        variants.append((f"brightness_{amount}",
                         np.clip(np.rint(selected.astype(np.float32) * amount), 0, 255).astype(np.uint8)))
    for sigma in (1, 2):
        blurred = gaussian_filter(selected.astype(np.float32), sigma=(0, sigma, sigma, 0), mode="reflect")
        variants.append((f"gaussian_blur_sigma_{sigma}",
                         np.clip(np.rint(blurred), 0, 255).astype(np.uint8)))
    result = {"partition": "reserved test", "sample_seed": SEED, "per_class": 50,
              "sample_paths": [row["path"] for row in selected_rows], "conditions": {}}
    for name, pixels in variants:
        knn_predictions = knn.predict(extract_features_from_images(pixels)[BINS])
        cnn_predictions = cnn_predict(model, pixels, mean, std, device)
        result["conditions"][name] = {
            "knn": scores(labels, knn_predictions), "resnet18": scores(labels, cnn_predictions)
        }
        write_predictions(output / f"stress_{name}_predictions.csv", selected_rows, knn_predictions, cnn_predictions)
        save_json(output / "stress_metrics.json", result)
        print(f"Paired stress {name}: kNN={result['conditions'][name]['knn']['accuracy']:.4f}, "
              f"CNN={result['conditions'][name]['resnet18']['accuracy']:.4f}", flush=True)
    return indices, result


def latency_evaluate(knn, model, pixels, mean, std, device, output):
    # Each call starts from a decoded uint8 RGB patch in host RAM. The CNN path
    # includes host->device transfer, resize, normalization, forward and result sync.
    # The stress cohort is class-ordered, with 50 images per class.
    pixels = np.concatenate([pixels[start:start + 25] for start in range(0, 200, 50)])
    def predict_knn(patch):
        return int(knn.predict(extract_features_from_images(patch[np.newaxis])[BINS])[0])

    def predict_cnn(patch):
        return int(cnn_predict(model, patch[np.newaxis], mean, std, device, 1)[0])

    timings = {"knn": [], "resnet18": []}
    for name, predict in (("knn", predict_knn), ("resnet18", predict_cnn)):
        for patch in pixels[:10]:
            predict(patch)
        for patch in pixels[:100]:
            started = time.perf_counter_ns()
            predict(patch)
            timings[name].append((time.perf_counter_ns() - started) / 1e6)
    report = {
        "batch_size": 1, "warmup_images": 10, "measured_images_per_model": 100,
        "measured_images_per_class": 25,
        "input": "Same decoded 64x64 uint8 test patches in CPU RAM; no disk IO",
        "included_knn": "Histogram/Sobel features, scaler, nearest-neighbor prediction",
        "included_resnet18": "Host-to-device copy, resize, normalization, model, synchronized prediction return",
        "hardware_note": "kNN runs on CPU (2 native threads); CNN runs on selected CUDA GPU or CPU",
        "models": {
            name: {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values)),
                   "p95_ms": float(np.percentile(values, 95)), "min_ms": float(np.min(values)),
                   "serial_batch1_images_per_second": float(1000 / np.mean(values))}
            for name, values in timings.items()
        },
    }
    with (output / "latency_samples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_index", "knn_ms", "resnet18_ms"))
        writer.writerows((i, timings["knn"][i], timings["resnet18"][i]) for i in range(100))
    save_json(output / "latency_metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("artifacts/final"), type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "TEST_EXPOSURE_STARTED.json"
    if marker.exists():
        raise RuntimeError("Test already exposed: preserve frozen checkpoints and existing results; do not retrain")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")
    device = torch.device(args.device)
    development_rows, test_rows = read_partitions(args.manifest)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    weights = ResNet18_Weights.IMAGENET1K_V1
    protocol = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Fixed before any held-out pixel loading or scoring; one final fit, no test tuning",
        "seed": SEED, "development_images": 9775, "reserved_test_images": 1725,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "class_order": CLASSES,
        "knn": {"bins_per_channel": BINS, "k": K, "distance": "euclidean",
                "scaler_fit": "all development only"},
        "resnet18": {"weights": weights.name, "head_epochs": 1, "layer4_epochs": 1,
                     "head_lr": 0.001, "finetune_lr": 0.0001, "weight_decay": 0.0001,
                     "optimizer": "Adam", "batch_size": BATCH_SIZE,
                     "resize": "bilinear 224x224 whole patch, align_corners=False",
                     "normalization": "ImageNet mean/std", "augmentation": "independent H/V flips, p=0.5",
                     "checkpoint_selection": "fixed final epoch, never test-based",
                     "mixed_precision": device.type == "cuda"},
        "stress": {"partition": "test", "sample_seed": SEED, "images_per_class": 50,
                   "brightness": [0.7, 1.3], "gaussian_sigma_original_pixels": [1, 2],
                   "rounding": "round then clip uint8", "no_model_changes_after_test": True},
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                     "torch_threads": torch.get_num_threads(), "sklearn_native_threads": 2,
                     "python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                     "deterministic_algorithms_enforced": False},
        "limitations": ["No verified geographic separation or near-duplicate screening",
                        "Single fixed seed; no confidence intervals or repeated training",
                        "Stress analysis uses 200 paired test images, not the full test set"],
    }
    save_json(output / "frozen_protocol.json", protocol)
    print("Frozen protocol saved before loading holdout pixels.", flush=True)
    train_pixels, train_labels = load_subset(development_rows, args.data_root, device)
    train_numpy = train_pixels.cpu().numpy()
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K, metric="euclidean", algorithm="brute"))
    with threadpool_limits(limits=2):
        knn.fit(extract_features_from_images(train_numpy)[BINS], train_labels.cpu().numpy())
    joblib.dump(knn, output / "knn_final.joblib")
    normalization = weights.transforms()
    mean = torch.tensor(normalization.mean, device=device).reshape(1, 3, 1, 1)
    std = torch.tensor(normalization.std, device=device).reshape(1, 3, 1, 1)
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model = model.to(device=device, memory_format=torch.channels_last)
    training = train_fixed(model, train_pixels, train_labels, mean, std, device, output)
    model_hashes = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in ("layer4_final.pt", "knn_final.joblib")
    }
    save_json(marker, {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                       "frozen_model_sha256": model_hashes,
                       "rule": "No further training or model selection after this marker"})
    test_pixels_tensor, test_labels_tensor = load_subset(test_rows, args.data_root, torch.device("cpu"))
    test_pixels, test_labels = test_pixels_tensor.numpy(), test_labels_tensor.numpy()
    with threadpool_limits(limits=2):
        knn_predictions = knn.predict(extract_features_from_images(test_pixels)[BINS])
        cnn_predictions = cnn_predict(model, test_pixels, mean, std, device)
        result = {"protocol": protocol, "training": training, "frozen_model_sha256": model_hashes,
                  "evaluation_set": "reserved final test", "class_order": CLASSES,
                  "confusion_matrix_axes": {"rows": "true labels", "columns": "predicted labels"},
                  "knn": scores(test_labels, knn_predictions),
                  "resnet18": scores(test_labels, cnn_predictions)}
        save_json(output / "final_test_metrics.json", result)
        write_predictions(output / "final_test_predictions.csv", test_rows, knn_predictions, cnn_predictions)
        print(f"HELD-OUT RESULTS: kNN accuracy={result['knn']['accuracy']:.6f}, F1={result['knn']['macro_f1']:.6f}; "
              f"ResNet accuracy={result['resnet18']['accuracy']:.6f}, F1={result['resnet18']['macro_f1']:.6f}", flush=True)
        indices, _ = stress_evaluate(knn, model, test_pixels, test_rows, mean, std, device, output)
        latency = latency_evaluate(knn, model, test_pixels[indices], mean, std, device, output)
        print(f"Latency medians: {latency['models']}", flush=True)
    save_json(output / "COMPLETE.json", {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                       "model_changes_after_test_scoring": False})


if __name__ == "__main__":
    main()
