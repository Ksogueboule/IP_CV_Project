"""Plot examples of the project's image perturbations."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from baseline import extract_features, extract_features_from_images
from cnn_pilot import CLASSES, development_rows
from dev_stress import select_sample


DISPLAY_NAMES = {
    "HerbaceousVegetation": "Herbaceous",
    "SeaLake": "Sea/Lake",
}


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Checkpoint must contain the cnn_pilot model payload")
    if checkpoint.get("classes") != CLASSES:
        raise ValueError("Checkpoint class order does not match the project class order")

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model = model.to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    normalization = ResNet18_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor(normalization.mean, device=device).reshape(1, 3, 1, 1)
    std = torch.tensor(normalization.std, device=device).reshape(1, 3, 1, 1)
    return model, mean, std


def predict_cnn(pixels, model, mean, std, device):
    image = torch.as_tensor(pixels.copy(), device=device).permute(2, 0, 1)
    image = image.unsqueeze(0).float().div_(255)
    resized = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        return int(model((resized - mean) / std).argmax(dim=1).item())


def predict_knn(pixels, classifier):
    features = extract_features_from_images(pixels[np.newaxis, ...])[16]
    return int(classifier.predict(features)[0])


def fgsm_examples(pixels, label, model, mean, std, epsilons, device):
    image = torch.as_tensor(pixels.copy(), device=device).permute(2, 0, 1)
    image = image.unsqueeze(0).float().div_(255).detach().requires_grad_(True)
    resized = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
    logits = model((resized - mean) / std)
    target = torch.tensor([label], device=device)
    gradient = torch.autograd.grad(F.cross_entropy(logits, target), image)[0]
    results = []
    for epsilon in epsilons:
        effective_epsilon = math.floor(min(epsilon, 1.0) * 255) / 255
        adversarial = (image.detach() + effective_epsilon * gradient.sign()).clamp(0, 1)
        adversarial = adversarial.mul(255).round().to(torch.uint8)
        results.append(
            (adversarial[0].permute(1, 2, 0).cpu().numpy(), effective_epsilon)
        )
    return results


def fgsm_example(pixels, label, model, mean, std, epsilon, device):
    return fgsm_examples(pixels, label, model, mean, std, (epsilon,), device)[0]


def make_figure(data_root, manifest, checkpoint, output, fold, seed, epsilon, device):
    training_rows, validation_rows = development_rows(manifest, fold)
    rows = [
        (Path(row["path"]), CLASSES.index(row["label"]), int(row["fold"]))
        for row in validation_rows
    ]
    sample = select_sample(rows, fold, seed=seed, per_class=50)
    examples = []
    for label, class_name in enumerate(CLASSES):
        row = next(item for item in sample if item[1] == label)
        with Image.open(data_root / row[0]) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
        examples.append((class_name, label, pixels))

    knn_training_rows = [
        (Path(row["path"]), CLASSES.index(row["label"]), int(row["fold"]))
        for row in training_rows
    ]
    knn_labels = np.asarray([label for _, label, _ in knn_training_rows], dtype=np.int64)
    knn_features = extract_features(data_root, knn_training_rows)[16]
    knn_model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=3, metric="euclidean", algorithm="brute"),
    )
    knn_model.fit(knn_features, knn_labels)

    model, mean, std = load_model(checkpoint, device)
    columns = (
        "Clean",
        "Brightness x0.7",
        "Brightness x1.3",
        "Gaussian blur\nsigma = 1 px",
        "Gaussian blur\nsigma = 2 px",
        f"FGSM\nε = {epsilon:g}",
        "FGSM difference x4\n(gray = unchanged)",
    )
    figure, axes = plt.subplots(
        len(examples), len(columns), figsize=(17, 10), constrained_layout=True
    )
    figure.suptitle(
        "EuroSAT perturbation examples (development fold)\n"
        "Labels below each image show k-NN and ResNet-18 predictions",
        fontsize=15,
    )

    for row_index, (class_name, label, clean) in enumerate(examples):
        clean_float = clean.astype(np.float32)
        brightness_dark = np.clip(np.rint(clean_float * 0.7), 0, 255).astype(np.uint8)
        brightness_bright = np.clip(np.rint(clean_float * 1.3), 0, 255).astype(np.uint8)
        blur_1 = np.clip(
            np.rint(gaussian_filter(clean_float, sigma=(1, 1, 0), mode="reflect")),
            0,
            255,
        ).astype(np.uint8)
        blur_2 = np.clip(
            np.rint(gaussian_filter(clean_float, sigma=(2, 2, 0), mode="reflect")),
            0,
            255,
        ).astype(np.uint8)
        adversarial, effective_epsilon = fgsm_example(
            clean, label, model, mean, std, epsilon, device
        )
        amplified_delta = np.clip(
            0.5 + (adversarial.astype(np.float32) - clean_float) * 4 / 255,
            0,
            1,
        )
        class_images = (
            clean,
            brightness_dark,
            brightness_bright,
            blur_1,
            blur_2,
            adversarial,
        )
        predictions = [
            (predict_knn(pixels, knn_model), predict_cnn(pixels, model, mean, std, device))
            for pixels in class_images
        ]
        images = (
            *class_images,
            amplified_delta,
        )
        for column_index, pixels in enumerate(images):
            axis = axes[row_index, column_index]
            axis.imshow(pixels, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if column_index < len(predictions):
                knn_prediction, cnn_prediction = predictions[column_index]
                knn_name = DISPLAY_NAMES.get(CLASSES[knn_prediction], CLASSES[knn_prediction])
                cnn_name = DISPLAY_NAMES.get(CLASSES[cnn_prediction], CLASSES[cnn_prediction])
                axis.set_xlabel(
                    f"k-NN -> {knn_name} "
                    f"({'correct' if knn_prediction == label else 'wrong'})\n"
                    f"ResNet -> {cnn_name} "
                    f"({'correct' if cnn_prediction == label else 'wrong'})",
                    fontsize=7,
                )
            if row_index == 0:
                axis.set_title(columns[column_index], fontsize=10)
            if column_index == 0:
                axis.set_ylabel(class_name, fontsize=10)

    axes[0, 5].set_title(
        f"FGSM\nrequested ε = {epsilon:g}\neffective ε = {effective_epsilon:.4f}",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved perturbation figure to {output}")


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
        "--output", type=Path, default=Path("artifacts/perturbation_examples.png")
    )
    parser.add_argument("--fold", type=int, choices=range(3), default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epsilon", type=float, default=0.03)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not math.isfinite(args.epsilon) or args.epsilon < 0:
        parser.error("Epsilon must be a finite, non-negative value")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    make_figure(
        args.data_root,
        args.manifest,
        args.checkpoint,
        args.output,
        args.fold,
        args.seed,
        args.epsilon,
        device,
    )


if __name__ == "__main__":
    main()
