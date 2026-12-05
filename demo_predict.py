"""Run inference with the frozen final kNN and ResNet-18 models; never retrain.

Example from the repository root:
  python demo_predict.py --image data/EuroSAT_RGB/River/River_1313.jpg --label River
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from baseline import extract_features_from_images
from cnn_pilot import CLASSES, inputs


CONDITIONS = ("clean", "brightness-0.7", "blur-sigma-2")
EXAMPLES = (
    ("River/River_1313.jpg", "River", CONDITIONS),
    ("Forest/Forest_1.jpg", "Forest", ("clean",)),
    ("SeaLake/SeaLake_1.jpg", "SeaLake", ("clean",)),
)


def altered_image(pixels, condition):
    """Use exactly the final evaluator's original-resolution corruptions."""
    if condition == "clean":
        return pixels.copy()
    if condition == "brightness-0.7":
        altered = pixels.astype(np.float32) * 0.7
    elif condition == "blur-sigma-2":
        altered = gaussian_filter(pixels.astype(np.float32), sigma=(2, 2, 0), mode="reflect")
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return np.clip(np.rint(altered), 0, 255).astype(np.uint8)


def verify_saved_models(model_dir):
    marker = model_dir / "TEST_EXPOSURE_STARTED.json"
    if not marker.is_file():
        return "not available in this model directory"
    hashes = json.loads(marker.read_text(encoding="utf-8"))["frozen_model_sha256"]
    for name in ("knn_final.joblib", "layer4_final.pt"):
        actual = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
        if actual != hashes[name]:
            raise ValueError(f"Frozen-model checksum mismatch: {name}")
    return "verified against the pre-test frozen-model record"


def load_models(model_dir, device):
    verification = verify_saved_models(model_dir)
    knn = joblib.load(model_dir / "knn_final.joblib")
    checkpoint = torch.load(model_dir / "layer4_final.pt", map_location=device, weights_only=True)
    if tuple(checkpoint.get("classes", ())) != CLASSES or checkpoint.get("phase") != "layer4":
        raise ValueError("Expected the project's four-class final layer4 checkpoint")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(checkpoint["model"])
    model = model.to(device=device, memory_format=torch.channels_last).eval()
    model.requires_grad_(False)
    normalization = ResNet18_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor(normalization.mean, device=device).reshape(1, 3, 1, 1)
    std = torch.tensor(normalization.std, device=device).reshape(1, 3, 1, 1)
    return knn, model, mean, std, verification


def predict(pixels, knn, model, mean, std, device):
    knn_prediction = int(knn.predict(extract_features_from_images(pixels[np.newaxis])[16])[0])
    with torch.inference_mode():
        batch = inputs(torch.from_numpy(pixels[np.newaxis]).to(device), mean, std, training=False)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            cnn_prediction = int(model(batch).argmax(dim=1).item())
    return CLASSES[knn_prediction], CLASSES[cnn_prediction]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--image", type=Path, nargs="+", help="One or more decoded 64x64 RGB image files")
    selection.add_argument("--examples", action="store_true", help="Rehearsed River perturbations plus clean Forest and SeaLake examples")
    parser.add_argument("--data-root", type=Path, help="Folder containing the three sample class folders; defaults to the prepared local demo inputs if present")
    parser.add_argument("--label", choices=CLASSES, help="Optional known true label, for a single input image")
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "artifacts/final")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-json", type=Path, help="Optional demo-only prediction record")
    args = parser.parse_args()
    if args.label and (args.examples or len(args.image) != 1):
        parser.error("--label applies to one image; run separate commands for different known labels")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.examples:
        project = Path(__file__).resolve().parent
        candidates = [args.data_root] if args.data_root else [
            project / "artifacts/demo/inputs",
            project / "data/EuroSAT_RGB",
            project.parent / "IP_CV_Project/data/EuroSAT_RGB",
        ]
        data_root = next(
            (path for path in candidates if all((path / name).is_file() for name, _, _ in EXAMPLES)),
            None,
        )
        if data_root is None:
            parser.error("Provide --data-root pointing to the extracted EuroSAT_RGB folder containing all three examples")
        cases = [(data_root / name, label, conditions) for name, label, conditions in EXAMPLES]
    else:
        conditions = CONDITIONS if args.condition == "all" else (args.condition,)
        cases = [(path, args.label, conditions) for path in args.image]
    torch.set_num_threads(2)
    knn, model, mean, std, verification = load_models(args.model_dir, device)
    print("Satellite land-cover classifier | frozen final models | inference only")
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}")
    print(f"Model checksums: {verification}")
    results = []
    with threadpool_limits(limits=2):
        for path, known_label, conditions in cases:
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (64, 64):
                    raise ValueError(f"Expected a 64x64 RGB image: {path}")
                pixels = np.asarray(image).copy()
            display_path = Path(*path.parts[-2:]) if args.examples else path
            print(f"\nInput: {display_path}")
            print(f"Known label: {known_label or 'not supplied'}")
            print(f"{'Condition':<19} {'kNN prediction':<32} ResNet-18 prediction")
            print("-" * 83)
            for condition in conditions:
                knn_label, cnn_label = predict(altered_image(pixels, condition), knn, model, mean, std, device)
                def display(label):
                    return f"{label} ({'correct' if label == known_label else 'wrong'})" if known_label else label
                print(f"{condition:<19} {display(knn_label):<32} {display(cnn_label)}")
                results.append({"input": str(path), "known_label": known_label, "condition": condition,
                                "knn_prediction": knn_label, "resnet18_prediction": cnn_label})
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps({"scope": "Inference demonstration; no training or evaluation-evidence updates",
                                                "device": str(device), "model_verification": verification,
                                                "predictions": results}, indent=2) + "\n", encoding="utf-8")
        print(f"\nDemo record: {args.output_json}")


if __name__ == "__main__":
    main()
