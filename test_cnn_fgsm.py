import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import extract_features, extract_features_from_images
from cnn_fgsm import evaluate, fgsm_attack


class FgsmAttackTests(unittest.TestCase):
    def test_in_memory_features_match_baseline_file_features(self):
        images = np.zeros((2, 64, 64, 3), dtype=np.uint8)
        images[0, :, :, 0] = 128
        images[1, :, :, 1] = 224
        with tempfile.TemporaryDirectory() as temporary:
            data_root = Path(temporary)
            rows = []
            for index, image in enumerate(images):
                path = Path(f"{index}.png")
                Image.fromarray(image).save(data_root / path)
                rows.append((path, index, 0))

            from_files = extract_features(data_root, rows)
        from_memory = extract_features_from_images(images)

        for bins in (16, 32):
            np.testing.assert_array_equal(from_memory[bins], from_files[bins])

    def test_applies_signed_pixel_step_and_clips_to_valid_range(self):
        images = torch.tensor([[[[0.1, 0.5, 0.9]]]])
        data_grad = torch.tensor([[[[-1.0, 0.0, 1.0]]]])

        perturbed = fgsm_attack(images, 0.2, data_grad)

        torch.testing.assert_close(perturbed, torch.tensor([[[[0.0, 0.5, 1.0]]]]))
        self.assertLessEqual((perturbed - images).abs().max().item(), 0.2)

    def test_rejects_negative_or_non_finite_epsilon(self):
        images = torch.zeros((1, 1, 1, 1))
        data_grad = torch.ones_like(images)
        for epsilon in (-0.1, float("nan"), float("inf")):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                fgsm_attack(images, epsilon, data_grad)

    def test_evaluation_reports_clean_and_attacked_metrics(self):
        class ChannelMeanModel(torch.nn.Module):
            def forward(self, images):
                return images.mean(dim=(2, 3))

        pixels = torch.zeros((2, 64, 64, 3), dtype=torch.uint8)
        pixels[0, :, :, 0] = 255
        pixels[1, :, :, 2] = 255
        labels = torch.tensor((0, 2))
        mean = torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1)
        knn_model = make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=1, algorithm="brute")
        )
        knn_model.fit(
            extract_features_from_images(pixels.numpy())[16], labels.numpy()
        )

        results = evaluate(
            ChannelMeanModel(), knn_model, pixels, labels, mean, std, (0, 0.1),
            batch_size=1, knn_bins=16,
        )

        self.assertEqual(len(results), 2)
        self.assertAlmostEqual(results[1]["effective_epsilon"], 25 / 255)
        self.assertEqual(results[0]["resnet18"]["accuracy"], 1.0)
        self.assertEqual(results[0]["resnet18"]["clean_correct_images"], 2)
        self.assertEqual(results[0]["resnet18"]["attack_success_rate_on_clean_correct"], 0.0)
        self.assertEqual(results[0]["knn"]["accuracy"], 1.0)
        self.assertEqual(results[0]["knn"]["clean_correct_images"], 2)


if __name__ == "__main__":
    unittest.main()
