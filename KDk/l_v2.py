"""L-v2 soft-label generation (true-label-preserving adaptive smoothing)."""

import os

import torch

from .kdk import TeacherLabelGenerator


class LV2(TeacherLabelGenerator):
    """L-v2: margin-adaptive smoothing with the true class always included."""

    def __init__(self, dataset, half, num_classes, k_min, k_max,
                 epsilon_min, epsilon_max, batch_size, workers, seed,
                 cache_dir):
        if k_min < 2 or k_max > num_classes or k_min > k_max:
            raise ValueError("Require 2 <= k_min <= k_max <= num_classes")
        if not (0.0 <= epsilon_min <= epsilon_max < 1.0):
            raise ValueError("Require 0 <= epsilon_min <= epsilon_max < 1")
        super().__init__(dataset, half, num_classes, batch_size, workers,
                         seed, cache_dir)
        self.k_min = k_min
        self.k_max = k_max
        self.epsilon_min = epsilon_min
        self.epsilon_max = epsilon_max

    def prepare(self, train_dataset, device):
        os.makedirs(self.cache_dir, exist_ok=True)
        stem = self._cache_stem()
        labels_path = os.path.join(
            self.cache_dir,
            "{}_L-v2_kmin{}_kmax{}_emin{}_emax{}_softlabels.pt".format(
                stem, self.k_min, self.k_max,
                self.epsilon_min, self.epsilon_max,
            ),
        )
        if os.path.isfile(labels_path):
            cache = torch.load(labels_path, map_location="cpu")
            if cache.get("num_samples") == len(train_dataset):
                print(f"L-v2: loaded cached soft labels from {labels_path}")
                return cache["soft_labels"].float()

        probabilities, hard_labels = self.teacher_predictions(train_dataset, device)
        top_two = probabilities.topk(2, dim=1).values
        margin = (top_two[:, 0] - top_two[:, 1]).clamp(0.0, 1.0)
        span_k = self.k_max - self.k_min
        # round-half-up, matching round_{1/2} in the proposed equation.
        k_per_sample = self.k_min + torch.floor(margin * span_k + 0.5).long()
        k_per_sample = k_per_sample.clamp(self.k_min, self.k_max)
        epsilon_per_sample = self.epsilon_min + margin * (
            self.epsilon_max - self.epsilon_min
        )

        sorted_classes = probabilities.argsort(dim=1, descending=True)
        soft_labels = torch.zeros_like(probabilities)
        for row, true_label in enumerate(hard_labels.tolist()):
            candidate_count = int(k_per_sample[row].item())
            alt_count = candidate_count - 1
            alternatives = [
                int(label) for label in sorted_classes[row].tolist()
                if int(label) != true_label
            ][:alt_count]
            alt_indices = torch.tensor(alternatives, dtype=torch.long)
            alt_probabilities = probabilities[row, alt_indices]
            alt_probabilities = alt_probabilities / alt_probabilities.sum().clamp_min(1e-12)
            epsilon = float(epsilon_per_sample[row].item())
            soft_labels[row, true_label] = 1.0 - epsilon
            soft_labels[row, alt_indices] = epsilon * alt_probabilities

        cache = {
            "num_samples": len(train_dataset),
            "soft_labels": soft_labels,
            "k_per_sample": k_per_sample,
            "epsilon_per_sample": epsilon_per_sample,
            "margin": margin,
        }
        torch.save(cache, labels_path)
        print(
            "L-v2: generated labels (mean margin={:.4f}, mean k={:.3f}, "
            "mean epsilon={:.4f}) at {}".format(
                margin.mean().item(), k_per_sample.float().mean().item(),
                epsilon_per_sample.mean().item(), labels_path,
            )
        )
        return soft_labels.float()
