"""L-v1 soft-label generation (RA-KAD-style top-k mixture)."""

import os

import torch

from .kdk import TeacherLabelGenerator


class LV1(TeacherLabelGenerator):
    """L-v1: the RA-KAD-style top-k mixture from the supplied method spec.

    Unlike L-v2, the teacher top-k set is not forced to include the true
    class, and epsilon is mixed uniformly within that support.
    """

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
        labels_path = os.path.join(
            self.cache_dir,
            "{}_L-v1_kmin{}_kmax{}_emin{}_emax{}_softlabels.pt".format(
                self._cache_stem(), self.k_min, self.k_max,
                self.epsilon_min, self.epsilon_max,
            ),
        )
        if os.path.isfile(labels_path):
            cache = torch.load(labels_path, map_location="cpu",
                               weights_only=False)
            if (cache.get("num_samples") == len(train_dataset) and
                    cache.get("teacher_protocol") == self.TEACHER_PROTOCOL):
                print(f"L-v1: loaded cached soft labels from {labels_path}")
                return cache["soft_labels"].float()

        probabilities, hard_labels = self.teacher_predictions(train_dataset, device)
        top_values = probabilities.topk(2, dim=1).values
        margin = (top_values[:, 0] - top_values[:, 1]).clamp(0.0, 1.0)
        span_k = self.k_max - self.k_min
        k_per_sample = self.k_min + torch.floor(margin * span_k + 0.5).long()
        k_per_sample = k_per_sample.clamp(self.k_min, self.k_max)
        epsilon_per_sample = self.epsilon_min + margin * (
            self.epsilon_max - self.epsilon_min
        )
        sorted_classes = probabilities.argsort(dim=1, descending=True)
        soft_labels = torch.zeros_like(probabilities)
        for row in range(len(probabilities)):
            count = int(k_per_sample[row].item())
            candidate_indices = sorted_classes[row, :count]
            candidate_probs = probabilities[row, candidate_indices]
            candidate_probs = candidate_probs / candidate_probs.sum().clamp_min(1e-12)
            epsilon = epsilon_per_sample[row]
            soft_labels[row, candidate_indices] = (
                (1.0 - epsilon) * candidate_probs + epsilon / count
            )

        cache = {
            "num_samples": len(train_dataset),
            "teacher_protocol": self.TEACHER_PROTOCOL,
            "soft_labels": soft_labels,
            "k_per_sample": k_per_sample,
            "epsilon_per_sample": epsilon_per_sample,
            "margin": margin,
            "true_label_coverage": soft_labels.gather(
                1, hard_labels.view(-1, 1)
            ).gt(0).float().mean(),
        }
        torch.save(cache, labels_path)
        print(
            "L-v1: generated labels (mean margin={:.4f}, mean k={:.3f}, "
            "mean epsilon={:.4f}, true-label coverage={:.4f}) at {}".format(
                margin.mean().item(), k_per_sample.float().mean().item(),
                epsilon_per_sample.mean().item(),
                cache["true_label_coverage"].item(), labels_path,
            )
        )
        return soft_labels.float()
