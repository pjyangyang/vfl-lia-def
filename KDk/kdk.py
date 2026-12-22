"""Teacher-based KDk and adaptive L-module soft-label generation."""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet50


class TeacherLabelGenerator:
    """Train/reuse the KDk ResNet-50 teacher and return ordered predictions."""

    def __init__(self, dataset, half, num_classes, batch_size, workers, seed,
                 cache_dir):
        self.dataset = dataset
        self.half = half
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.workers = workers
        self.seed = seed
        self.cache_dir = cache_dir

    def _make_teacher(self, device, use_imagenet_weights):
        teacher = resnet50(pretrained=use_imagenet_weights)
        teacher.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1,
                                  padding=1, bias=False)
        teacher.fc = nn.Linear(teacher.fc.in_features, self.num_classes)
        return teacher.to(device)

    def _owner_view(self, images):
        # The label owner in this repository receives the right image half.
        return images[:, :, :, self.half:32]

    def _teacher_path(self):
        stem = f"{self.dataset}_half{self.half}_seed{self.seed}"
        return os.path.join(self.cache_dir, f"{stem}_teacher.pth")

    def _load_or_train_teacher(self, train_dataset, device):
        teacher_path = self._teacher_path()
        teacher = self._make_teacher(
            device, use_imagenet_weights=not os.path.isfile(teacher_path)
        )
        if os.path.isfile(teacher_path):
            print(f"Teacher: loading checkpoint {teacher_path}")
            teacher.load_state_dict(torch.load(teacher_path, map_location=device))
            return teacher

        loader_generator = torch.Generator()
        loader_generator.manual_seed(self.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=self.workers > 0,
            generator=loader_generator,
        )
        optimizer = torch.optim.Adam(teacher.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[10, 16], gamma=0.1
        )
        criterion = nn.CrossEntropyLoss()
        for epoch in range(20):
            teacher.train()
            total_loss = 0.0
            for images, hard_labels in train_loader:
                owner_images = self._owner_view(images.float().to(device))
                hard_labels = hard_labels.long().to(device)
                loss = criterion(teacher(owner_images), hard_labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()
            print("Teacher epoch {}/20, loss={:.6f}".format(
                epoch + 1, total_loss / max(1, len(train_loader))
            ))
        torch.save(teacher.state_dict(), teacher_path)
        return teacher

    def teacher_predictions(self, train_dataset, device):
        os.makedirs(self.cache_dir, exist_ok=True)
        teacher = self._load_or_train_teacher(train_dataset, device)
        teacher.eval()
        ordered_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=self.workers > 0,
        )
        all_probabilities = []
        all_labels = []
        with torch.no_grad():
            for images, hard_labels in ordered_loader:
                owner_images = self._owner_view(images.float().to(device))
                probabilities = F.softmax(teacher(owner_images), dim=1)
                all_probabilities.append(probabilities.cpu())
                all_labels.append(hard_labels.long().cpu())
        return torch.cat(all_probabilities, dim=0), torch.cat(all_labels, dim=0)


class Kdk(TeacherLabelGenerator):
    def __init__(self, dataset, half, num_classes, epsilon, top_k,
                 batch_size, workers, seed, cache_dir):
        if not 0.0 < epsilon < 1.0:
            raise ValueError("KDk epsilon must be between 0 and 1")
        if top_k < 2 or top_k > num_classes:
            raise ValueError("KDk top-k must be between 2 and num_classes")
        super().__init__(dataset, half, num_classes, batch_size, workers,
                         seed, cache_dir)
        self.epsilon = epsilon
        self.top_k = top_k

    def prepare(self, train_dataset, device):
        os.makedirs(self.cache_dir, exist_ok=True)
        stem = f"{self.dataset}_half{self.half}_seed{self.seed}"
        labels_path = os.path.join(
            self.cache_dir,
            f"{stem}_eps{self.epsilon}_topk{self.top_k}_softlabels.pt",
        )
        if os.path.isfile(labels_path):
            cache = torch.load(labels_path, map_location="cpu")
            if cache.get("num_samples") == len(train_dataset):
                print(f"KDk: loaded cached soft labels from {labels_path}")
                return cache["soft_labels"].float()

        probabilities, hard_labels = self.teacher_predictions(train_dataset, device)
        teacher_top = probabilities.topk(self.top_k, dim=1).indices
        soft_labels = torch.zeros_like(probabilities)
        for row, true_label in enumerate(hard_labels.tolist()):
            alternatives = [
                int(label) for label in teacher_top[row].tolist()
                if int(label) != true_label
            ][:self.top_k - 1]
            if len(alternatives) < self.top_k - 1:
                for label in probabilities[row].argsort(descending=True).tolist():
                    if label != true_label and label not in alternatives:
                        alternatives.append(int(label))
                    if len(alternatives) == self.top_k - 1:
                        break
            soft_labels[row, true_label] = 1.0 - self.epsilon
            soft_labels[row, alternatives] = self.epsilon / (self.top_k - 1)

        torch.save({"num_samples": len(train_dataset),
                    "soft_labels": soft_labels}, labels_path)
        print(f"KDk: generated and cached soft labels at {labels_path}")
        return soft_labels.float()


class LModule(TeacherLabelGenerator):
    """Margin-adaptive k/epsilon with the true class in each candidate set."""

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
        stem = f"{self.dataset}_half{self.half}_seed{self.seed}"
        labels_path = os.path.join(
            self.cache_dir,
            "{}_L_kmin{}_kmax{}_emin{}_emax{}_softlabels.pt".format(
                stem, self.k_min, self.k_max,
                self.epsilon_min, self.epsilon_max,
            ),
        )
        if os.path.isfile(labels_path):
            cache = torch.load(labels_path, map_location="cpu")
            if cache.get("num_samples") == len(train_dataset):
                print(f"L module: loaded cached soft labels from {labels_path}")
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
            "L module: generated labels (mean margin={:.4f}, mean k={:.3f}, "
            "mean epsilon={:.4f}) at {}".format(
                margin.mean().item(), k_per_sample.float().mean().item(),
                epsilon_per_sample.mean().item(), labels_path,
            )
        )
        return soft_labels.float()
