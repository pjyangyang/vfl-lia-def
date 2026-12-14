"""KDk teacher training and deterministic soft-label generation.

This module is integrated with the FuChong-cyber/label-inference-attacks
training loop. The label owner's teacher sees the second image partition,
matching the integration point in the upstream KDk code.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet50


class Kdk:
    def __init__(self, dataset, half, num_classes, epsilon, top_k,
                 batch_size, workers, seed, cache_dir):
        if not 0.0 < epsilon < 1.0:
            raise ValueError("KDk epsilon must be between 0 and 1")
        if top_k < 2 or top_k > num_classes:
            raise ValueError("KDk top-k must be between 2 and num_classes")
        self.dataset = dataset
        self.half = half
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.top_k = top_k
        self.batch_size = batch_size
        self.workers = workers
        self.seed = seed
        self.cache_dir = cache_dir

    def _make_teacher(self, device, use_imagenet_weights):
        # This is the ResNet-50 teacher used by the authors' image-data code.
        teacher = resnet50(pretrained=use_imagenet_weights)
        teacher.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1,
                                  padding=1, bias=False)
        teacher.fc = nn.Linear(teacher.fc.in_features, self.num_classes)
        return teacher.to(device)

    def _owner_view(self, images):
        # CIFAR-10/CINIC-10 images are NCHW; the label-owner side in this
        # repository is the right-hand image partition (x_b).
        return images[:, :, :, self.half:32]

    def prepare(self, train_dataset, device):
        os.makedirs(self.cache_dir, exist_ok=True)
        stem = f"{self.dataset}_half{self.half}_seed{self.seed}"
        teacher_path = os.path.join(self.cache_dir, f"{stem}_teacher.pth")
        labels_path = os.path.join(
            self.cache_dir,
            f"{stem}_eps{self.epsilon}_topk{self.top_k}_softlabels.pt",
        )

        cache = None
        if os.path.isfile(labels_path):
            cache = torch.load(labels_path, map_location="cpu")
            if cache.get("num_samples") != len(train_dataset):
                cache = None

        if cache is not None:
            print(f"KDk: loaded cached soft labels from {labels_path}")
            return cache["soft_labels"].float()

        teacher = self._make_teacher(device, use_imagenet_weights=not os.path.isfile(teacher_path))
        if os.path.isfile(teacher_path):
            print(f"KDk: loading teacher checkpoint {teacher_path}")
            teacher.load_state_dict(torch.load(teacher_path, map_location=device))
        else:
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
                    logits = teacher(owner_images)
                    loss = criterion(logits, hard_labels)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                scheduler.step()
                print(f"KDk teacher epoch {epoch + 1}/20, loss={total_loss / max(1, len(train_loader)):.6f}")
            torch.save(teacher.state_dict(), teacher_path)

        teacher.eval()
        ordered_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=self.workers > 0,
        )
        all_soft_labels = []
        with torch.no_grad():
            for images, hard_labels in ordered_loader:
                owner_images = self._owner_view(images.float().to(device))
                hard_labels = hard_labels.long().to(device)
                probabilities = F.softmax(teacher(owner_images), dim=1)
                teacher_top = probabilities.topk(self.top_k, dim=1).indices
                soft = torch.zeros_like(probabilities)
                for row, true_label in enumerate(hard_labels.tolist()):
                    # The true class receives 1-epsilon. The remaining mass
                    # is shared among the teacher's k-1 strongest alternatives.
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
                    soft[row, true_label] = 1.0 - self.epsilon
                    soft[row, alternatives] = self.epsilon / (self.top_k - 1)
                all_soft_labels.append(soft.cpu())

        soft_labels = torch.cat(all_soft_labels, dim=0)
        torch.save({"num_samples": len(train_dataset), "soft_labels": soft_labels}, labels_path)
        print(f"KDk: generated and cached soft labels at {labels_path}")
        return soft_labels
