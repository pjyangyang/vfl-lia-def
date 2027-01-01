"""Faithful, bug-fixed implementation of KDk defense for VFL.

Paper:
  Marco Arazzi, Serena Nicolazzo, Antonino Nocera,
  "A defense mechanism against label inference attacks in vertical federated learning",
  Neurocomputing, 2025 (129476).

Reference repo:
  defense/KDk/kdk.py (DCALab-UNIPV/KDk-A-Defense-Mechanism-Against-Label-Inference-Attacks-in-Vertical-Federated-Learning)

Fixes applied over the raw author snippet in defense/KDk/kdk.py:
  1. Separated `build_teacher` and `train_teacher` (original had duplicate method names causing infinite recursion).
  2. Added missing `os` import, `os.makedirs`, and explicit argument/split_data passing.
  3. Fixed `get_topk` boundary bug when true label `h` is not in the teacher's raw top-k:
     selects `h` (weight `1 - eps`) + top `(k - 1)` non-`h` classes (each `eps / (k - 1)`),
     strictly guaranteeing k-anonymity and probability sum == 1.0, vectorized on GPU.
  4. Fixed teacher epoch accuracy denominator (total samples instead of batch count).
  5. Updated torchvision ResNet-50 weights API for PyTorch 2.x compatibility.
"""

import ast
import os
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.models import resnet50

try:
    from torchvision.models import ResNet50_Weights
except ImportError:
    ResNet50_Weights = None

from models import model_sets
from defense.base import DefenseBase
from defense.registry import register_defense


def _build_resnet50_teacher(num_classes: int, use_pretrained: bool) -> nn.Module:
    if use_pretrained:
        if ResNet50_Weights is not None:
            # IMAGENET1K_V1 matches author's `resnet50(pretrained=True)` and local cached weights
            teacher = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            teacher = resnet50(pretrained=True)
    else:
        if ResNet50_Weights is not None:
            teacher = resnet50(weights=None)
        else:
            teacher = resnet50(pretrained=False)
    # Match author's exact CIFAR/CINIC/TinyImageNet conv1 & fc modifications
    teacher.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=1, padding=1, bias=False)
    teacher.fc = nn.Linear(2048, num_classes)
    return teacher


@register_defense("kdk")
class KDkDefense(DefenseBase):
    """Knowledge Distillation with k-anonymity soft labels (KDk)."""

    name: str = "kdk"

    def __init__(self, args):
        super().__init__(args)
        self.dataset = args.dataset
        self.top_k = args.kdk_k
        self.epsilon = args.kdk_epsilon
        self.teacher_epochs = 10 if self.dataset == "Yahoo" else args.kdk_teacher_epochs
        self.teacher_lr = args.kdk_teacher_lr
        self.use_pretrained = (
            ast.literal_eval(args.kdk_teacher_pretrained)
            if isinstance(args.kdk_teacher_pretrained, str)
            else bool(args.kdk_teacher_pretrained)
        )
        self.teacher_dir = args.kdk_teacher_dir
        self.step_gamma = getattr(args, "step_gamma", 0.1)
        self.half = getattr(args, "half", 16)
        self.seed = getattr(args, "seed", 42)
        self.lr = getattr(args, "lr", 0.1)

        self.teacher: nn.Module = None
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes: int = self._infer_num_classes(self.dataset)
        self._cached_teacher_logits = None

        if self.top_k > self.num_classes:
            print(
                f"[KDk] Warning: kdk_k={self.top_k} > num_classes={self.num_classes}; "
                f"clamping kdk_k to {self.num_classes}."
            )
            self.top_k = self.num_classes
        if self.top_k < 2:
            raise ValueError(f"KDk requires kdk_k >= 2, got {self.top_k}")

    @staticmethod
    def _infer_num_classes(dataset: str) -> int:
        mapping = {
            "CIFAR10": 10,
            "CINIC10L": 10,
            "Yahoo": 10,
            "CIFAR100": 100,
            "TinyImageNet": 200,
            "BCW": 2,
            "Criteo": 2,
        }
        if dataset not in mapping:
            raise ValueError(f"Unsupported dataset for KDk: {dataset}")
        return mapping[dataset]

    def _build_teacher_model(self) -> nn.Module:
        if self.dataset in ("CIFAR10", "CINIC10L"):
            return _build_resnet50_teacher(10, self.use_pretrained)
        elif self.dataset == "CIFAR100":
            return _build_resnet50_teacher(100, self.use_pretrained)
        elif self.dataset == "TinyImageNet":
            return _build_resnet50_teacher(200, self.use_pretrained)
        elif self.dataset == "BCW":
            return model_sets.BottomModelForBcw(half=self.half, is_adversary=False)
        elif self.dataset == "Criteo":
            teacher = model_sets.BottomModelForCriteo(half=self.half, is_adversary=False)
            teacher.fc3 = nn.Linear(16, 2)
            return teacher
        elif self.dataset == "Yahoo":
            return model_sets.BottomModelForYahoo(10)
        else:
            raise ValueError(f"Unsupported dataset for KDk teacher: {self.dataset}")

    def _teacher_ckpt_path(self) -> str:
        os.makedirs(self.teacher_dir, exist_ok=True)
        pre_tag = "pre" if self.use_pretrained else "scratch"
        return os.path.join(
            self.teacher_dir,
            f"{self.dataset}_teacher_half={self.half}_{pre_tag}_ep={self.teacher_epochs}_seed={self.seed}.pth",
        )

    def _train_teacher(self, train_loader, val_loader, split_data_fn: Callable) -> None:
        self.teacher.train()
        criterion = nn.CrossEntropyLoss()

        if self.dataset != "Yahoo":
            optimizer = optim.Adam(self.teacher.parameters(), lr=self.teacher_lr)
        else:
            optimizer = optim.SGD(
                [
                    {"params": self.teacher.mixtext_model.bert.parameters(), "lr": 5e-6},
                    {"params": self.teacher.mixtext_model.linear.parameters(), "lr": 5e-4},
                ],
                lr=self.lr,
            )

        stone1 = int(self.teacher_epochs * 0.5)
        stone2 = int(self.teacher_epochs * 0.8)
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[stone1, stone2], gamma=self.step_gamma
        )

        print(
            f"[KDk] Training local teacher on active party features x_b "
            f"(dataset={self.dataset}, epochs={self.teacher_epochs}, lr={self.teacher_lr})..."
        )
        for epoch in range(self.teacher_epochs):
            self.teacher.train()
            running_loss = 0.0
            running_corrects = 0
            total_samples = 0

            for batch_idx, (inputs, labels) in enumerate(train_loader):
                if self.dataset == "Yahoo":
                    for i in range(len(inputs)):
                        inputs[i] = inputs[i].long().to(self.device)
                    labels = labels[0].long().to(self.device)
                else:
                    inputs = inputs.float().to(self.device)
                    labels = labels.long().to(self.device)

                _, x_b = split_data_fn(inputs)
                outputs = self.teacher(x_b)
                log_probs = F.log_softmax(outputs, dim=1)
                loss = criterion(log_probs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                _, preds = torch.max(log_probs, 1)
                bs = labels.size(0)
                running_loss += loss.item() * bs
                running_corrects += (preds == labels).sum().item()
                total_samples += bs

                if self.dataset == "Criteo" and batch_idx + 1 == train_loader.train_batches_num:
                    break

            scheduler.step()
            epoch_loss = running_loss / max(total_samples, 1)
            epoch_acc = 100.0 * running_corrects / max(total_samples, 1)
            print(
                f"[KDk Teacher] Epoch {epoch + 1}/{self.teacher_epochs} - "
                f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%"
            )

        # Validation evaluation
        self.teacher.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                if self.dataset == "Yahoo":
                    for i in range(len(data)):
                        data[i] = data[i].long().to(self.device)
                    target = target[0].long().to(self.device)
                else:
                    data = data.float().to(self.device)
                    target = target.long().to(self.device)

                _, x_b = split_data_fn(data)
                output = self.teacher(x_b)
                _, predicted = torch.max(output, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

                if self.dataset == "Criteo" and batch_idx + 1 == val_loader.test_batches_num:
                    break

        val_acc = 100.0 * correct / max(total, 1)
        print(f"[KDk Teacher] Validation Accuracy (on x_b only): {val_acc:.2f}%")

        ckpt_path = self._teacher_ckpt_path()
        torch.save(self.teacher.state_dict(), ckpt_path)
        print(f"[KDk Teacher] Saved teacher checkpoint to {ckpt_path}")

    def prepare(
        self,
        train_loader,
        val_loader,
        split_data_fn: Callable,
        device: torch.device,
    ) -> None:
        self.device = device
        self.teacher = self._build_teacher_model().to(self.device)
        ckpt_path = self._teacher_ckpt_path()

        if os.path.isfile(ckpt_path):
            print(f"[KDk] Loading cached local teacher from {ckpt_path}")
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            self.teacher.load_state_dict(state)
        else:
            self._train_teacher(train_loader, val_loader, split_data_fn)

        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        # Lossless offline Teacher logits cache (KDk paper Sec. 5.2: single pass before VFL)
        if hasattr(train_loader, "x") and hasattr(train_loader, "n"):
            logits_chunks = []
            bs_cache = 256
            on_gpu = getattr(train_loader, "resident_on_gpu", True)
            with torch.no_grad():
                for start in range(0, train_loader.n, bs_cache):
                    end = min(start + bs_cache, train_loader.n)
                    if on_gpu:
                        bx = train_loader.x[start:end].float().div_(255.0).to(self.device)
                    else:
                        bx_np = np.ascontiguousarray(np.transpose(train_loader.x[start:end], (0, 3, 1, 2)))
                        bx = torch.from_numpy(bx_np).to(self.device, non_blocking=True).float().div_(255.0)
                    if getattr(train_loader, "mean", None) is not None:
                        bx.sub_(train_loader.mean.to(self.device)).div_(train_loader.std.to(self.device))
                    _, x_b = split_data_fn(bx)
                    logits_chunks.append(self.teacher(x_b))
            self._cached_teacher_logits = torch.cat(logits_chunks, dim=0)
            print(
                f"[{self.name}] Cached offline teacher logits for {self._cached_teacher_logits.size(0)} "
                f"training samples (100% lossless, avoids redundant Teacher passes)."
            )

    def _get_teacher_logits(self, x_b: torch.Tensor, sample_indices=None) -> torch.Tensor:
        if sample_indices is not None and self._cached_teacher_logits is not None:
            return self._cached_teacher_logits.index_select(0, sample_indices)
        with torch.no_grad():
            return self.teacher(x_b)

    def get_topk(self, probs: torch.Tensor, hard_targets: torch.Tensor) -> torch.Tensor:
        """Construct k-anonymous soft labels vectorized on GPU.

        True label gets (1 - epsilon); the top-(k - 1) highest-probability
        non-true classes predicted by the Teacher each get epsilon / (k - 1).
        """
        bs, num_classes = probs.shape
        device = probs.device
        soft_targets = torch.zeros_like(probs)

        # Mask out the true class so topk(k - 1) strictly selects (k - 1) other classes
        masked_probs = probs.clone()
        row_idx = torch.arange(bs, device=device)
        masked_probs[row_idx, hard_targets] = -1.0

        _, other_indices = torch.topk(masked_probs, self.top_k - 1, dim=1)
        other_weight = self.epsilon / float(self.top_k - 1)
        soft_targets.scatter_(1, other_indices, other_weight)
        soft_targets[row_idx, hard_targets] = 1.0 - self.epsilon
        return soft_targets

    def transform_labels(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        target: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if self.teacher is None:
            raise RuntimeError("KDkDefense.prepare() must be called before training.")
        with torch.no_grad():
            logits = self._get_teacher_logits(x_b, sample_indices=kwargs.get("sample_indices", None))
            probs = F.softmax(logits, dim=1)
            return self.get_topk(probs, target)

    def tag(self) -> str:
        return f"_kdk-k={self.top_k}-eps={self.epsilon}"
