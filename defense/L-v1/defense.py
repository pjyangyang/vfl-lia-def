"""L-v1: Sample-Adaptive (k_i, eps_i) Anonymous Soft-Label Defense for VFL.

Uses an active-party local Teacher (reusing the same cached Teacher checkpoint
as KDk on active features `x_b`) to compute per-sample margin risk `r_i`:
    m_i = p^T_{i,(1)} - p^T_{i,(2)}
    k_i = k_min + round(r_i * (k_max - k_min))
    eps_i = eps_min + r_i * (eps_max - eps_min)

Supports two modes for clean ablation:
  - `anchored` (default, recommended):
      * Temperature scaling `tau` + dataset quantile normalization prevent
        ResNet-50 training-set overfitting from collapsing m_i -> 1.0.
      * Ground-truth label `y_i` is strictly anchored at `1 - eps_i`, while
        the top `(k_i - 1)` non-target teacher classes share `eps_i` via a
        convex blend of teacher dark-knowledge probabilities and uniform weight.
  - `raw` (original diagram formula for ablation study):
      * S_i = TopK(p^T_i, k_i), renormalize on S_i, q_{ic} = (1 - eps_i) p_bar + eps_i / k_i.

Note on party naming in FuChong's `vfl_framework.py`:
  - `x_a`, `emb_a`, `grad_a` = Passive Party (Adversary)
  - `x_b`, `emb_b`, `grad_b` = Active Party (Label Holder)
"""

import ast
import importlib.util
import os
from typing import Callable, Tuple

import torch
import torch.nn.functional as F

from defense.registry import DEFENSE_REGISTRY, register_defense


def _get_kdk_class():
    if "kdk" in DEFENSE_REGISTRY:
        return DEFENSE_REGISTRY["kdk"]
    kdk_path = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "KDk", "defense.py")
    )
    spec = importlib.util.spec_from_file_location("defense_plugin_KDk_base", kdk_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.KDkDefense


KDkDefense = _get_kdk_class()


@register_defense("l-v1")
class Lv1Defense(KDkDefense):
    """Adaptive (k_i, eps_i) Teacher-Margin Soft-Label Defense (L-v1)."""

    name: str = "l-v1"

    def __init__(self, args):
        super().__init__(args)
        self.k_min = max(2, min(getattr(args, "lv_k_min", 3), self.num_classes))
        self.k_max = max(self.k_min, min(getattr(args, "lv_k_max", 4), self.num_classes))
        self.eps_min = float(getattr(args, "lv_eps_min", 0.42))
        self.eps_max = float(getattr(args, "lv_eps_max", 0.58))
        self.temp = max(1e-3, float(getattr(args, "lv_temp", 3.0)))
        self.alpha = float(getattr(args, "lv_alpha", 0.8))
        norm_flag = getattr(args, "lv_norm_risk", "True")
        self.norm_risk = (
            ast.literal_eval(norm_flag) if isinstance(norm_flag, str) else bool(norm_flag)
        )
        self.mode = getattr(args, "lv1_mode", "anchored")

        # Dataset-level margin quantiles calibrated in prepare() to avoid r_i -> 1 collapse
        self.margin_q_low: float = 0.0
        self.margin_q_high: float = 1.0

    def _compute_teacher_probs_and_margin(
        self, x_b: torch.Tensor, sample_indices=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            logits = self._get_teacher_logits(x_b, sample_indices=sample_indices)
            probs = F.softmax(logits / self.temp, dim=1)
            top2 = torch.topk(probs, k=min(2, probs.size(1)), dim=1).values
            if top2.size(1) == 2:
                margin = top2[:, 0] - top2[:, 1]
            else:
                margin = top2[:, 0]
        return probs, margin

    def _calibrate_margin_quantiles(self, train_loader, split_data_fn: Callable) -> None:
        if not self.norm_risk:
            self.margin_q_low, self.margin_q_high = 0.0, 1.0
            return

        if self._cached_teacher_logits is not None:
            with torch.no_grad():
                probs = F.softmax(self._cached_teacher_logits / self.temp, dim=1)
                top2 = torch.topk(probs, k=min(2, probs.size(1)), dim=1).values
                all_m = (top2[:, 0] - top2[:, 1]) if top2.size(1) == 2 else top2[:, 0]
                all_m = all_m.detach().cpu()
        else:
            margins = []
            self.teacher.eval()
            with torch.no_grad():
                for batch_idx, (inputs, _) in enumerate(train_loader):
                    if self.dataset == "Yahoo":
                        for i in range(len(inputs)):
                            inputs[i] = inputs[i].long().to(self.device)
                    else:
                        inputs = inputs.float().to(self.device)
                    _, x_b = split_data_fn(inputs)
                    _, m = self._compute_teacher_probs_and_margin(x_b)
                    margins.append(m.detach().cpu())
                    if self.dataset == "Criteo" and batch_idx + 1 == train_loader.train_batches_num:
                        break
            all_m = torch.cat(margins, dim=0)
        q_low = float(torch.quantile(all_m, 0.05).item())
        q_high = float(torch.quantile(all_m, 0.95).item())
        if q_high - q_low < 1e-4:
            self.margin_q_low, self.margin_q_high = 0.0, 1.0
        else:
            self.margin_q_low, self.margin_q_high = q_low, q_high
        print(
            f"[{self.name}] Calibrated teacher margin (tau={self.temp}): "
            f"mean={all_m.mean().item():.4f}, q05={self.margin_q_low:.4f}, q95={self.margin_q_high:.4f}"
        )

    def prepare(
        self,
        train_loader,
        val_loader,
        split_data_fn: Callable,
        device: torch.device,
    ) -> None:
        super().prepare(train_loader, val_loader, split_data_fn, device)
        self._calibrate_margin_quantiles(train_loader, split_data_fn)

    def _normalize_active_margin(self, margin: torch.Tensor) -> torch.Tensor:
        if not self.norm_risk:
            return torch.clamp(margin, 0.0, 1.0)
        r = (margin - self.margin_q_low) / (self.margin_q_high - self.margin_q_low + 1e-8)
        return torch.clamp(r, 0.0, 1.0)

    def _compute_dynamic_k_eps(
        self, risk: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Standard half-up rounding to match round_{1/2} in diagram
        k_float = self.k_min + risk * (self.k_max - self.k_min)
        k_i = torch.floor(k_float + 0.5).long().clamp(self.k_min, self.k_max)
        eps_i = self.eps_min + risk * (self.eps_max - self.eps_min)
        # Never exceed uniform k_i-anonymity ceiling (k_i - 1) / k_i (critical for 2-class datasets)
        max_eps = (k_i.float() - 1.0) / k_i.float() - 1e-3
        eps_i = torch.minimum(eps_i, max_eps)
        return k_i, eps_i

    def build_adaptive_soft_labels(
        self,
        probs: torch.Tensor,
        hard_targets: torch.Tensor,
        k_i: torch.Tensor,
        eps_i: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized per-sample adaptive (k_i, eps_i) soft-label builder."""
        bs, num_classes = probs.shape
        device = probs.device
        row_idx = torch.arange(bs, device=device)

        if self.mode == "raw":
            # Exact original diagram formula (kept for ablation comparison)
            sorted_vals, sorted_idx = torch.sort(probs, dim=1, descending=True)
            col_pos = torch.arange(num_classes, device=device).unsqueeze(0)  # [1, C]
            mask_sorted = col_pos < k_i.unsqueeze(1)  # [B, C]
            kept_vals = sorted_vals * mask_sorted.float()
            denom = kept_vals.sum(dim=1, keepdim=True).clamp_min(1e-12)
            p_bar = kept_vals / denom
            eps_col = eps_i.unsqueeze(1)
            k_col = k_i.float().unsqueeze(1)
            q_sorted = ((1.0 - eps_col) * p_bar + eps_col / k_col) * mask_sorted.float()
            soft = torch.zeros_like(probs)
            soft.scatter_(1, sorted_idx, q_sorted)
            return soft

        # Default: `anchored` mode (fixes true-label loss & preserves dark knowledge)
        masked_probs = probs.clone()
        masked_probs[row_idx, hard_targets] = -1.0
        sorted_vals, sorted_idx = torch.sort(masked_probs, dim=1, descending=True)

        # Select top (k_i - 1) non-target classes for each sample
        other_k = (k_i - 1).clamp_min(1)  # [B]
        col_pos = torch.arange(num_classes, device=device).unsqueeze(0)
        mask_other = col_pos < other_k.unsqueeze(1)  # [B, C]

        kept_vals = sorted_vals.clamp_min(0.0) * mask_other.float()
        val_sum = kept_vals.sum(dim=1, keepdim=True)
        uniform_other = mask_other.float() / other_k.float().unsqueeze(1)
        # Fallback to uniform if teacher gave ~0 mass to all other classes
        teacher_other = torch.where(
            val_sum > 1e-12, kept_vals / val_sum.clamp_min(1e-12), uniform_other
        )
        blended_other = (1.0 - self.alpha) * teacher_other + self.alpha * uniform_other
        # Argmax-preservation safety guard: if any decoy probability would exceed
        # (1 - eps_i) - margin, smoothly increase uniform mixing for that sample so
        # the ground-truth label strictly remains the unique argmax.
        true_mass = (1.0 - eps_i).unsqueeze(1)
        max_other_mass = (eps_i.unsqueeze(1) * blended_other).max(dim=1, keepdim=True).values
        unsafe = max_other_mass >= (true_mass - 0.05)
        if unsafe.any():
            blended_other = torch.where(unsafe, uniform_other, blended_other)
        q_other_sorted = eps_i.unsqueeze(1) * blended_other * mask_other.float()

        soft = torch.zeros_like(probs)
        soft.scatter_(1, sorted_idx, q_other_sorted)
        soft[row_idx, hard_targets] = 1.0 - eps_i
        return soft

    def transform_labels(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        target: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if self.teacher is None:
            raise RuntimeError("Lv1Defense.prepare() must be called before training.")
        probs, margin = self._compute_teacher_probs_and_margin(
            x_b, sample_indices=kwargs.get("sample_indices", None)
        )
        risk = self._normalize_active_margin(margin)
        k_i, eps_i = self._compute_dynamic_k_eps(risk)
        return self.build_adaptive_soft_labels(probs, target, k_i, eps_i)

    def tag(self) -> str:
        return (
            f"_lv1-{self.mode}-k={self.k_min}-{self.k_max}"
            f"-eps={self.eps_min}-{self.eps_max}-t={self.temp}"
        )
