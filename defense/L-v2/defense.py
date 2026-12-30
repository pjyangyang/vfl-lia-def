"""L-v2: Dual-View Passive-Dependency-Aware Adaptive Defense for VFL.

Upgrades L-v1 to directly solve:
  1. Passive-risk blindness: measures per-sample passive-party contribution
     `r_i^B = JS(p_full || p_active_only) / ln(2) in [0, 1]` using the active
     party's Top Model (temporarily switched to eval + no_grad so BatchNorm
     running stats are untouched, zero extra communication), and fuses it with
     active utility-safety margin `r_i^A`:
         r_i = beta * r_i^B + (1 - beta) * r_i^A
  2. Active Model Completion (AMC) domination: applies risk-guided asymmetric
     gradient damping + relative directional perturbation ONLY to the passive
     party's gradient (`grad_a`), leaving the active party's gradient (`grad_b`)
     completely untouched to preserve main-task accuracy.

Note on party naming in FuChong's `vfl_framework.py`:
  - `x_a`, `emb_a`, `grad_a` = Passive Party (Adversary)
  - `x_b`, `emb_b`, `grad_b` = Active Party (Label Holder)
"""

import importlib.util
import math
import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from defense.registry import DEFENSE_REGISTRY, register_defense


def _get_lv1_class():
    if "l-v1" in DEFENSE_REGISTRY:
        return DEFENSE_REGISTRY["l-v1"]
    lv1_path = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "L-v1", "defense.py")
    )
    spec = importlib.util.spec_from_file_location("defense_plugin_L_v1_base", lv1_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Lv1Defense


Lv1Defense = _get_lv1_class()


@register_defense("l-v2")
class Lv2Defense(Lv1Defense):
    """Dual-View Passive-Dependency-Aware Adaptive Soft-Label + Asymmetric Gradient Defense (L-v2)."""

    name: str = "l-v2"

    def __init__(self, args):
        super().__init__(args)
        # Always use anchored mode in L-v2 to prevent teacher mislabeling
        self.mode = "anchored"
        self.beta = float(getattr(args, "lv2_beta", 0.6))
        self.grad_damp = float(getattr(args, "lv2_grad_damp", 0.15))
        self.grad_noise = float(getattr(args, "lv2_grad_noise", 0.08))

        # Cached per-batch passive dependency risk r_B for protect_gradients()
        self._last_passive_risk: Optional[torch.Tensor] = None

    @staticmethod
    def _compute_passive_dependency_risk(
        emb_a: Optional[torch.Tensor],
        emb_b: Optional[torch.Tensor],
        top_model,
        use_top_model: bool,
    ) -> Optional[torch.Tensor]:
        """Compute normalized Jensen-Shannon divergence JS(p_full || p_active) / ln(2) in [0, 1].

        Measures how much the passive party's embedding `emb_a` changes the Top Model's
        predicted label distribution for each sample (zero communication, zero BN drift).
        """
        if emb_a is None or emb_b is None:
            return None

        with torch.no_grad():
            ea = emb_a.detach()
            eb = emb_b.detach()
            zero_a = torch.zeros_like(ea)

            if use_top_model and top_model is not None:
                was_training = top_model.training
                top_model.eval()
                try:
                    out_full = top_model(ea, eb)
                    out_active = top_model(zero_a, eb)
                finally:
                    if was_training:
                        top_model.train()
            else:
                out_full = ea + eb
                out_active = eb

            p_full = F.softmax(out_full, dim=1).clamp_min(1e-8)
            p_active = F.softmax(out_active, dim=1).clamp_min(1e-8)
            m = 0.5 * (p_full + p_active)

            kl_1 = (p_full * (p_full.log() - m.log())).sum(dim=1)
            kl_2 = (p_active * (p_active.log() - m.log())).sum(dim=1)
            js = 0.5 * (kl_1 + kl_2)
            r_b = torch.clamp(js / math.log(2.0), 0.0, 1.0)
            return r_b

    def transform_labels(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        target: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if self.teacher is None:
            raise RuntimeError("Lv2Defense.prepare() must be called before training.")

        probs, margin = self._compute_teacher_probs_and_margin(
            x_b, sample_indices=kwargs.get("sample_indices", None)
        )
        r_a = self._normalize_active_margin(margin)

        r_b = self._compute_passive_dependency_risk(
            emb_a=kwargs.get("emb_a", None),
            emb_b=kwargs.get("emb_b", None),
            top_model=kwargs.get("top_model", None),
            use_top_model=kwargs.get("use_top_model", True),
        )
        self._last_passive_risk = r_b

        if r_b is not None:
            risk = torch.clamp(self.beta * r_b + (1.0 - self.beta) * r_a, 0.0, 1.0)
        else:
            risk = r_a

        k_i, eps_i = self._compute_dynamic_k_eps(risk)
        return self.build_adaptive_soft_labels(probs, target, k_i, eps_i)

    def protect_gradients(
        self,
        grad_a: torch.Tensor,
        grad_b: torch.Tensor,
        hard_target: torch.Tensor,
        emb_a: Optional[torch.Tensor] = None,
        emb_b: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Asymmetric anti-AMC protection on passive gradient `grad_a` only.

        Active party gradient `grad_b` is returned completely untouched so
        collaborative main-task accuracy is preserved.
        """
        if self.grad_damp <= 0.0 and self.grad_noise <= 0.0:
            return grad_a, grad_b

        if self._last_passive_risk is not None and self._last_passive_risk.size(0) == grad_a.size(0):
            r_b = self._last_passive_risk.to(grad_a.device)
        else:
            # Fallback: normalized per-sample gradient norm if transform_labels was bypassed
            gnorm = grad_a.detach().flatten(1).norm(p=2, dim=1)
            r_b = gnorm / (gnorm.max().clamp_min(1e-8))

        # Reshape r_b for broadcasting across grad_a feature dims
        view_shape = [grad_a.size(0)] + [1] * (grad_a.dim() - 1)
        r_view = r_b.view(*view_shape)

        protected_a = grad_a
        if self.grad_damp > 0.0:
            damp_scale = (1.0 - self.grad_damp * r_view).clamp_min(0.1)
            protected_a = protected_a * damp_scale

        if self.grad_noise > 0.0:
            flat_norm = protected_a.detach().flatten(1).norm(p=2, dim=1).view(*view_shape)
            noise = torch.randn_like(protected_a)
            noise_norm = noise.flatten(1).norm(p=2, dim=1).clamp_min(1e-8).view(*view_shape)
            unit_noise = noise / noise_norm
            protected_a = protected_a + (self.grad_noise * r_view) * flat_norm * unit_noise

        return protected_a, grad_b

    def tag(self) -> str:
        return (
            f"_lv2-k={self.k_min}-{self.k_max}"
            f"-eps={self.eps_min}-{self.eps_max}"
            f"-b={self.beta}-gd={self.grad_damp}-gn={self.grad_noise}"
        )
