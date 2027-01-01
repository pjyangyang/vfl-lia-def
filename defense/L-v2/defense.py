"""L-v2: Dual-Head Decoupled Coupled-(k, eta) Adaptive Defense for VFL.

Core Innovations over KDk & L-v1 (100% server-side, ZERO extra communication):
  1. Utility-Privacy Dual-Head Decoupling:
       - Utility Main Head `T_main(H_B, sg(H_A))` trains on TRUE HARD LABELS `y`
         with `emb_a.detach()`, so Active `bm_b` and `T_main` suffer almost ZERO
         soft-label accuracy drop AND can NEVER be starved by AMC (`MaliciousSGD`),
         while 0 bits of hard-label gradient leak to Passive `bm_a`.
       - Server-local Privacy Head `T_priv(H_A)` trains Passive `bm_a` ONLY using
         high-entropy k-anonymous soft targets `q_priv`. Because `T_priv` takes
         `emb_a` directly, `bm_a` NEVER collapses to zero — it learns genuine
         coarse-grained semantic cluster features that help `T_main` boost Full ACC
         above B-only ACC, while blocking exact class recovery inside each cluster.
  2. Coupled (k_i, eta_i) True k-Anonymity Law (resolves KDk Sec. 6.4 large-k dilution):
       - Dual-view risk: `r_i = beta * r_i^B + (1 - beta) * r_i^A`, where
         `r_i^B = JS(p_full || p_active) / ln(2)` measures passive dependency and
         `r_i^A` is quantile-calibrated active Teacher margin.
       - Coupled anonymity mapping:
             k_i = k_min + round(r_i * (k_max - k_min))   (e.g., 3..6 on 10-class)
             eta_i = eta_min + r_i * (eta_max - eta_min)  (e.g., 0.90..1.00)
             eps_i = eta_i * (k_i - 1) / k_i
         Unlike single-head KDk/L-v1 where larger k dilutes decoy probabilities,
         coupling `eps_i = eta_i * (k_i - 1) / k_i` guarantees that larger k_i
         STRICTLY increases label entropy (approaching exact uniform 1/k_i anonymity
         at eta_i -> 1.0) without hurting `T_main`'s main-task accuracy!
  3. Asymmetric Anti-AMC Gradient Protection:
       - Risk-weighted damping, active-relative gradient norm balancing, and
         directional perturbation applied ONLY to `grad_a`, leaving `grad_b`
         completely untouched.

Note on party naming in FuChong's `vfl_framework.py`:
  - `x_a`, `emb_a`, `grad_a` = Passive Party (Adversary)
  - `x_b`, `emb_b`, `grad_b` = Active Party (Label Holder)
"""

import importlib.util
import math
import os
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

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


class _PrivacyAuxHead(nn.Module):
    """Server-local privacy head T_priv(H_A) that supervises Passive Party with k-anonymous targets."""

    def __init__(self, emb_dim: int, num_classes: int):
        super().__init__()
        hidden = max(64, emb_dim * 4)
        self.net = nn.Sequential(
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(inplace=True),
            nn.Linear(emb_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, emb_a: torch.Tensor) -> torch.Tensor:
        return self.net(emb_a)


@register_defense("l-v2")
class Lv2Defense(Lv1Defense):
    """Dual-Head Decoupled Coupled-(k, eta) Adaptive Defense + Asymmetric Anti-AMC Protection."""

    name: str = "l-v2"

    def __init__(self, args):
        super().__init__(args)
        self.mode = "anchored"
        self.k_min = max(2, min(getattr(args, "lv2_k_min", 3), self.num_classes))
        self.k_max = max(self.k_min, min(getattr(args, "lv2_k_max", 6), self.num_classes))
        self.eta_min = float(max(0.1, min(getattr(args, "lv2_eta_min", 0.96), 1.0)))
        self.eta_max = float(max(self.eta_min, min(getattr(args, "lv2_eta_max", 1.00), 1.0)))
        self.beta = float(getattr(args, "lv2_beta", 0.6))
        self.grad_damp = float(getattr(args, "lv2_grad_damp", 0.40))
        self.grad_noise = float(getattr(args, "lv2_grad_noise", 0.25))
        self.active_anchor = float(getattr(args, "lv2_active_anchor", 0.5))
        cond_priv_raw = getattr(args, "lv2_cond_priv", "True")
        self.cond_priv = (
            cond_priv_raw.lower() == "true"
            if isinstance(cond_priv_raw, str)
            else bool(cond_priv_raw)
        )
        self.priv_eb_drop = float(getattr(args, "lv2_priv_eb_drop", 0.2))

        self.momentum = float(getattr(args, "momentum", 0.9))
        self.weight_decay = float(getattr(args, "weight_decay", 5e-4))
        self.stone1 = int(getattr(args, "stone1", 50))
        self.stone2 = int(getattr(args, "stone2", 85))

        # Lazily initialized on first batch once embedding dims are known
        self.priv_head: Optional[nn.Module] = None
        self.priv_optimizer: Optional[optim.Optimizer] = None
        self.priv_scheduler = None
        self.priv_criterion = nn.CrossEntropyLoss()

        # Server-local Active Anchor Head T_act(H_B): guarantees bm_b never starves
        # under strong AMC (MaliciousSGD) while leaking 0 bits to Passive Party.
        self.act_head: Optional[nn.Module] = None
        self.act_optimizer: Optional[optim.Optimizer] = None
        self.act_scheduler = None
        self.act_criterion = nn.CrossEntropyLoss()
        self._act_step_pending: bool = False

        # Cached per-batch passive dependency risk r_B for protect_gradients()
        self._last_passive_risk: Optional[torch.Tensor] = None

    def uses_decoupled_passive_grad(self) -> bool:
        return True

    def _ensure_priv_head(self, in_dim: int, device: torch.device) -> None:
        if self.priv_head is not None:
            return
        self.priv_head = _PrivacyAuxHead(in_dim, self.num_classes).to(device)
        self.priv_optimizer = optim.SGD(
            self.priv_head.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        self.priv_scheduler = optim.lr_scheduler.MultiStepLR(
            self.priv_optimizer,
            milestones=[self.stone1, self.stone2],
            gamma=self.step_gamma,
        )
        print(
            f"[l-v2] Initialized server-local Privacy Head T_priv({in_dim}->{self.num_classes}, cond={self.cond_priv}) | "
            f"coupled k in [{self.k_min}, {self.k_max}], eta in [{self.eta_min:.2f}, {self.eta_max:.2f}], "
            f"beta={self.beta}, gd={self.grad_damp}, gn={self.grad_noise}, anchor={self.active_anchor}"
        )

    def _ensure_act_head(self, emb_dim: int, device: torch.device) -> None:
        if self.act_head is not None:
            return
        self.act_head = _PrivacyAuxHead(emb_dim, self.num_classes).to(device)
        self.act_optimizer = optim.SGD(
            self.act_head.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        self.act_scheduler = optim.lr_scheduler.MultiStepLR(
            self.act_optimizer,
            milestones=[self.stone1, self.stone2],
            gamma=self.step_gamma,
        )
        print(
            f"[l-v2] Initialized server-local Active Anchor Head T_act({emb_dim}->{self.num_classes}) "
            f"with lambda_B={self.active_anchor}"
        )

    def compute_aux_loss(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        hard_target: torch.Tensor,
        effective_target: torch.Tensor,
        logits: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Active-branch anti-starvation anchor loss on emb_b only (0 bits leak to emb_a)."""
        if self.active_anchor <= 0.0 or emb_b is None:
            return None
        # Only active on Dual-Head path (when top_model is used, i.e., effective_target is 1D hard labels)
        if effective_target.dim() != 1:
            return None
        self._ensure_act_head(emb_b.size(1), emb_b.device)
        self.act_head.train(mode=True)
        self.act_optimizer.zero_grad()
        logits_act = self.act_head(emb_b)
        self._act_step_pending = True
        return self.active_anchor * self.act_criterion(logits_act, hard_target)

    @staticmethod
    def _compute_passive_dependency_risk(
        emb_a: Optional[torch.Tensor],
        emb_b: Optional[torch.Tensor],
        top_model,
        use_top_model: bool,
    ) -> Optional[torch.Tensor]:
        """Compute normalized Jensen-Shannon divergence JS(p_full || p_active) / ln(2) in [0, 1]."""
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
            return torch.clamp(js / math.log(2.0), 0.0, 1.0)

    def _compute_coupled_k_eps(
        self, risk: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Coupled (k_i, eps_i) law: eps_i = eta_i * (k_i - 1) / k_i.

        Guarantees true k_i-anonymity where larger k_i strictly increases entropy
        (1 - eps_i >= eps_i / (k_i - 1), reaching exact uniform 1/k_i when eta_i = 1.0).
        """
        k_float = self.k_min + risk * (self.k_max - self.k_min)
        k_i = torch.floor(k_float + 0.5).long().clamp(self.k_min, self.k_max)
        eta_i = self.eta_min + risk * (self.eta_max - self.eta_min)
        eps_i = eta_i * (k_i.float() - 1.0) / k_i.float()
        return k_i, eps_i

    def _build_coupled_soft_labels(
        self,
        probs: torch.Tensor,
        hard_targets: torch.Tensor,
        k_i: torch.Tensor,
        eps_i: torch.Tensor,
    ) -> torch.Tensor:
        """Build high-entropy coupled k_i-anonymous soft targets for Privacy Head / DLI."""
        bs, num_classes = probs.shape
        device = probs.device
        row_idx = torch.arange(bs, device=device)

        masked_probs = probs.clone()
        masked_probs[row_idx, hard_targets] = -1.0
        sorted_vals, sorted_idx = torch.sort(masked_probs, dim=1, descending=True)

        other_k = (k_i - 1).clamp_min(1)
        col_pos = torch.arange(num_classes, device=device).unsqueeze(0)
        mask_other = col_pos < other_k.unsqueeze(1)

        kept_vals = sorted_vals.clamp_min(0.0) * mask_other.float()
        val_sum = kept_vals.sum(dim=1, keepdim=True)
        uniform_other = mask_other.float() / other_k.float().unsqueeze(1)
        teacher_other = torch.where(
            val_sum > 1e-12, kept_vals / val_sum.clamp_min(1e-12), uniform_other
        )
        # Blend heavily toward uniform among top-(k_i - 1) teacher neighbors so no single
        # decoy dominates and exact 1/k_i uniformity is approached cleanly when eta_i -> 1.0
        alpha_eff = max(self.alpha, 0.85)
        blended_other = (1.0 - alpha_eff) * teacher_other + alpha_eff * uniform_other

        # Never let any decoy exceed true class weight 1 - eps_i
        true_mass = (1.0 - eps_i).unsqueeze(1)
        max_other = (eps_i.unsqueeze(1) * blended_other).max(dim=1, keepdim=True).values
        blended_other = torch.where(max_other > true_mass + 1e-6, uniform_other, blended_other)

        soft = torch.zeros_like(probs)
        soft.scatter_(1, sorted_idx, eps_i.unsqueeze(1) * blended_other * mask_other.float())
        soft[row_idx, hard_targets] = 1.0 - eps_i
        return soft

    def _compute_dual_view_soft_targets(
        self,
        x_b: torch.Tensor,
        hard_target: torch.Tensor,
        emb_a: Optional[torch.Tensor] = None,
        emb_b: Optional[torch.Tensor] = None,
        top_model=None,
        use_top_model: bool = True,
        sample_indices=None,
    ) -> torch.Tensor:
        probs, margin = self._compute_teacher_probs_and_margin(x_b, sample_indices=sample_indices)
        r_a = self._normalize_active_margin(margin)
        r_b = self._compute_passive_dependency_risk(emb_a, emb_b, top_model, use_top_model)
        self._last_passive_risk = r_b

        if r_b is not None:
            # Amplify passive risk so high JS divergence rapidly pushes (k_i, eta_i) to max anonymity
            r_b_boosted = torch.clamp(r_b * 2.0, 0.0, 1.0)
            risk = torch.clamp(self.beta * r_b_boosted + (1.0 - self.beta) * r_a, 0.0, 1.0)
        else:
            risk = r_a

        k_i, eps_i = self._compute_coupled_k_eps(risk)
        return self._build_coupled_soft_labels(probs, hard_target, k_i, eps_i)

    def transform_labels(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        target: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Used directly when `use_top_model=False` (DLI). When `use_top_model=True`,
        VflFramework uses hard `target` on `T_main` and calls `compute_passive_grad`."""
        if self.teacher is None:
            raise RuntimeError("Lv2Defense.prepare() must be called before training.")
        if kwargs.get("use_top_model", True):
            return target
        return self._compute_dual_view_soft_targets(
            x_b=x_b,
            hard_target=target,
            emb_a=kwargs.get("emb_a", None),
            emb_b=kwargs.get("emb_b", None),
            top_model=kwargs.get("top_model", None),
            use_top_model=False,
            sample_indices=kwargs.get("sample_indices", None),
        )

    def compute_passive_grad(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        hard_target: torch.Tensor,
        top_model=None,
        use_top_model: bool = True,
        sample_indices=None,
    ) -> torch.Tensor:
        """Server-local Privacy Head forward/backward producing k-anonymous `grad_a`."""
        if self.teacher is None:
            raise RuntimeError("Lv2Defense.prepare() must be called before training.")

        # Step Active Anchor Head T_act whose gradients were just populated by loss_framework.backward()
        if self._act_step_pending and self.act_optimizer is not None:
            self.act_optimizer.step()
            self._act_step_pending = False

        in_dim = (emb_a.size(1) + emb_b.size(1)) if (self.cond_priv and emb_b is not None) else emb_a.size(1)
        self._ensure_priv_head(in_dim, emb_a.device)
        q_priv = self._compute_dual_view_soft_targets(
            x_b=x_b,
            hard_target=hard_target,
            emb_a=emb_a,
            emb_b=emb_b,
            top_model=top_model,
            use_top_model=use_top_model,
            sample_indices=sample_indices,
        )

        self.priv_head.train(mode=True)
        ea_var = emb_a.detach().clone().requires_grad_(True)
        if self.cond_priv and emb_b is not None:
            eb_ctx = emb_b.detach()
            if self.priv_eb_drop > 0.0:
                eb_ctx = F.dropout(eb_ctx, p=self.priv_eb_drop, training=True)
            priv_in = torch.cat([ea_var, eb_ctx], dim=1)
        else:
            priv_in = ea_var
        logits_priv = self.priv_head(priv_in)
        loss_priv = self.priv_criterion(logits_priv, q_priv)
        self.priv_optimizer.zero_grad()
        loss_priv.backward()
        self.priv_optimizer.step()
        return ea_var.grad.detach()

    def protect_gradients(
        self,
        grad_a: torch.Tensor,
        grad_b: torch.Tensor,
        hard_target: torch.Tensor,
        emb_a: Optional[torch.Tensor] = None,
        emb_b: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Asymmetric anti-AMC protection on passive gradient `grad_a` only.

        Combines risk-guided damping, active-relative gradient norm capping (prevents
        gradient-scale domination), and relative directional noise, while leaving
        Active Party gradient `grad_b` 100% untouched.
        """
        if self.grad_damp <= 0.0 and self.grad_noise <= 0.0:
            return grad_a, grad_b

        if self._last_passive_risk is not None and self._last_passive_risk.size(0) == grad_a.size(0):
            r_b = torch.clamp(self._last_passive_risk.to(grad_a.device) * 2.0, 0.0, 1.0)
        else:
            gnorm = grad_a.detach().flatten(1).norm(p=2, dim=1)
            r_b = gnorm / gnorm.max().clamp_min(1e-8)

        view_shape = [grad_a.size(0)] + [1] * (grad_a.dim() - 1)
        r_view = r_b.view(*view_shape)

        protected_a = grad_a
        if self.grad_damp > 0.0:
            damp_scale = (1.0 - self.grad_damp * r_view).clamp_min(0.2)
            protected_a = protected_a * damp_scale
            # Active-relative per-sample norm cap so passive gradient never overwhelms active branch
            norm_a = protected_a.detach().flatten(1).norm(p=2, dim=1).clamp_min(1e-8)
            norm_b = grad_b.detach().flatten(1).norm(p=2, dim=1).clamp_min(1e-8)
            cap = torch.clamp(norm_b / norm_a, max=1.0).view(*view_shape)
            protected_a = protected_a * cap

        if self.grad_noise > 0.0:
            flat_norm = protected_a.detach().flatten(1).norm(p=2, dim=1).view(*view_shape)
            noise = torch.randn_like(protected_a)
            noise_norm = noise.flatten(1).norm(p=2, dim=1).clamp_min(1e-8).view(*view_shape)
            unit_noise = noise / noise_norm
            protected_a = protected_a + (self.grad_noise * r_view) * flat_norm * unit_noise

        return protected_a, grad_b

    def on_epoch_end(self, epoch: int, framework) -> None:
        if self.priv_scheduler is not None:
            self.priv_scheduler.step()
        if self.act_scheduler is not None:
            self.act_scheduler.step()

    def tag(self) -> str:
        base = (
            f"_lv2dh-k={self.k_min}-{self.k_max}"
            f"-eta={self.eta_min}-{self.eta_max}"
            f"-b={self.beta}-gd={self.grad_damp}-gn={self.grad_noise}"
        )
        if self.active_anchor > 0.0:
            base += f"-aa={self.active_anchor}"
        if self.cond_priv:
            base += f"-cp={self.priv_eb_drop}"
        return base
