"""Base interface for all VFL label inference defense plugins.

Every defense method (KDk, dCor, MID, CoAE, Marvell, or custom methods)
inherits from `DefenseBase` and overrides only the hook(s) it needs:
  1. `prepare(...)`           : Offline/pre-training setup (e.g., KDk Teacher, CoAE pretraining)
  2. `transform_labels(...)`  : Label-level obfuscation (e.g., KDk soft labels, CoAE, Label Smoothing)
  3. `compute_aux_loss(...)`  : Embedding/representation regularization (e.g., dCor, MID)
  4. `protect_gradients(...)` : Gradient perturbation/compression (e.g., DP, GC, Marvell, Multistep)
  5. `on_epoch_end(...)`      : Optional end-of-epoch state update / logging
"""

from typing import Callable, Optional, Tuple
import torch


class DefenseBase:
    """Standard 4-hook defense interface for Vertical Federated Learning."""

    name: str = "base"

    def __init__(self, args):
        self.args = args

    def prepare(
        self,
        train_loader,
        val_loader,
        split_data_fn: Callable,
        device: torch.device,
    ) -> None:
        """Called once before VFL training starts."""
        return None

    def transform_labels(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        target: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Optionally transform ground-truth hard labels into soft/obfuscated targets
        for Top Model loss computation.

        Optional kwargs provided by VflFramework:
          emb_a, emb_b, top_model, use_top_model, sample_indices.

        Note: Ground-truth `target` is still kept separately by VflFramework for
        accurate DLI evaluation and logging.
        """
        return target

    def uses_decoupled_passive_grad(self) -> bool:
        """Return True if this defense decouples Top Model utility training (hard labels)
        from Passive Party privacy backpropagation via `compute_passive_grad(...)`.
        """
        return False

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
    ) -> Optional[torch.Tensor]:
        """Optional hook for dual-head decoupled defenses (e.g., L-v2).

        When `uses_decoupled_passive_grad()` is True and `use_top_model` is True,
        VflFramework updates `top_model` and Active `bm_b` using `emb_a.detach()`
        with hard labels (zero hard-label gradient leakage to Passive Party), and
        calls this method to obtain the privacy-protected gradient `grad_a` sent
        back to Passive `bm_a`.
        """
        return None

    def compute_aux_loss(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        hard_target: torch.Tensor,
        effective_target: torch.Tensor,
        output_framework: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Optionally return a scalar auxiliary loss added to the VFL framework loss
        before backward propagation (e.g., dCor, MID).
        """
        return None

    def protect_gradients(
        self,
        grad_a: torch.Tensor,
        grad_b: torch.Tensor,
        hard_target: torch.Tensor,
        emb_a: Optional[torch.Tensor] = None,
        emb_b: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Optionally perturb, clip, sparsify, or quantize gradients sent from
        the active party (top model) back to bottom models.
        """
        return grad_a, grad_b

    def on_epoch_end(self, epoch: int, framework) -> None:
        """Optional hook called at the end of each training epoch."""
        return None

    def tag(self) -> str:
        """Suffix appended to saved checkpoint and log filenames."""
        return f"_{self.name}"


class NoDefense(DefenseBase):
    """Pass-through defense preserving exact baseline behavior and filenames."""

    name: str = "none"

    def tag(self) -> str:
        return ""
