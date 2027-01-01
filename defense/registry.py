"""Defense plugin registry and unified CLI argument definitions."""

from typing import Dict, List, Type
from .base import DefenseBase, NoDefense

DEFENSE_REGISTRY: Dict[str, Type[DefenseBase]] = {
    "none": NoDefense,
}


def register_defense(name: str):
    """Class decorator to register a defense plugin by name."""
    key = name.lower()

    def decorator(cls: Type[DefenseBase]):
        cls.name = key
        DEFENSE_REGISTRY[key] = cls
        return cls

    return decorator


def list_defenses() -> List[str]:
    return sorted(DEFENSE_REGISTRY.keys())


def build_defense(name: str, args) -> DefenseBase:
    key = (name or "none").lower()
    if key not in DEFENSE_REGISTRY:
        raise ValueError(
            f"Unknown defense '{name}'. Available defenses: {list_defenses()}"
        )
    return DEFENSE_REGISTRY[key](args)


def add_defense_args(parser) -> None:
    """Register unified plugin defense arguments on an argparse.ArgumentParser."""
    group = parser.add_argument_group("Defense Plugin Options (defense/)")
    group.add_argument(
        "--defense",
        type=str,
        default="none",
        help="Defense plugin name registered in defense/ (e.g., none, kdk, dcor, ...)",
    )
    # KDk (Neurocomputing 2025) parameters — defaults match Table 4/7/8 (PMC/DLI: k=3, eps=0.45; pass eps=0.50 for AMC)
    group.add_argument(
        "--kdk-k",
        type=int,
        default=3,
        help="KDk k-anonymity parameter (paper Table 4/5/7/8 default: 3 for CIFAR-10/CINIC-10/CIFAR-100/Yahoo, 2 for Criteo)",
    )
    group.add_argument(
        "--kdk-epsilon",
        type=float,
        default=0.45,
        help="KDk soft-label epsilon (paper Table 4/7 default: 0.45 for CIFAR-10/CINIC-10 PMC & DLI; Table 5: 0.50 for AMC)",
    )
    group.add_argument(
        "--kdk-teacher-epochs",
        type=int,
        default=20,
        help="KDk local teacher training epochs on active party features x_b (author default: 20, Yahoo: 10)",
    )
    group.add_argument(
        "--kdk-teacher-lr",
        type=float,
        default=1e-4,
        help="KDk local teacher Adam learning rate (author default: 1e-4)",
    )
    group.add_argument(
        "--kdk-teacher-pretrained",
        type=str,
        default="True",
        help="Whether to use ImageNet pretrained ResNet-50 for KDk image teacher (True/False)",
    )
    group.add_argument(
        "--kdk-teacher-dir",
        type=str,
        default="./saved_experiment_results/teacher_models",
        help="Directory to save/load trained KDk local teacher models",
    )
    # L-v1 Single-Head Adaptive Soft-Label Defense parameters (compact k in [3, 4] avoids big-k dilution)
    group.add_argument(
        "--lv-k-min",
        type=int,
        default=3,
        help="L-v1 minimum candidate class count k_min (default: 3)",
    )
    group.add_argument(
        "--lv-k-max",
        type=int,
        default=4,
        help="L-v1 maximum candidate class count k_max (default: 4 to avoid single-head dilution)",
    )
    group.add_argument(
        "--lv-eps-min",
        type=float,
        default=0.42,
        help="L-v1 minimum softening strength eps_min (default: 0.42)",
    )
    group.add_argument(
        "--lv-eps-max",
        type=float,
        default=0.58,
        help="L-v1 maximum softening strength eps_max (default: 0.58, centered around KDk paper 0.45..0.50)",
    )
    group.add_argument(
        "--lv-temp",
        type=float,
        default=3.0,
        help="L-v1/L-v2 temperature scaling tau on Teacher logits to prevent margin saturation",
    )
    group.add_argument(
        "--lv-alpha",
        type=float,
        default=0.8,
        help="L-v1/L-v2 uniform-mixing weight alpha among non-target top-(k-1) classes (0=pure teacher, 1=pure uniform)",
    )
    group.add_argument(
        "--lv-norm-risk",
        type=str,
        default="True",
        help="L-v1/L-v2 quantile-normalize teacher margin risk to [0, 1] using train set stats (True/False)",
    )
    group.add_argument(
        "--lv1-mode",
        type=str,
        default="anchored",
        choices=["anchored", "raw"],
        help="L-v1 soft-label formula: 'anchored' (fixed: true label anchored) or 'raw' (original diagram formula for ablation)",
    )
    # L-v2 Dual-Head Decoupled Coupled-(k, eta) Adaptive Defense parameters
    group.add_argument(
        "--lv2-k-min",
        type=int,
        default=3,
        help="L-v2 minimum k-anonymity cluster size k_min (default: 3)",
    )
    group.add_argument(
        "--lv2-k-max",
        type=int,
        default=6,
        help="L-v2 maximum k-anonymity cluster size k_max (default: 6; coupled with eta*(k-1)/k so larger k strictly raises privacy)",
    )
    group.add_argument(
        "--lv2-eta-min",
        type=float,
        default=0.96,
        help="L-v2 minimum k-anonymity tightness eta_min in (0, 1]: eps_priv = eta * (k - 1) / k",
    )
    group.add_argument(
        "--lv2-eta-max",
        type=float,
        default=1.00,
        help="L-v2 maximum k-anonymity tightness eta_max in (0, 1]: 1.0 gives exact uniform 1/k anonymity on high-risk samples",
    )
    group.add_argument(
        "--lv2-beta",
        type=float,
        default=0.6,
        help="L-v2 fusion weight beta on passive-dependency leakage risk r_B: r = beta * r_B + (1 - beta) * r_A",
    )
    group.add_argument(
        "--lv2-grad-damp",
        type=float,
        default=0.40,
        help="L-v2 anti-AMC passive gradient damping & norm-balance factor (0 disables damping)",
    )
    group.add_argument(
        "--lv2-grad-noise",
        type=float,
        default=0.25,
        help="L-v2 risk-scaled relative directional noise sigma_g on passive gradient (0 disables noise)",
    )
    group.add_argument(
        "--lv2-active-anchor",
        type=float,
        default=0.5,
        help="L-v2 active-branch auxiliary anchor loss weight lambda_B on T_act(emb_b) to prevent active starvation under AMC (0 disables)",
    )
    group.add_argument(
        "--lv2-cond-priv",
        type=str,
        default="True",
        help="Condition L-v2 Privacy Head on detached active embedding T_priv(H_A, sg(H_B)) to eliminate top-k support-set fingerprinting (True/False)",
    )
    group.add_argument(
        "--lv2-priv-eb-drop",
        type=float,
        default=0.2,
        help="Dropout probability on sg(H_B) inside conditional Privacy Head T_priv(H_A, sg(H_B)) to prevent passive bm_a collapse",
    )
