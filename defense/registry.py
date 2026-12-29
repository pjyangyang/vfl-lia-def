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
    # KDk (Neurocomputing 2025) parameters
    group.add_argument(
        "--kdk-k",
        type=int,
        default=4,
        help="KDk k-anonymity parameter (number of non-zero classes in soft labels; paper default varies by dataset, e.g. 4 for 10-class)",
    )
    group.add_argument(
        "--kdk-epsilon",
        type=float,
        default=0.65,
        help="KDk soft-label epsilon: true label gets (1 - epsilon), top-(k-1) others share epsilon (author code default: 0.65)",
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
    # L-v1 & L-v2 Adaptive Soft-Label Defense parameters
    group.add_argument(
        "--lv-k-min",
        type=int,
        default=2,
        help="L-v1/L-v2 minimum candidate class count k_min",
    )
    group.add_argument(
        "--lv-k-max",
        type=int,
        default=6,
        help="L-v1/L-v2 maximum candidate class count k_max",
    )
    group.add_argument(
        "--lv-eps-min",
        type=float,
        default=0.45,
        help="L-v1/L-v2 minimum softening strength eps_min",
    )
    group.add_argument(
        "--lv-eps-max",
        type=float,
        default=0.75,
        help="L-v1/L-v2 maximum softening strength eps_max",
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
        default=0.5,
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
    group.add_argument(
        "--lv2-beta",
        type=float,
        default=0.6,
        help="L-v2 fusion weight beta on passive-dependency leakage risk r_B: r = beta * r_B + (1 - beta) * r_A",
    )
    group.add_argument(
        "--lv2-grad-damp",
        type=float,
        default=0.25,
        help="L-v2 anti-AMC passive gradient damping factor lambda_g (0 disables damping)",
    )
    group.add_argument(
        "--lv2-grad-noise",
        type=float,
        default=0.15,
        help="L-v2 risk-scaled relative directional noise sigma_g on passive gradient (0 disables noise)",
    )
