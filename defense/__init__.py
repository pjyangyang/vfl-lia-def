import importlib.util
import os

from .base import DefenseBase, NoDefense
from .registry import (
    DEFENSE_REGISTRY,
    register_defense,
    build_defense,
    list_defenses,
    add_defense_args,
)


def _discover_defense_plugins() -> None:
    """Auto-discover `defense/<method_dir>/defense.py` plugins.

    Supports any directory name (including hyphens such as `L-v1`, `KDk`, `dCor`, etc.).
    """
    root = os.path.dirname(os.path.abspath(__file__))
    for entry in sorted(os.listdir(root)):
        subdir = os.path.join(root, entry)
        plugin_file = os.path.join(subdir, "defense.py")
        if not (os.path.isdir(subdir) and os.path.isfile(plugin_file)):
            continue
        safe_mod_name = "defense_plugin_" + "".join(
            ch if (ch.isalnum() or ch == "_") else "_" for ch in entry
        )
        spec = importlib.util.spec_from_file_location(safe_mod_name, plugin_file)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


_discover_defense_plugins()

__all__ = [
    "DefenseBase",
    "NoDefense",
    "DEFENSE_REGISTRY",
    "register_defense",
    "build_defense",
    "list_defenses",
    "add_defense_args",
]
