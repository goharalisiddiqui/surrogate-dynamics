"""Guard test verifying that registered surrogate_dynamics plugins are documented in module READMEs."""

from pathlib import Path

import pytest
from collective_encoder.common import registry

import surrogate_dynamics  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "surrogate_dynamics"

KIND_TO_README = {
    "models": PKG_ROOT / "propagators" / "README.md",
    "datasets": PKG_ROOT / "datasets" / "README.md",
    "datamodules": PKG_ROOT / "datamodules" / "README.md",
    "datareaders": PKG_ROOT / "datareaders" / "README.md",
    "dataanalysers": PKG_ROOT / "dataanalysers" / "README.md",
    "testplotters": PKG_ROOT / "testplotters" / "README.md",
    "likelihoods": PKG_ROOT / "likelihoods" / "README.md",
}


def _sd_plugins_by_kind():
    entries = []
    for kind, readme_path in KIND_TO_README.items():
        for name in registry.available(kind):
            entry = registry._REGISTRY[kind][name]
            src = getattr(entry, "source", "")
            if isinstance(src, str) and src.startswith("surrogate_dynamics."):
                entries.append((kind, name, readme_path))
    return entries


@pytest.mark.unit
@pytest.mark.parametrize("kind,name,readme_path", _sd_plugins_by_kind())
def test_registered_plugin_documented_in_module_readme(
    kind: str, name: str, readme_path: Path
) -> None:
    """Every plugin registered by surrogate_dynamics must appear in its module README.md."""
    assert readme_path.is_file(), f"Missing module README: {readme_path}"
    content = readme_path.read_text(encoding="utf-8")
    assert name in content, (
        f"Registered {kind} plugin '{name}' is not documented in {readme_path}"
    )
