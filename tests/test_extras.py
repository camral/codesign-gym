"""Per-family pip extras: every registered env maps to an extra in pyproject.toml, and make() names it when a dependency is missing."""

import tomllib
from pathlib import Path

import pytest

import codesign_gym as cg
from codesign_gym.registry import EXTRAS, REGISTRY

PYPROJECT = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
OPTIONAL = PYPROJECT["project"]["optional-dependencies"]


def _package(path: str) -> str:
    return ".".join(path.split(":")[0].split(".")[:2])


def test_every_registered_env_has_an_extra():
    missing = sorted({_package(path) for path, _ in REGISTRY.values()} - set(EXTRAS))
    assert not missing, f"add these env packages to registry.EXTRAS: {missing}"


def test_every_extra_exists_and_all_covers_them():
    assert set(EXTRAS.values()) <= set(OPTIONAL)
    (all_spec,) = OPTIONAL["all"]
    included = set(all_spec.split("[", 1)[1].rstrip("]").split(","))
    assert set(EXTRAS.values()) | {"render3d"} <= included


def test_base_install_is_the_core_api_only():
    assert sorted(dep.split(">")[0] for dep in PYPROJECT["project"]["dependencies"]) == ["gymnasium", "numpy"]


def test_make_names_the_missing_extra(monkeypatch):
    def _missing(path):
        raise ModuleNotFoundError("No module named 'mujoco'", name="mujoco")

    monkeypatch.setattr(cg, "_lazy_import", _missing)
    with pytest.raises(ModuleNotFoundError, match=r"HalfCheetah-v4 needs the 'mujoco' extra .*pip install 'codesign-gym\[mujoco\]'"):
        cg.make_vec("HalfCheetah-v4", 1)


def test_make_keeps_errors_from_our_own_modules(monkeypatch):
    def _broken(path):
        raise ModuleNotFoundError("No module named 'envs.half_cheetah.nope'", name="envs.half_cheetah.nope")

    monkeypatch.setattr(cg, "_lazy_import", _broken)
    with pytest.raises(ModuleNotFoundError, match="envs.half_cheetah.nope"):
        cg.make_vec("HalfCheetah-v4", 1)
