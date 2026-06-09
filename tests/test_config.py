from __future__ import annotations

from pathlib import Path

from materialdft import config


def _clear_vasp_env(monkeypatch) -> None:
    for key in ("MaterialDFT_VASP_BIN", "VASP_STD_BIN"):
        monkeypatch.delenv(key, raising=False)


def test_default_vasp_bin_prefers_explicit_absolute_path(monkeypatch, tmp_path: Path) -> None:
    _clear_vasp_env(monkeypatch)
    target = (tmp_path / "vasp_std").resolve()
    monkeypatch.setenv("MaterialDFT_VASP_BIN", str(target))

    resolved = config.default_vasp_bin()
    assert resolved == target


def test_default_vasp_bin_resolves_named_binary_from_env(monkeypatch) -> None:
    _clear_vasp_env(monkeypatch)
    monkeypatch.setenv("MaterialDFT_VASP_BIN", "vasp_custom")

    def _fake_which(name: str) -> str | None:
        if name == "vasp_custom":
            return "/opt/vasp/bin/vasp_custom"
        return None

    monkeypatch.setattr(config.shutil, "which", _fake_which)
    assert config.default_vasp_bin() == Path("/opt/vasp/bin/vasp_custom")


def test_default_vasp_bin_uses_path_lookup_when_env_is_unset(monkeypatch) -> None:
    _clear_vasp_env(monkeypatch)
    monkeypatch.setattr(config.shutil, "which", lambda name: "/usr/bin/vasp_std" if name == "vasp_std" else None)

    assert config.default_vasp_bin() == Path("/usr/bin/vasp_std")


def test_default_vasp_bin_falls_back_to_name_when_not_found(monkeypatch) -> None:
    _clear_vasp_env(monkeypatch)
    monkeypatch.setattr(config.shutil, "which", lambda name: None)

    assert config.default_vasp_bin() == Path("vasp_std")
