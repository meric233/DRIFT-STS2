from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from spire.train import TrainConfig, build, check_critic


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/smoke-ironclad-teacher-v0115.json"
SILENT_CONFIG = ROOT / "configs/smoke-silent-teacher-v0115.json"


def test_private_teacher_requires_an_explicit_training_hidden_host(monkeypatch) -> None:
    monkeypatch.chdir(ROOT / "third_party/spirenet/py")
    cfg = build(TrainConfig, json.loads(CONFIG.read_text()))
    check_critic(cfg)
    assert cfg.hosts.real_config.endswith("linux_teacher.toml")

    public_host = replace(cfg.hosts, real_config="configs/hosts/linux.toml")
    with pytest.raises(AssertionError, match="--training-hidden"):
        check_critic(replace(cfg, hosts=public_host))


def test_public_host_launch_spec_does_not_enable_hidden_state() -> None:
    text = (ROOT / "third_party/spirenet/py/configs/hosts/linux.toml").read_text()
    assert "--training-hidden" not in text
    teacher = (ROOT / "third_party/spirenet/py/configs/hosts/linux_teacher.toml").read_text()
    assert '"--serve", "--training-hidden"' in teacher


def test_silent_private_teacher_config_is_valid(monkeypatch) -> None:
    monkeypatch.chdir(ROOT / "third_party/spirenet/py")
    cfg = build(TrainConfig, json.loads(SILENT_CONFIG.read_text()))
    check_critic(cfg)
    assert cfg.run_name == "drift-smoke-silent-teacher-v0115"
    assert cfg.model.config().private_tokens == 192
