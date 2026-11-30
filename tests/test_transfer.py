"""Tests for init_from: start a new run from a checkpoint's weights only (feature 003)."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from mario_ppo.model import ActorCritic
from mario_ppo.train import check_start_options, load_config, load_init_weights
from mario_ppo.wrappers import ACTION_SETS

DEFAULT_CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
DEVICE = torch.device("cpu")


def _cfg(*overrides):
    return load_config(["--config", DEFAULT_CONFIG, *overrides])


def _model(cfg_dict, seed):
    torch.manual_seed(seed)
    n_actions = len(ACTION_SETS[cfg_dict["env"]["actions"]])
    return ActorCritic(n_actions, in_channels=cfg_dict["env"]["frame_stack"], **cfg_dict.get("model", {}))


def _save_checkpoint(path, cfg_dict, seed=0, global_step=5001216):
    """Checkpoint with the same keys as checkpoint() in mario_ppo/train.py."""
    model = _model(cfg_dict, seed)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-4)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "global_step": global_step, "config": cfg_dict}, path)
    return model


def test_load_copies_all_weights(tmp_path):
    cfg_dict = OmegaConf.to_container(_cfg("level=1-1"), resolve=True)
    source = _save_checkpoint(tmp_path / "ck.pt", cfg_dict, seed=0)
    target_dict = OmegaConf.to_container(_cfg("level=2-1"), resolve=True)
    target = _model(target_dict, seed=123)
    assert not all(torch.equal(a, b) for a, b in zip(source.state_dict().values(), target.state_dict().values()))

    load_init_weights(target, tmp_path / "ck.pt", target_dict, DEVICE)

    src, dst = source.state_dict(), target.state_dict()
    assert src.keys() == dst.keys()
    for k in src:
        assert torch.equal(src[k], dst[k]), k


def test_optimizer_state_is_untouched(tmp_path):
    cfg_dict = OmegaConf.to_container(_cfg(), resolve=True)
    _save_checkpoint(tmp_path / "ck.pt", cfg_dict)
    model = _model(cfg_dict, seed=1)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-4)

    load_init_weights(model, tmp_path / "ck.pt", cfg_dict, DEVICE)

    assert len(opt.state) == 0
    assert opt.param_groups[0]["lr"] == 2.5e-4


def test_rejects_different_action_set(tmp_path):
    source_dict = OmegaConf.to_container(_cfg("env.actions=right_only"), resolve=True)
    _save_checkpoint(tmp_path / "ck.pt", source_dict)
    target_dict = OmegaConf.to_container(_cfg("env.actions=simple"), resolve=True)
    target = _model(target_dict, seed=1)

    with pytest.raises(ValueError, match="actions"):
        load_init_weights(target, tmp_path / "ck.pt", target_dict, DEVICE)


def test_rejects_different_frame_stack(tmp_path):
    source_dict = OmegaConf.to_container(_cfg("env.frame_stack=2"), resolve=True)
    _save_checkpoint(tmp_path / "ck.pt", source_dict)
    target_dict = OmegaConf.to_container(_cfg(), resolve=True)
    target = _model(target_dict, seed=1)

    with pytest.raises(ValueError, match="frame_stack"):
        load_init_weights(target, tmp_path / "ck.pt", target_dict, DEVICE)


def test_init_from_and_resume_together_is_rejected():
    cfg = _cfg("init_from=a.pt", "resume=b.pt")
    with pytest.raises(ValueError, match="init_from"):
        check_start_options(cfg)


def test_single_or_no_start_option_is_accepted():
    for overrides in [(), ("init_from=a.pt",), ("resume=b.pt",)]:
        check_start_options(_cfg(*overrides))
