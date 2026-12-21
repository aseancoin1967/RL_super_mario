"""Kiểm tra các tùy chọn kiến trúc của ActorCritic dùng cho loạt thí nghiệm thử mạng (feature 007).

Yêu cầu chính: giá trị mặc định phải cho đúng mạng cũ (cùng tên tham số, cùng số tham số, cùng trọng số khởi tạo),
để các checkpoint đã nộp vẫn nạp được và evaluate.py chấm như trước.
"""
from pathlib import Path

import pytest
import torch

from mario_ppo.model import ActorCritic

LEGACY_KEYS = ["body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias", "body.4.weight", "body.4.bias",
               "body.7.weight", "body.7.bias", "policy.weight", "policy.bias", "value.weight", "value.bias"]
SUBMITTED = Path("runs/1-1/baseline-s1/checkpoints/step_005001216.pt")


def _obs(batch=4, c=4, size=84, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (batch, c, size, size), dtype=torch.uint8, generator=g)


def _n_params(model):
    return sum(p.numel() for p in model.parameters())


def test_default_is_the_legacy_network():
    model = ActorCritic(n_actions=7)
    assert list(model.state_dict().keys()) == LEGACY_KEYS
    assert _n_params(model) == 1_688_232


def test_default_initial_weights_unchanged_for_same_seed():
    # Mặc định phải tiêu thụ bộ sinh ngẫu nhiên y như trước: cùng seed -> cùng trọng số khởi tạo.
    torch.manual_seed(123)
    a = ActorCritic(n_actions=7)
    torch.manual_seed(123)
    b = ActorCritic(n_actions=7, arch="nature", hidden=512, shared=True, obs_size=84)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb), ka


@pytest.mark.skipif(not SUBMITTED.exists(), reason="không có checkpoint 1-1 đã nộp trên máy này")
def test_submitted_checkpoint_still_loads_strictly():
    ck = torch.load(SUBMITTED, map_location="cpu", weights_only=False)
    model = ActorCritic(n_actions=7, **ck["config"].get("model", {}))
    model.load_state_dict(ck["model"])  # strict=True mặc định


VARIANTS = [
    dict(hidden=128), dict(hidden=1024),
    dict(shared=False),
    dict(arch="impala"), dict(arch="mlp"),
    dict(layer_norm=True), dict(activation="gelu"), dict(activation="tanh"), dict(activation="silu"),
    dict(activation="leaky_relu"),
    dict(policy_gain=1.0),
    dict(crop_hud=12), dict(frame_diff=True),
    dict(coord_conv=True),
    dict(arch="impala", impala_scale=2),
    dict(arch="impala", res_gain=0.2),
    dict(spatial_attn=True),
    dict(arch="impala", spatial_attn=True, layer_norm=True, coord_conv=True),
]


@pytest.mark.parametrize("kw", VARIANTS, ids=lambda kw: ",".join(f"{k}={v}" for k, v in kw.items()))
def test_variant_keeps_forward_and_act_interface(kw):
    torch.manual_seed(0)
    model = ActorCritic(n_actions=7, **kw)
    obs = _obs()
    logits, value = model(obs)
    assert logits.shape == (4, 7) and value.shape == (4,)
    action, logp, v = model.act(obs)
    assert action.shape == (4,) and action.dtype == torch.long and not logp.requires_grad
    (logits.logsumexp(-1).mean() + value.pow(2).mean()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@pytest.mark.parametrize("c,size", [(1, 84), (2, 84), (8, 84), (4, 64), (4, 96), (4, 128)])
def test_other_frame_counts_and_image_sizes(c, size):
    model = ActorCritic(n_actions=7, in_channels=c, obs_size=size)
    logits, value = model(_obs(c=c, size=size))
    assert logits.shape == (4, 7) and value.shape == (4,)


def test_parameter_counts_follow_the_architecture():
    assert _n_params(ActorCritic(7, hidden=128)) == 480_552
    assert _n_params(ActorCritic(7, obs_size=96)) == 2_179_752
    assert _n_params(ActorCritic(7, shared=False)) == 3_372_360


def test_shared_false_uses_separate_bodies():
    model = ActorCritic(n_actions=7, shared=False)
    assert model.value_body is not model.body
    obs = _obs()
    logits, _ = model(obs)
    logits.sum().backward()
    assert all(p.grad is None for p in model.value_body.parameters())  # actor không chạm thân của critic


def test_small_policy_gain_gives_near_uniform_start_but_gain_one_does_not_have_to():
    torch.manual_seed(0)
    probs = torch.softmax(ActorCritic(7)(_obs(batch=32))[0], -1)
    assert float((probs - 1 / 7).abs().max()) < 0.05


def test_frame_diff_and_crop_change_only_what_the_network_sees():
    obs = _obs()
    assert ActorCritic(7, frame_diff=True)(obs)[0].shape == (4, 7)
    full = ActorCritic(7)
    cropped = ActorCritic(7, crop_hud=12)
    assert _n_params(cropped) < _n_params(full)  # ít hàng ảnh hơn -> lớp ẩn nhỏ hơn


def test_wrong_image_size_is_a_clear_error():
    with pytest.raises(ValueError, match="obs_size"):
        ActorCritic(7)(_obs(size=64))


def test_coord_conv_is_non_persistent_and_works_with_crop():
    model = ActorCritic(7, obs_size=96, crop_hud=12, coord_conv=True)
    assert "_coord_grid" not in model.state_dict()
    logits, value = model(_obs(size=96))
    assert logits.shape == (4, 7) and value.shape == (4,)


@pytest.mark.parametrize("kw", [dict(arch="resnet"), dict(activation="sigmoid"), dict(hidden=0),
                                dict(crop_hud=84), dict(frame_diff=True, in_channels=1),
                                dict(impala_scale=0), dict(res_gain=0), dict(res_gain=-0.5),
                                dict(arch="mlp", spatial_attn=True)])
def test_invalid_options_are_rejected(kw):
    with pytest.raises(ValueError):
        ActorCritic(n_actions=7, **kw)
