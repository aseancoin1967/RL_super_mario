"""Mạng actor-critic cho ảnh Mario.

Giao diện mà train.py và evaluate.py dùng (giữ nguyên tên và chữ ký):
  ActorCritic(n_actions, in_channels=4, **model_cfg)
  forward(obs)  : obs uint8 (B, C, H, W) -> (logits (B, n_actions) float32, value (B,) float32)
  act(obs)      : lấy mẫu hành động, trả (action long (B,), logp (B,), value (B,)) trên CPU, không gradient

Các tùy chọn (khóa `model:` trong cấu hình) dùng cho loạt thí nghiệm thử mạng; MẶC ĐỊNH cho đúng mạng đã nộp
(Nature-CNN, ảnh 84×84, lớp ẩn 512, thân chung): cùng tên tham số, cùng số tham số, cùng trọng số khởi tạo.
  arch        "nature" | "impala" | "mlp"
  hidden      số nơ-ron lớp ẩn cuối thân (mặc định 512)
  shared      True: actor và critic chung thân; False: hai thân riêng
  layer_norm  thêm LayerNorm sau lớp ẩn
  activation  "relu" | "gelu" | "tanh" | "elu"
  policy_gain gain khởi tạo đầu chính sách (mặc định 0,01)
  obs_size    cạnh ảnh đầu vào, phải bằng env.size (mặc định 84)
  crop_hud    bỏ bấy nhiêu hàng ảnh trên cùng (thanh điểm, thời gian) BÊN TRONG mạng (mặc định 0)
  frame_diff  thay các khung cũ bằng hiệu giữa hai khung liên tiếp, giữ khung mới nhất (mặc định False)
Mọi tiền xử lý thêm đều nằm trong mạng, nên evaluate.py và nhánh eval_mode của env.py không đổi.
"""
import numpy as np
import torch
from torch import nn

ARCHS = ("nature", "impala", "mlp")
ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "elu": nn.ELU}
_GAINS = {"relu": np.sqrt(2), "gelu": np.sqrt(2), "elu": np.sqrt(2), "tanh": 5.0 / 3.0}


def _init(layer, gain=np.sqrt(2)):
    """Khởi tạo trực giao, bias bằng 0 (thường dùng cho PPO)."""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class _Residual(nn.Module):
    """Khối dư của IMPALA-CNN: x + conv(act(conv(act(x))))."""

    def __init__(self, ch, act, gain):
        super().__init__()
        self.net = nn.Sequential(act(), _init(nn.Conv2d(ch, ch, 3, padding=1), gain),
                                 act(), _init(nn.Conv2d(ch, ch, 3, padding=1), gain))

    def forward(self, x):
        return x + self.net(x)


def _conv_stack(arch, c, act, gain):
    if arch == "nature":
        return [_init(nn.Conv2d(c, 32, kernel_size=8, stride=4), gain), act(),
                _init(nn.Conv2d(32, 64, kernel_size=4, stride=2), gain), act(),
                _init(nn.Conv2d(64, 64, kernel_size=3, stride=1), gain), act()]
    if arch == "impala":  # Espeholt và cộng sự (2018): 3 tầng (conv, max-pool, 2 khối dư), kênh 16-32-32
        layers, ch_in = [], c
        for ch in (16, 32, 32):
            layers += [_init(nn.Conv2d(ch_in, ch, 3, padding=1), gain), nn.MaxPool2d(3, stride=2, padding=1),
                       _Residual(ch, act, gain), _Residual(ch, act, gain)]
            ch_in = ch
        return layers + [act()]
    return []  # mlp: không tích chập


def _make_body(arch, c, h, w, hidden, act, gain, layer_norm):
    """(c, h, w) -> `hidden` đặc trưng. Với arch="nature", không LayerNorm: đúng thứ tự lớp của mạng cũ
    (body.0/2/4 là tích chập, body.7 là lớp ẩn) để checkpoint cũ nạp được."""
    convs = _conv_stack(arch, c, act, gain) + [nn.Flatten()]
    with torch.no_grad():  # đo kích thước sau tích chập; không dùng bộ sinh ngẫu nhiên
        flat = nn.Sequential(*convs)(torch.zeros(1, c, h, w)).shape[1]
    tail = [_init(nn.Linear(flat, hidden), gain)]
    if layer_norm:
        tail.append(nn.LayerNorm(hidden))
    return nn.Sequential(*convs, *tail, act())


class ActorCritic(nn.Module):
    """Thân dùng chung (hoặc hai thân riêng), hai đầu ra: logits của chính sách và giá trị trạng thái."""

    def __init__(self, n_actions, in_channels=4, arch="nature", hidden=512, shared=True, layer_norm=False,
                 activation="relu", policy_gain=0.01, obs_size=84, crop_hud=0, frame_diff=False):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"arch={arch!r} không hỗ trợ; chọn một trong {ARCHS}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation={activation!r} không hỗ trợ; chọn một trong {tuple(ACTIVATIONS)}")
        if int(hidden) < 1:
            raise ValueError(f"hidden={hidden} phải >= 1")
        if not 0 <= int(crop_hud) < int(obs_size) - 8:
            raise ValueError(f"crop_hud={crop_hud} phải trong [0, obs_size - 8) với obs_size={obs_size}")
        if frame_diff and in_channels < 2:
            raise ValueError("frame_diff cần ít nhất 2 khung (in_channels >= 2)")
        self.obs_size, self.crop_hud, self.frame_diff, self.shared = int(obs_size), int(crop_hud), bool(frame_diff), bool(shared)
        act, gain = ACTIVATIONS[activation], _GAINS[activation]
        h, w = self.obs_size - self.crop_hud, self.obs_size
        # Thân Nature-CNN mặc định: (4, 84, 84) -(8, s4)-> 20 -(4, s2)-> 9 -(3, s1)-> 7, Flatten 64*7*7 = 3136 -> 512.
        self.body = _make_body(arch, in_channels, h, w, int(hidden), act, gain, layer_norm)
        # gain 0,01: logits ban đầu gần 0 -> chính sách gần đều, khám phá tốt lúc đầu.
        self.policy = _init(nn.Linear(int(hidden), n_actions), gain=policy_gain)
        # gain 1: giá trị ban đầu cỡ đơn vị, không bị nén về 0 như đầu chính sách.
        self.value = _init(nn.Linear(int(hidden), 1), gain=1.0)
        if not self.shared:  # tạo sau cùng để mặc định (shared=True) giữ nguyên trọng số khởi tạo cũ
            self.value_body = _make_body(arch, in_channels, h, w, int(hidden), act, gain, layer_norm)

    def _prepare(self, obs):
        if obs.shape[-1] != self.obs_size or obs.shape[-2] != self.obs_size:
            raise ValueError(f"ảnh vào {tuple(obs.shape[-2:])} khác obs_size={self.obs_size}; "
                             "đặt model.obs_size bằng env.size")
        # uint8 [0, 255] -> float [0, 1]; mạng chỉ nhìn khung hình (không RAM, tọa độ hay info).
        x = obs.float() / 255.0
        if self.crop_hud:
            x = x[:, :, self.crop_hud:, :]
        if self.frame_diff:  # [khung mới nhất, hiệu 1-0, hiệu 2-1, ...]: cùng số kênh
            x = torch.cat([x[:, -1:], x[:, 1:] - x[:, :-1]], dim=1)
        return x

    def forward(self, obs):
        x = self._prepare(obs)
        h = self.body(x)
        hv = h if self.shared else self.value_body(x)
        return self.policy(h), self.value(hv).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        """CÓ SẴN. Lấy mẫu từ chính sách hiện tại; nhận obs ở thiết bị bất kỳ, trả tensor CPU."""
        device = next(self.parameters()).device
        logits, value = self(obs.to(device))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.cpu(), dist.log_prob(action).cpu(), value.cpu()
