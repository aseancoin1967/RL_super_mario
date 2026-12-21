"""Chẩn đoán cơ chế cho thử nghiệm mạng phần B (feature 007). Không sửa gì trong repo, chỉ đọc checkpoint và log.

Chạy từ thư mục repo (cần các thư mục runs/1-1/thu-B*-s*, và bản gốc của C ở runs/1-1/exp-gamma09-s1, -s2):
    python scripts/chan_doan.py                 # mọi phần
    python scripts/chan_doan.py --phan 1 2      # chỉ phần 1 và 2
    python scripts/chan_doan.py --phan 2 --ma E02 B8s2 B14s2 --hau-to=_seed2

Phần 1  KL, clipfrac, entropy trong giai đoạn 0 -> 1M bước, so với mốc 0,9 (từ progress.csv; không chạy mạng).
Phần 2  Nơ-ron ngủ (Sokar và cộng sự, ICML 2023): trên cùng một tập khung hình cố định, với mỗi nơ-ron
        s_i = mean|h_i| (kênh conv: trung bình cả vị trí), điểm = s_i / trung bình s của tầng; ngủ nếu điểm <= tau.
        Thêm "không bao giờ dương" (với ReLU chính là nơ-ron chết cứng, đầu ra luôn đúng 0).
Phần 3  Xung đột gradient actor / critic trên THÂN CHUNG: cosine và tỉ lệ độ lớn ||g_critic|| / ||g_actor||,
        tách nhóm conv và nhóm FC, ở mốc 0,5M và 1,0M. Rollout 16 env x 256 bước như train.py, sau 256 bước
        khởi động bỏ đi để NormalizeReward có thống kê ổn định.
Kết quả: runs/chan-doan/phan{1,2,3,4}.csv và tom-tat.md (runs/ không được commit)
"""
import argparse
import re
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ["PYTHONPATH"] = str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")
RUNS = REPO / "runs" / "1-1"
OUT = REPO / "runs" / "chan-doan"
TAUS = (0.025, 0.1)

# Bản gốc của C (feature 004): chỉ có progress.csv và checkpoint 3M, nằm thẳng trong thư mục (không có checkpoints/).
BAN_GOC = {"E01": "exp-gamma09-s1", "E02": "exp-gamma09-s2"}
TAT_CA = ["E01", "E02"] + [f"B{i}" for i in range(1, 15)]
# Phần 2: chỉ thân Nature (cùng 3 conv + FC) để so được theo tầng.
PHAN2 = ["E01", "E02", "B9", "B1", "B2", "B3", "B4", "B7", "B8", "B14"]
# Phần 3: chỉ mạng có thân chung, lớp ẩn 512.
PHAN3 = ["E01", "E02", "B9", "B8", "B14", "B7"]
MOC_P3 = (503808, 1003520)
# Mỗi checkpoint đo trên 3 lô độc lập (seed riêng cho môi trường và cho việc lấy mẫu hành động).
SEEDS_P3 = (7, 8, 9)


HAU_TO = ""  # --ma: thêm hậu tố vào tên tệp kết quả để không đè kết quả cũ


def thu_muc(ma):
    """E01/E02 -> thư mục của C; "B8s2" -> thu-B8-s2; "B8" -> thu-B8-s1."""
    if ma in BAN_GOC:
        return RUNS / BAN_GOC[ma]
    m = re.fullmatch(r"(B\d+)s(\d+)", ma)
    return RUNS / (f"thu-{m.group(1)}-s{m.group(2)}" if m else f"thu-{ma}-s1")


def thu_muc_ck(ma):
    d = thu_muc(ma)
    return d / "checkpoints" if (d / "checkpoints").is_dir() else d


def checkpoints(ma):
    return sorted(thu_muc_ck(ma).glob("step_*.pt"))


def nap(ma, step):
    import torch
    from mario_ppo.model import ActorCritic
    from mario_ppo.wrappers import ACTION_SETS
    path = thu_muc_ck(ma) / f"step_{step:09d}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = ActorCritic(len(ACTION_SETS[cfg["env"]["actions"]]), in_channels=cfg["env"]["frame_stack"],
                    **(cfg.get("model") or {}))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, cfg


def ten_ham(cfg):
    return (cfg.get("model") or {}).get("activation", "relu")


# ---------------------------------------------------------------- phần 1
def doc_progress(ma):
    with open(thu_muc(ma) / "progress.csv", newline="") as f:
        return list(csv.DictReader(f))


def moc(rows, nguong):
    for r in rows:
        if r["flag_rate"] != "nan" and float(r["flag_rate"]) >= nguong:
            return int(r["global_step"])
    return None


def hang(x):
    order = np.argsort(x)
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def phan1():
    out = []
    for ma in TAT_CA:
        rows = doc_progress(ma)
        sau = [r for r in rows if 4096 < int(r["global_step"]) <= 1_000_000]  # bỏ lần cập nhật đầu
        def tb(k):
            return float(np.mean([float(r[k]) for r in sau if r[k] != "nan"]))
        out.append({"ma": ma, "moc_0_5": moc(rows, 0.5), "moc_0_9": moc(rows, 0.9),
                    "kl_tb_0_1M": round(tb("approx_kl"), 5),
                    "kl_max_0_1M": round(max(float(r["approx_kl"]) for r in sau), 5),
                    "clipfrac_tb_0_1M": round(tb("clipfrac"), 4), "entropy_tb_0_1M": round(tb("entropy"), 4),
                    "value_loss_tb_0_1M": round(tb("value_loss"), 4)})
    ghi_csv(OUT / "phan1.csv", out)
    co = [r for r in out if r["moc_0_9"] is not None]
    kl = np.array([r["kl_tb_0_1M"] for r in co])
    m9 = np.array([r["moc_0_9"] for r in co], dtype=float)
    rho = float(np.corrcoef(hang(kl), hang(m9))[0, 1])
    return out, rho, len(co)


# ---------------------------------------------------------------- phần 2
def thu_khung(ma, step, n, seed):
    import torch
    from mario_ppo.env import make_env
    model, cfg = nap(ma, step)
    env = make_env("1-1", seed=seed, gamma=cfg["algo"]["gamma"], **cfg["env"])
    obs, _ = env.reset(seed=seed)
    frames = []
    for _ in range(n):
        frames.append(np.asarray(obs, dtype=np.uint8))
        a, _, _ = model.act(torch.as_tensor(frames[-1])[None])
        obs, _, term, trunc, _ = env.step(int(a))
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    return np.stack(frames)


def tap_khung():
    p = OUT / "khung-co-dinh.npz"
    if p.exists():
        return np.load(p)["frames"]
    # Nửa từ chính sách ReLU (B9), nửa từ SiLU (B14) ở 3M: đi hết màn, không thiên vị hàm kích hoạt nào.
    f = np.concatenate([thu_khung("B9", 3002368, 1024, 101), thu_khung("B14", 3002368, 1024, 202)])
    np.savez_compressed(p, frames=f)
    return f


def do_ngu(model, frames):
    import torch
    from mario_ppo.model import ACTIVATIONS
    acts = tuple(ACTIVATIONS.values())
    than = ["body"] + ([] if model.shared else ["value_body"])
    stats, hooks = {}, []
    for tb in than:
        k = 0
        for mod in getattr(model, tb):
            if isinstance(mod, acts):
                k += 1
                ten = f"{tb}:{'conv' + str(k) if k <= 3 else 'fc'}"
                stats[ten] = {"sum_abs": None, "n": 0, "max": None}

                def hook(_m, _i, h, ten=ten):
                    s = stats[ten]
                    if h.dim() == 4:
                        a = h.abs().sum(dim=(0, 2, 3))
                        mx = h.amax(dim=(0, 2, 3))
                        n = h.shape[0] * h.shape[2] * h.shape[3]
                    else:
                        a, mx, n = h.abs().sum(dim=0), h.amax(dim=0), h.shape[0]
                    s["sum_abs"] = a if s["sum_abs"] is None else s["sum_abs"] + a
                    s["max"] = mx if s["max"] is None else torch.maximum(s["max"], mx)
                    s["n"] += n
                hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        for i in range(0, len(frames), 256):
            model(torch.as_tensor(frames[i:i + 256]))
    for h in hooks:
        h.remove()
    kq = {}
    for ten, s in stats.items():
        si = (s["sum_abs"] / s["n"]).numpy()
        diem = si / max(si.mean(), 1e-12)
        kq[ten] = {"so_no_ron": len(si), **{f"ngu_tau_{t}": float((diem <= t).mean()) for t in TAUS},
                   "khong_bao_gio_duong": float((s["max"].numpy() <= 0).mean())}
    return kq


def phan2():
    frames = tap_khung()
    out = []
    for ma in PHAN2:
        for ck in checkpoints(ma):
            step = int(ck.stem[5:])
            model, cfg = nap(ma, step)
            for ten, v in do_ngu(model, frames).items():
                out.append({"ma": ma, "ham": ten_ham(cfg), "hidden": (cfg.get("model") or {}).get("hidden", 512),
                            "buoc": step, "tang": ten, **{k: (round(x, 4) if isinstance(x, float) else x)
                                                          for k, x in v.items()}})
        print(f"  phan 2: xong {ma}", flush=True)
    ghi_csv(OUT / "phan2.csv", out)
    return out, len(frames)


def phan4():
    """Nơ-ron ngủ NGAY LÚC KHỞI TẠO (bước 0), cùng tập khung: train.py gọi torch.manual_seed(seed) ngay trước khi tạo
    mạng, nên với seed 1 thân mạng ở bước 0 của B9/B8/B14 chính là các mạng tạo ở đây (gain khởi tạo như nhau)."""
    import torch
    from mario_ppo.model import ActorCritic
    frames = tap_khung()
    out = []
    for ham in ("relu", "gelu", "silu", "elu"):
        for seed in (1, 2, 3):
            torch.manual_seed(seed)
            m = ActorCritic(7, 4, activation=ham).eval()
            for ten, v in do_ngu(m, frames).items():
                out.append({"ham": ham, "seed": seed, "tang": ten,
                            **{k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()}})
    ghi_csv(OUT / "phan4.csv", out)
    return out


# ---------------------------------------------------------------- phần 3
def rollout(model, cfg, seed):
    import torch
    from mario_ppo.ppo import compute_gae
    from mario_ppo.train import _make_vec_env
    a = cfg["algo"]
    T, N = a["num_steps"], a["num_envs"]
    torch.manual_seed(seed)  # model.act lấy mẫu bằng bộ sinh chung: cố định để lô không phụ thuộc thứ tự chạy
    envs = _make_vec_env(dict(cfg["env"], gamma=a["gamma"]), "1-1", N, seed)
    try:
        obs, _ = envs.reset(seed=seed)
        obs = torch.as_tensor(obs)
        for _ in range(T):  # khởi động cho NormalizeReward, bỏ đi
            action, _, _ = model.act(obs)
            obs, *_ = envs.step(action.numpy())
            obs = torch.as_tensor(obs)
        b_obs = torch.zeros((T, N, *obs.shape[1:]), dtype=torch.uint8)
        b_act = torch.zeros((T, N), dtype=torch.long)
        b_logp, b_val, b_rew, b_term, b_trunc, b_final = (torch.zeros((T, N)) for _ in range(6))
        for t in range(T):
            action, logp, value = model.act(obs)
            nobs, rew, term, trunc, info = envs.step(action.numpy())
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, action, logp, value
            b_rew[t] = torch.as_tensor(rew, dtype=torch.float32)
            b_term[t] = torch.as_tensor(term, dtype=torch.float32)
            b_trunc[t] = torch.as_tensor(np.logical_and(trunc, ~term), dtype=torch.float32)
            cut = np.flatnonzero(np.logical_and(trunc, ~term))
            if len(cut):
                _, _, v_fin = model.act(torch.as_tensor(np.stack([info["final_obs"][i] for i in cut])))
                b_final[t, cut] = v_fin
            obs = torch.as_tensor(nobs)
        _, _, last = model.act(obs)
    finally:
        envs.close()
    adv, ret = compute_gae(b_rew, b_val, b_term, b_trunc, b_final, last, a["gamma"], a["gae_lambda"])
    return {"obs": b_obs.reshape(T * N, *b_obs.shape[2:]), "actions": b_act.reshape(-1),
            "old_logp": b_logp.reshape(-1), "advantages": adv.reshape(-1), "returns": ret.reshape(-1)}


def xung_dot(model, cfg, batch, seed):
    import torch
    from torch import nn
    from mario_ppo.ppo import clipped_policy_loss, value_loss
    a = cfg["algo"]
    nhom = {"conv": [], "fc": []}
    for mod in model.body:
        if isinstance(mod, nn.Conv2d):
            nhom["conv"] += list(mod.parameters())
        elif isinstance(mod, (nn.Linear, nn.LayerNorm)):
            nhom["fc"] += list(mod.parameters())
    params = nhom["conv"] + nhom["fc"]
    vi_tri = {"conv": slice(0, len(nhom["conv"])), "fc": slice(len(nhom["conv"]), len(params))}
    model.train()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(batch["actions"]), generator=g)
    per_mb = {k: {"cos": [], "ti_le": []} for k in ("conv", "fc", "ca_than")}
    tong_a, tong_c = None, None
    for idx in torch.chunk(perm, a["num_minibatches"]):
        mb = {k: v[idx] for k, v in batch.items()}
        logits, values = model(mb["obs"])
        dist = torch.distributions.Categorical(logits=logits)
        new_logp = dist.log_prob(mb["actions"])
        adv = mb["advantages"]
        if a["norm_adv"]:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        # đúng các số hạng của ppo_loss, tách phần actor và phần critic
        l_actor = clipped_policy_loss(torch.exp(new_logp - mb["old_logp"]), adv, a["clip_coef"]) \
            - a["ent_coef"] * dist.entropy().mean()
        l_critic = a["vf_coef"] * value_loss(values, mb["returns"])
        ga = torch.autograd.grad(l_actor, params, retain_graph=True)
        gc = torch.autograd.grad(l_critic, params)
        tong_a = [x.clone() for x in ga] if tong_a is None else [s + x for s, x in zip(tong_a, ga)]
        tong_c = [x.clone() for x in gc] if tong_c is None else [s + x for s, x in zip(tong_c, gc)]
        for k, sl in list(vi_tri.items()) + [("ca_than", slice(0, len(params)))]:
            va = torch.cat([x.flatten() for x in ga[sl]])
            vc = torch.cat([x.flatten() for x in gc[sl]])
            per_mb[k]["cos"].append(float(torch.nn.functional.cosine_similarity(va, vc, dim=0)))
            per_mb[k]["ti_le"].append(float(vc.norm() / (va.norm() + 1e-12)))
    kq = {}
    for k, sl in list(vi_tri.items()) + [("ca_than", slice(0, len(params)))]:
        va = torch.cat([x.flatten() for x in tong_a[sl]])
        vc = torch.cat([x.flatten() for x in tong_c[sl]])
        kq[k] = {"so_tham_so": va.numel(), "nguong_ngau_nhien": round(1 / np.sqrt(va.numel()), 5),
                 "cos_tb_minibatch": round(float(np.mean(per_mb[k]["cos"])), 4),
                 "cos_min_minibatch": round(float(np.min(per_mb[k]["cos"])), 4),
                 "cos_ca_lo": round(float(torch.nn.functional.cosine_similarity(va, vc, dim=0)), 4),
                 "ti_le_critic_tren_actor_tb": round(float(np.mean(per_mb[k]["ti_le"])), 3)}
    model.eval()
    return kq


def phan3():
    import torch
    out, tong = [], []
    for ma in PHAN3:
        for step in MOC_P3:
            model, cfg = nap(ma, step)
            theo_nhom = {}
            for sd in SEEDS_P3:
                t0 = time.time()
                batch = rollout(model, cfg, seed=sd)
                for nhom, v in xung_dot(model, cfg, batch, seed=sd).items():
                    out.append({"ma": ma, "ham": ten_ham(cfg), "buoc": step, "lo_seed": sd, "nhom": nhom, **v})
                    theo_nhom.setdefault(nhom, []).append(v)
                print(f"  phan 3: xong {ma} @ {step} lo {sd} ({time.time() - t0:.0f} s)", flush=True)
            for nhom, vs in theo_nhom.items():
                def ba(k):
                    x = [v[k] for v in vs]
                    return round(float(np.mean(x)), 3), round(float(np.min(x)), 3), round(float(np.max(x)), 3)
                c, r, m = ba("cos_ca_lo"), ba("ti_le_critic_tren_actor_tb"), ba("cos_tb_minibatch")
                tong.append({"ma": ma, "ham": ten_ham(cfg), "buoc": step, "nhom": nhom, "so_lo": len(vs),
                             "cos_ca_lo_tb": c[0], "cos_ca_lo_min": c[1], "cos_ca_lo_max": c[2],
                             "cos_minibatch_tb": m[0], "cos_minibatch_thap_nhat": round(min(v["cos_min_minibatch"] for v in vs), 3),
                             "ti_le_tb": r[0], "ti_le_min": r[1], "ti_le_max": r[2]})
    ghi_csv(OUT / "phan3.csv", out)
    ghi_csv(OUT / "phan3-tong-hop.csv", tong)
    return tong


# ---------------------------------------------------------------- chung
def ghi_csv(path, rows):
    path = path.with_name(path.stem + HAU_TO + path.suffix)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phan", nargs="*", type=int, default=[1, 2, 3, 4])
    p.add_argument("--ma", nargs="*", default=None,
                   help='chỉ đo các mã này (vd E02 B8s2 B14s2 B15); kết quả ghi ra tệp có hậu tố --hau-to')
    p.add_argument("--hau-to", default="-rieng")
    args = p.parse_args()
    global TAT_CA, PHAN2, PHAN3, HAU_TO
    if args.ma:
        TAT_CA = PHAN2 = PHAN3 = list(args.ma)
        HAU_TO = args.hau_to
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    md = ["# Kết quả chẩn đoán (tự sinh bởi chan_doan.py)", ""]
    if 1 in args.phan:
        out, rho, n = phan1()
        md += ["## Phần 1: KL trong 0-1M bước so với mốc 0,9", "",
               f"Tương quan hạng Spearman giữa KL trung bình (0-1M) và mốc 0,9: rho = {rho:.2f} (n = {n}; "
               "rho âm nghĩa là KL to thì đạt 0,9 sớm hơn)", "",
               "| mã | mốc 0,9 | KL tb | KL max | clipfrac tb | entropy tb |", "|---|---|---|---|---|---|"]
        md += [f"| {r['ma']} | {r['moc_0_9']} | {r['kl_tb_0_1M']} | {r['kl_max_0_1M']} | {r['clipfrac_tb_0_1M']} | "
               f"{r['entropy_tb_0_1M']} |" for r in sorted(out, key=lambda r: r['moc_0_9'] or 9e9)]
        md.append("")
        print("phan 1 xong", flush=True)
    if 2 in args.phan:
        out, nf = phan2()
        md += [f"## Phần 2: nơ-ron ngủ trên {nf} khung cố định (tỉ lệ, theo tầng của thân actor/chung)", "",
               "| mã | hàm | hidden | bước | tầng | ngủ tau 0,025 | ngủ tau 0,1 | không bao giờ dương |",
               "|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['ma']} | {r['ham']} | {r['hidden']} | {r['buoc']} | {r['tang']} | {r['ngu_tau_0.025']} | "
               f"{r['ngu_tau_0.1']} | {r['khong_bao_gio_duong']} |" for r in out]
        md.append("")
        print("phan 2 xong", flush=True)
    if 3 in args.phan:
        out = phan3()
        md += ["## Phần 3: gradient actor vs critic trên thân chung", "",
               f"Mỗi dòng: trung bình [thấp nhất, cao nhất] qua {len(SEEDS_P3)} lô 16x256 độc lập.", "",
               "| mã | hàm | bước | nhóm | cos cả lô | cos tb minibatch | cos minibatch thấp nhất | "
               "||g_critic|| / ||g_actor|| |", "|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['ma']} | {r['ham']} | {r['buoc']} | {r['nhom']} | {r['cos_ca_lo_tb']} [{r['cos_ca_lo_min']}, "
               f"{r['cos_ca_lo_max']}] | {r['cos_minibatch_tb']} | {r['cos_minibatch_thap_nhat']} | {r['ti_le_tb']} "
               f"[{r['ti_le_min']}, {r['ti_le_max']}] |" for r in out]
        md.append("")
        print("phan 3 xong", flush=True)
    if 4 in args.phan:
        out = phan4()
        md += ["## Phần 4: nơ-ron ngủ lúc khởi tạo (bước 0)", "",
               "| hàm | seed | tầng | ngủ tau 0,025 | ngủ tau 0,1 | không bao giờ dương |", "|---|---|---|---|---|---|"]
        md += [f"| {r['ham']} | {r['seed']} | {r['tang']} | {r['ngu_tau_0.025']} | {r['ngu_tau_0.1']} | "
               f"{r['khong_bao_gio_duong']} |" for r in out]
        md.append("")
        print("phan 4 xong", flush=True)
    ten = "tom-tat.md" if args.phan == [1, 2, 3, 4] else f"tom-tat-phan{''.join(map(str, args.phan))}.md"
    ten = ten.replace(".md", HAU_TO + ".md")
    (OUT / ten).write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
