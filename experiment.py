"""Reproducible information-theoretic experiment on a simulated ocean grid.

All reported statistics and plots are computed here from generated trajectories.
No observational ocean data are claimed.
"""
from pathlib import Path
import hashlib
import json
import platform
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
FIG = OUT / "figures"
SEED = 50
N, STEPS, SIDE, RELIABILITY = 200, 40, 10, 0.85
ACTIONS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
DRIFTS = np.vstack(([0, 0], ACTIONS))
S = SIDE * SIDE
N_PERM, N_BOOT = 499, 2000
LAM_GRID = [0.25, 0.5, 1, 2, 4, 8, 16]
ALPHA_GRID = [0.25, 1, 2, 4, 8, 16, 32, 64]
MODELS = ["State only", "Correct action", "Shuffled action"]


def state_id(x, y):
    return int(y) * SIDE + int(x)


def coords(s):
    return np.array([s % SIDE, s // SIDE])


def drift_prob(s):
    """Clockwise, piecewise-constant circulation; stochastic drift."""
    x, y = coords(s)
    dominant = 0 if y >= 5 and x < 5 else 3 if y >= 5 else 2 if x >= 5 else 1
    p = np.full(5, 0.075)
    p[0] = 0.30
    p[dominant + 1] = 0.50
    p[(dominant + 2) % 4 + 1] = 0.05
    assert np.isclose(p.sum(), 1)
    return p


def advance(s, displacement):
    x, y = np.clip(coords(s) + displacement, 0, SIDE - 1)
    return state_id(x, y)


def simulate():
    rng = np.random.default_rng(SEED)
    records = []
    for tr in range(N):
        s = int(rng.integers(S))
        for t in range(STEPS):
            a = int(rng.integers(4))
            executed = bool(rng.random() < RELIABILITY)
            d = int(rng.choice(5, p=drift_prob(s)))
            sp = advance(s, ACTIONS[a] * int(executed) + DRIFTS[d])
            x, y = coords(s)
            xp, yp = coords(sp)
            records.append((tr, t, s, x, y, a, int(executed), d,
                            int(DRIFTS[d, 0]), int(DRIFTS[d, 1]), sp, xp, yp))
            s = sp
    columns = ["trajectory_id", "step", "state", "x", "y", "action", "executed",
               "drift_id", "drift_dx", "drift_dy", "next_state", "next_x", "next_y"]
    df = pd.DataFrame(records, columns=columns)
    ids = np.random.default_rng(SEED + 1).permutation(N)
    label = {int(i): split for split, group in zip(
        ["train", "val", "test"], [ids[:140], ids[140:170], ids[170:]]) for i in group}
    df["split"] = df.trajectory_id.map(label)
    return df


def arrays(df):
    return tuple(df[k].to_numpy(dtype=int) for k in ("state", "action", "next_state"))


def shuffle_conditional(s, a, rng):
    """Permute action labels separately within every current-state stratum."""
    aa = a.copy()
    for st in np.unique(s):
        idx = np.flatnonzero(s == st)
        aa[idx] = rng.permutation(a[idx])
    return aa


def table(s, a, sp):
    count = np.zeros((S, 4, S), dtype=np.int64)
    np.add.at(count, (s, a, sp), 1)
    return count


def physical_support():
    p = np.zeros((S, S))
    for s in range(S):
        destinations = {advance(s, a + d) for a in DRIFTS for d in DRIFTS}
        p[s, sorted(destinations)] = 1 / len(destinations)
    return p


PRIOR = physical_support()


def fit_state(c, lam):
    n = c.sum(axis=1)
    return (n + lam * PRIOR) / (n.sum(axis=1, keepdims=True) + lam)


def fit_action(c, q0, alpha):
    return (c + alpha * q0[:, None, :]) / (c.sum(axis=2, keepdims=True) + alpha)


def predictions(q, s, a):
    return q[s] if q.ndim == 2 else q[s, a]


def per_sample(q, s, a, sp):
    p = predictions(q, s, a)
    correct = (p.argmax(axis=1) == sp).astype(float)
    loss = -np.log2(p[np.arange(len(sp)), sp])
    assert np.isfinite(loss).all()
    return correct, loss


def ce(q, s, a, sp):
    return float(per_sample(q, s, a, sp)[1].mean())


def entropy_from_count(c, axis=-1):
    n = np.sum(c, axis=axis, keepdims=True)
    p = np.divide(c, n, out=np.zeros_like(c, dtype=float), where=n > 0)
    logp = np.zeros_like(p)
    np.log2(p, out=logp, where=p > 0)
    return -(p * logp).sum(axis=axis)


def conditional_entropies(c):
    cs = c.sum(axis=1)
    ns = cs.sum(axis=1)
    nsa = c.sum(axis=2)
    h0 = float((ns * entropy_from_count(cs)).sum() / c.sum())
    h1 = float((nsa * entropy_from_count(c)).sum() / c.sum())
    return h0, h1, h0 - h1


def true_kernel(reliability):
    q = np.zeros((S, 4, S), dtype=float)
    for s in range(S):
        for a in range(4):
            for executed, pe in [(0, 1 - reliability), (1, reliability)]:
                for d, pd_ in enumerate(drift_prob(s)):
                    sp = advance(s, executed * ACTIONS[a] + DRIFTS[d])
                    q[s, a, sp] += pe * pd_
    assert np.allclose(q.sum(axis=2), 1)
    return q


def oracle(reliability, weights):
    q = true_kernel(reliability)
    h0_s = entropy_from_count(q.mean(axis=1))
    h1_s = entropy_from_count(q).mean(axis=1)
    mi_s = h0_s - h1_s
    assert np.all(mi_s >= -1e-12)
    return float(weights @ h0_s), float(weights @ h1_s), float(weights @ mi_s), mi_s


def bootstrap(metrics, tr, rng):
    ids = np.unique(tr)
    # Every test trajectory has the same number of transitions.
    per_tr = np.stack([metrics[tr == i].mean(axis=0) for i in ids])
    sampled = rng.integers(len(ids), size=(N_BOOT, len(ids)))
    return per_tr[sampled].mean(axis=1)


def fmt(x):
    return f"{x:.3f}"


def figure_setup():
    # Use an installed Chinese font to make every figure label readable.
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                  "SimHei", "PingFang SC", "WenQuanYi Zen Hei", "Arial Unicode MS")
    chinese_font = next((name for name in candidates if name in available), None)
    if chinese_font is None:
        raise RuntimeError("绘图需要中文字体，请安装 Noto Sans CJK SC 或微软雅黑。")
    plt.rcParams.update({"font.family": chinese_font, "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight",
                         "pdf.fonttype": 42, "axes.grid": False})


def savefig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=240)
    plt.close(fig)


def main():
    for directory in (OUT, DATA, FIG):
        directory.mkdir(parents=True, exist_ok=True)
    df = simulate()
    data_path = DATA / "trajectories.csv"
    df.to_csv(data_path, index=False, lineterminator="\n")
    sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    split = {k: df.loc[df.split == k].reset_index(drop=True) for k in ("train", "val", "test")}
    assert df.groupby("trajectory_id").size().eq(STEPS).all()
    assert all(len(set(split[x].trajectory_id) & set(split[y].trajectory_id)) == 0
               for x, y in (("train", "val"), ("train", "test"), ("val", "test")))
    s, a, sp = arrays(split["train"])
    sv, av, spv = arrays(split["val"])
    st, at, spt = arrays(split["test"])
    assert PRIOR[df.state.to_numpy(), df.next_state.to_numpy()].min() > 0
    rng = np.random.default_rng(SEED + 2)
    ash, avsh, atsh = [shuffle_conditional(ss, aa, rng)
                        for ss, aa in [(s, a), (sv, av), (st, at)]]
    for ss, aa, bb in [(s, a, ash), (sv, av, avsh), (st, at, atsh)]:
        assert np.array_equal(table(ss, aa, ss), table(ss, bb, ss))
    np.savez_compressed(OUT / "shuffle_labels.npz", train=ash, val=avsh, test=atsh)
    ct = table(s, a, sp)
    csh = table(s, ash, sp)
    tune = []
    for lam in LAM_GRID:
        tune.append(("state", lam, ce(fit_state(ct, lam), sv, av, spv)))
    best_lam = min(tune, key=lambda z: z[2])[1]
    q0 = fit_state(ct, best_lam)
    for alpha in ALPHA_GRID:
        tune.append(("correct", alpha, ce(fit_action(ct, q0, alpha), sv, av, spv)))
        tune.append(("shuffled", alpha, ce(fit_action(csh, q0, alpha), sv, avsh, spv)))
    alpha1 = min((z for z in tune if z[0] == "correct"), key=lambda z: z[2])[1]
    alpha2 = min((z for z in tune if z[0] == "shuffled"), key=lambda z: z[2])[1]
    pd.DataFrame(tune, columns=["model", "smoothing", "val_cross_entropy_bits"]).to_csv(
        OUT / "validation_smoothing.csv", index=False)
    q1, q2 = fit_action(ct, q0, alpha1), fit_action(csh, q0, alpha2)
    for q in (q0, q1, q2):
        assert np.allclose(q.sum(axis=-1), 1)
        assert np.all(q >= 0)
    samples = [per_sample(q, st, aa, spt) for q, aa in [(q0, at), (q1, at), (q2, atsh)]]
    # The same test transitions are used for all models.
    all_metrics = np.column_stack([v for sample in samples for v in sample])
    boots = bootstrap(all_metrics, split["test"].trajectory_id.to_numpy(),
                      np.random.default_rng(SEED + 3))
    lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
    result = []
    detail = split["test"][["trajectory_id", "step", "state", "action", "next_state"]].copy()
    detail["shuffled_action"] = atsh
    for i, name in enumerate(MODELS):
        acc, loss = samples[i]
        detail[f"correct_{i}"] = acc.astype(int)
        detail[f"loss_bits_{i}"] = loss
        result.append({"model": name, "accuracy": float(acc.mean()),
                       "accuracy_ci_low": lo[2*i], "accuracy_ci_high": hi[2*i],
                       "cross_entropy_bits": float(loss.mean()),
                       "ce_ci_low": lo[2*i+1], "ce_ci_high": hi[2*i+1]})
    detail.to_csv(OUT / "test_predictions.csv", index=False)
    pd.DataFrame(result).to_csv(OUT / "model_metrics.csv", index=False)
    differences = {}
    for label, vals, boot in [
        ("accuracy_correct_minus_state", all_metrics[:, 2]-all_metrics[:, 0], boots[:, 2]-boots[:, 0]),
        ("ce_state_minus_correct", all_metrics[:, 1]-all_metrics[:, 3], boots[:, 1]-boots[:, 3]),
        ("ce_shuffled_minus_correct", all_metrics[:, 5]-all_metrics[:, 3], boots[:, 5]-boots[:, 3])]:
        ci = np.quantile(boot, [0.025, 0.975])
        differences[label] = [float(vals.mean()), float(ci[0]), float(ci[1])]
    h0, h1, mi = conditional_entropies(table(st, at, spt))
    hp = conditional_entropies(table(st, atsh, spt))[2]
    perm_rng = np.random.default_rng(SEED + 4)
    perm = np.array([conditional_entropies(table(st, shuffle_conditional(st, at, perm_rng), spt))[2]
                     for _ in range(N_PERM)])
    p_value = (1 + int(np.sum(perm >= mi))) / (N_PERM + 1)
    pd.DataFrame({"conditional_mi_bits": perm}).to_csv(OUT / "permutation_null.csv", index=False)
    weights = np.bincount(st, minlength=S) / len(st)
    oh0, oh1, omi, state_mi = oracle(RELIABILITY, weights)
    # Holding the empirical state distribution fixed isolates action reliability.
    sensitivity = [(r, *oracle(r, weights)[:3]) for r in np.linspace(0, 1, 21)]
    pd.DataFrame(sensitivity, columns=["reliability", "h0_bits", "h1_bits", "cmi_bits"]).to_csv(
        OUT / "oracle_sensitivity.csv", index=False)
    edge = np.array([coords(i).min() == 0 or coords(i).max() == SIDE - 1 for i in range(S)])
    per_state = pd.DataFrame({"state": np.arange(S), "x": np.arange(S) % SIDE,
                              "y": np.arange(S) // SIDE, "edge": edge,
                              "test_count": np.bincount(st, minlength=S),
                              "oracle_cmi_bits": state_mi})
    per_state.to_csv(OUT / "state_information.csv", index=False)
    edge_w, interior_w = weights[edge], weights[~edge]
    regions = {}
    for label, mask in (("boundary", edge[st]), ("interior", ~edge[st])):
        regions[label] = {"n": int(mask.sum()), "state_accuracy": float(samples[0][0][mask].mean()),
                          "action_accuracy": float(samples[1][0][mask].mean()),
                          "ce_improvement": float((samples[0][1]-samples[1][1])[mask].mean())}
    regions["boundary"]["oracle_mi"] = float(edge_w @ state_mi[edge] / edge_w.sum())
    regions["interior"]["oracle_mi"] = float(interior_w @ state_mi[~edge] / interior_w.sum())
    summary = {
        "seed": SEED, "n_trajectories": N, "steps": STEPS, "transitions": len(df),
        "action_reliability": RELIABILITY, "sha256_trajectories_csv": sha,
        "splits": {k: {"trajectories": int(g.trajectory_id.nunique()), "transitions": len(g),
                       "distinct_states": int(g.state.nunique()),
                       "trajectory_ids": sorted(map(int, g.trajectory_id.unique()))}
                   for k, g in split.items()},
        "action_counts": df.action.value_counts().sort_index().to_list(),
        "executed_fraction": float(df.executed.mean()),
        "chosen_lambda": best_lam, "chosen_alpha_correct": alpha1, "chosen_alpha_shuffled": alpha2,
        "models": result, "paired_differences": differences,
        "test_empirical": {"h0_bits": h0, "h1_bits": h1, "cmi_bits": mi,
                           "shuffled_cmi_bits": hp, "perm_mean_bits": float(perm.mean()),
                           "perm_ci_low": float(np.quantile(perm, .025)),
                           "perm_ci_high": float(np.quantile(perm, .975)),
                           "permutation_p": p_value, "permutations": N_PERM},
        "oracle": {"h0_bits": oh0, "h1_bits": oh1, "cmi_bits": omi,
                   "at_zero_reliability": sensitivity[0][3],
                   "at_full_reliability": sensitivity[-1][3]},
        "regions": regions, "bootstrap_replicates": N_BOOT,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "diagnostics": {"test_inference_shuffle_correct": {
            "accuracy": float(per_sample(q1, st, atsh, spt)[0].mean()),
            "cross_entropy_bits": ce(q1, st, atsh, spt)},
            "unique_state_action_pairs_train": int(np.count_nonzero(ct.sum(axis=2))),
            "unique_state_action_pairs_test": int(np.count_nonzero(table(st, at, spt).sum(axis=2)))}
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # Figures are grayscale with distinct hatching/line styles for double-sided printing.
    figure_setup()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), constrained_layout=True)
    xx = np.arange(3)
    for ax, key, idx, label in [(axes[0], "accuracy", 0, "准确率（%）"),
                                (axes[1], "cross_entropy_bits", 1, "交叉熵（比特/步）")]:
        values = np.array([m[key] for m in result]) * (100 if idx == 0 else 1)
        lows = lo[idx::2] * (100 if idx == 0 else 1)
        highs = hi[idx::2] * (100 if idx == 0 else 1)
        bars = ax.bar(xx, values, color=["white", "0.55", "0.85"], edgecolor="black",
                      yerr=np.vstack([values-lows, highs-values]), capsize=3)
        for b, hatch in zip(bars, ["////", "", "xx"]):
            b.set_hatch(hatch)
        ax.set_xticks(xx, ["无动作", "正确动作", "打乱动作"])
        ax.set_ylabel(label)
        ax.set_ylim(0, max(highs) * 1.24)
        for i, (v, u) in enumerate(zip(values, highs)):
            ax.text(i, u + max(highs)*.035, f"{v:.2f}", ha="center", fontsize=9)
    savefig(fig, "model_comparison")
    fig, ax = plt.subplots(figsize=(7.7, 3.5), constrained_layout=True)
    ax.hist(perm, bins=25, color="0.80", edgecolor="0.3", label="条件置换参照分布")
    ax.axvline(mi, color="black", lw=2, linestyle="-", label=f"真实动作经验值 = {mi:.3f}")
    ax.axvline(omi, color="black", lw=2, linestyle="--", label=f"规则枚举值 = {omi:.3f}")
    ax.set_xlabel("经验条件互信息（比特）")
    ax.set_ylabel("置换次数")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2,
              fontsize=8, frameon=False)
    savefig(fig, "permutation_test")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.55), constrained_layout=True,
                                  gridspec_kw={"width_ratios": [1, 1.1]})
    im = a1.imshow(state_mi.reshape(SIDE, SIDE), cmap="Greys", origin="lower")
    a1.set_title("动作信息的空间分布")
    a1.set_xlabel("横坐标"); a1.set_ylabel("纵坐标")
    a1.set_xticks(range(0, SIDE, 2)); a1.set_yticks(range(0, SIDE, 2))
    fig.colorbar(im, ax=a1, label="规则互信息（比特）", shrink=.8)
    rr = np.array(sensitivity)
    a2.plot(rr[:, 0], rr[:, 3], color="black", marker="o", markersize=3)
    a2.axvline(RELIABILITY, color="0.4", linestyle="--", label="主实验设定")
    a2.set(xlabel="动作执行概率", ylabel="规则互信息（比特）", title="动作可靠性敏感性")
    a2.legend(frameon=False, fontsize=8); a2.grid(axis="y", color="0.85")
    savefig(fig, "oracle_analysis")
    # Show one real generated trajectory from the held-out split and flow arrows.
    tr0 = int(split["test"].trajectory_id.min())
    trace = split["test"].loc[split["test"].trajectory_id == tr0]
    xy = np.vstack([trace[["x", "y"]].to_numpy(), trace[["next_x", "next_y"]].to_numpy()[-1]])
    fig, ax = plt.subplots(figsize=(5.6, 5.0), constrained_layout=True)
    for i in range(S):
        x, y = coords(i)
        d = DRIFTS[drift_prob(i).argmax()]
        ax.arrow(x, y, .22*d[0], .22*d[1], head_width=.1, head_length=.1,
                 color="0.80", length_includes_head=True)
    ax.plot(xy[:, 0], xy[:, 1], color="black", lw=1.2, marker=".", markersize=3,
            label=f"测试轨迹 {tr0}")
    ax.scatter(*xy[0], s=80, marker="o", facecolors="white", edgecolors="black", zorder=5, label="起点")
    ax.scatter(*xy[-1], s=80, marker="X", c="black", zorder=6, label="终点")
    ax.set(xlim=(-.5, 9.5), ylim=(-.5, 9.5), xticks=range(10), yticks=range(10),
           xlabel="横坐标", ylabel="纵坐标", aspect="equal")
    ax.grid(color="0.9"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, fontsize=8)
    savefig(fig, "simulation_trace")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("PASS: trajectory split, no out-of-grid transitions, conditional-shuffle marginals, normalized probabilities.")


if __name__ == "__main__":
    main()
