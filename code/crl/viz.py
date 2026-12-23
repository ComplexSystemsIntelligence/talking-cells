"""Figures. Colour-blind safe palette, works on light and dark backgrounds."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PALETTE = {"a": "#3B6FB6", "b": "#D1793B", "c": "#4C9A6B",
           "d": "#B0483F", "e": "#7D6BA8", "f": "#8A8F98"}
SEQ = LinearSegmentedColormap.from_list("crl_seq", ["#F2EFE8", "#8FBF9F", "#2F6B4F"])

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False, "figure.facecolor": "white",
})


def _series(ax, df, x, y, label, color, **kw):
    ax.plot(df[x], df[y], color=color, lw=1.4, label=label, **kw)


def fig_timeseries(frames_by_label, path, title="Population and resource"):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    cols = list(PALETTE.values())
    for k, (lab, f) in enumerate(frames_by_label.items()):
        s = f["series"]
        c = cols[k % len(cols)]
        _series(axes[0], s, "t", "pop", lab, c)
        _series(axes[1], s, "t", "stock_frac", lab, c)
        _series(axes[2], s, "t", "collapse", lab, c)
    axes[0].set(xlabel="step", ylabel="agents alive", title="Population")
    axes[1].set(xlabel="step", ylabel="mean stock / K", title="Standing resource",
                ylim=(0, 1.02))
    axes[2].set(xlabel="step", ylabel="fraction of sites", title="Collapsed area",
                ylim=(-0.02, 1.02))
    axes[0].legend(fontsize=7)
    fig.suptitle(title, y=1.04, fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def fig_snapshot(world, pop, path, title="Lattice"):
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    im = ax.imshow(world.R, cmap=SEQ, vmin=0, vmax=world.cfg.K)
    ys, xs = np.where(world.occ >= 0)
    ax.scatter(xs, ys, s=26, c="#1B2A3A", marker="s", linewidths=0)
    hz = np.argwhere(world.Z)
    if len(hz):
        ax.scatter(hz[:, 1], hz[:, 0], s=60, facecolors="none",
                   edgecolors=PALETTE["d"], linewidths=1.2)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="stock")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def fig_bars(df, group, value, path, title, ylabel=None, err=None, order=None):
    g = df.groupby(group)[value]
    m = g.mean()
    sd = g.std().fillna(0.0)
    if order:
        m = m.reindex([o for o in order if o in m.index])
        sd = sd.reindex(m.index)
    fig, ax = plt.subplots(figsize=(max(3.6, 0.9 * len(m) + 1.6), 3.0))
    x = np.arange(len(m))
    ax.bar(x, m.values, yerr=sd.values, capsize=3, width=0.62,
           color=[list(PALETTE.values())[i % 6] for i in range(len(m))],
           edgecolor="none")
    ax.set_xticks(x); ax.set_xticklabels([str(i) for i in m.index], rotation=15,
                                         ha="right")
    ax.set(ylabel=ylabel or value, title=title)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def fig_comm_panel(df, path, title="Communication measures"):
    """Signalling, listening and function, side by side."""
    keys = [("MI_msg_hazard_near_full", "signalling: MI(message; hazard) [bits]"),
            ("CIC_silent", "listening: causal influence [bits]"),
            ("hazard_survived", "function: survival of a strike"),
            ("shelter_covered", "function: struck agents sheltered")]
    keys = [(k, t) for k, t in keys if k in df.columns]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.0 * len(keys), 3.1))
    if len(keys) == 1:
        axes = [axes]
    labels = list(dict.fromkeys(df["condition"]))
    cols = list(PALETTE.values())
    for ax, (k, t) in zip(axes, keys):
        m = df.groupby("condition")[k].mean().reindex(labels)
        sd = df.groupby("condition")[k].std().reindex(labels).fillna(0)
        x = np.arange(len(labels))
        ax.bar(x, m.values, yerr=sd.values, capsize=3, width=0.6,
               color=[cols[i % 6] for i in range(len(labels))], edgecolor="none")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right",
                                             fontsize=7)
        ax.set_title(t, fontsize=8.5)
    fig.suptitle(title, y=1.05, fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def fig_hazard_distance(frames_by_label, path,
                        title="Hazard mortality by distance from the front"):
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    cols = list(PALETTE.values())
    for k, (lab, f) in enumerate(frames_by_label.items()):
        hz = f["hazard"]
        if len(hz) == 0 or "survived" not in hz:
            continue
        hz = hz.dropna(subset=["dist"]).copy()
        if len(hz) == 0:
            continue
        hz["bin"] = hz["dist"].round().clip(-1, 6)
        g = hz.groupby("bin")["survived"].mean()
        ax.plot(g.index, 1 - g.values, "o-", color=cols[k % 6], lw=1.4,
                ms=4, label=lab)
    ax.set(xlabel="cells between agent and front at the strike",
           ylabel="mortality among struck agents", title=title, ylim=(-0.05, 1.05))
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def fig_lexicon(frames_by_label, path, title="Message use over time"):
    fig, axes = plt.subplots(1, len(frames_by_label), figsize=(3.2 * len(frames_by_label), 2.9),
                             squeeze=False)
    for ax, (lab, f) in zip(axes[0], frames_by_label.items()):
        a = f["actions"]
        a = a[a["msg"] >= 0]
        if len(a) == 0:
            ax.set_title(f"{lab} (no messages)"); continue
        piv = (a.assign(bin=(a["t"] // 20) * 20)
                 .pivot_table(index="bin", columns="msg", values="aid",
                              aggfunc="count").fillna(0))
        piv = piv.div(piv.sum(axis=1), axis=0)
        ax.stackplot(piv.index, piv.T.values,
                     colors=[list(PALETTE.values())[i % 6] for i in range(piv.shape[1])],
                     labels=[f"g{c}" for c in piv.columns])
        ax.set(xlabel="step", ylabel="share of messages", title=lab, ylim=(0, 1))
        ax.legend(fontsize=6, ncol=4, loc="upper center")
    fig.suptitle(title, y=1.06, fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def fig_balance(frames, path, title="Energy balance residual (Prop. 1)"):
    b = frames["balance"]
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.plot(b["t"], np.abs(b["predicted"] - b["observed"]), color=PALETTE["a"], lw=1.2)
    ax.set_yscale("symlog", linthresh=1e-15)
    ax.set(xlabel="step", ylabel="|predicted - observed|", title=title)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path
