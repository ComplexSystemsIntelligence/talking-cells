"""Figures for the parameter-sensitivity section."""
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = pathlib.Path(__file__).parent / "results"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 220,
                     "legend.frameon": False})
C_A, C_B, C_BAD = "#1f5fa8", "#e08a1a", "#b02418"


def fig_restraint(out="f11_restraint.png"):
    """Where unrestrained harvesting destroys the field, and what moves it."""
    d = pd.read_csv(RES / "sweep_restraint.csv")
    g = d.groupby(["policy", "c_s", "r_mean", "h_max"])[["chi", "extinct"]] \
         .mean().reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2),
                           gridspec_kw={"width_ratios": [1, 1, 1.15]})

    for a, cs, title in [(ax[0], 6.0, "unrestrained, $c_s=6$"),
                         (ax[1], 12.0, "unrestrained, $c_s=12$")]:
        sub = g[(g.policy == "greedy") & (g.c_s == cs)]
        for r, col in zip([0.3, 0.5, 0.7], ["#9dc3e6", C_A, "#0d2d52"]):
            q = sub[sub.r_mean == r].sort_values("h_max")
            a.plot(q.h_max, q.chi, "o-", ms=3, lw=1.2, color=col,
                   label=f"$\\bar r={r}$")
            ext = q[q.extinct > 0.5]
            a.plot(ext.h_max, ext.chi, "x", ms=6, color=C_BAD)
        a.axhline(0.10, ls="--", lw=0.8, color="k")
        a.set_xlabel("$h_{\\max}$")
        a.set_ylim(-0.04, 1.06)
        a.set_title(title, fontsize=8)
    ax[0].set_ylabel("collapsed area $\\chi$")
    ax[0].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    ax[0].text(0.98, 1.02, "$\\times$: population extinct", fontsize=6,
               color=C_BAD)
    ax[0].set_ylim(-0.04, 1.14)
    ax[1].set_ylim(-0.04, 1.14)

    st = g[g.policy == "steward"]
    ax[2].plot(st.h_max, st.chi, "s", ms=4, color="#2a7f4f")
    ax[2].axhline(0.10, ls="--", lw=0.8, color="k")
    ax[2].set_ylim(-0.04, 1.06)
    ax[2].set_xlabel("$h_{\\max}$")
    ax[2].set_ylabel("collapsed area $\\chi$")
    ax[2].set_title("escapement rule, all 36 settings", fontsize=8)
    ax[2].text(2.0, 0.5, f"maximum mean $\\chi$ = {st.chi.max():.3f}", fontsize=7, color="#2a7f4f",
               ha="center")
    fig.tight_layout()
    fig.savefig(OUT / out, bbox_inches="tight")
    plt.close(fig)
    return OUT / out


def fig_aid(out="f12_aid.png"):
    """What makes the collective-defence protocol worth its price."""
    d = pd.read_csv(RES / "sweep_aid.csv")
    sc = d[d.policy == "scripted"]
    mu = d[d.policy == "mute"].groupby("T_Z")["pop"].mean()

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))

    coverage = sc.groupby("beta")[["any_shelter", "shelter"]].mean()
    ax[0].plot(coverage.index, coverage.any_shelter, "o-", ms=3, lw=1.2,
               color=C_B, label="any positive shelter")
    ax[0].plot(coverage.index, coverage.shelter, "s-", ms=3, lw=1.2,
               color=C_A, label="sufficient shelter")
    g = sc.groupby(["beta", "c_m"])[["survived"]].mean().reset_index()
    for cm, col in zip([0.0, 0.1, 0.3, 0.5],
                       ["#0d2d52", C_A, "#f0b060", "#c9c9c9"]):
        q = g[g.c_m == cm].sort_values("beta")
        ax[1].plot(q.beta, q.survived, "o-", ms=3, lw=1.2, color=col,
                   label=f"$c_m={cm}$")
    ax[0].set_ylabel("fraction of strikes")
    ax[1].set_ylabel("survival of a strike")
    for a in ax[:2]:
        a.set_xlabel("$\\beta$  (shelter efficiency)")
        a.set_xticks([1, 2, 3, 4])
    ax[0].legend(fontsize=6.5, loc="upper right", bbox_to_anchor=(1, 0.72))
    ax[1].legend(fontsize=6.5, loc="center left", bbox_to_anchor=(0.02, 0.48))
    ax[1].text(1.05, 0.30, "$\\beta=1$: strike\nsurvival is rare",
               fontsize=6, color=C_BAD, va="top")

    piv = sc[sc.c_m <= 0.1].groupby(["T_Z", "beta"])["pop"].mean().reset_index()
    for tz, col in zip([25, 45, 90], ["#9dc3e6", C_A, "#0d2d52"]):
        q = piv[piv.T_Z == tz].sort_values("beta")
        ax[2].plot(q["beta"], q["pop"], "o-", ms=3, lw=1.2, color=col,
                   label=f"$T_Z={tz}$")
        ax[2].axhline(mu[tz], ls="--", lw=0.8, color=col, alpha=0.7)
    ax[2].set_xlabel("$\\beta$  (shelter efficiency)")
    ax[2].set_ylabel("population")
    ax[2].set_xticks([1, 2, 3, 4])
    ax[2].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 0.88))
    ax[2].set_ylim(0, 22)
    ax[2].text(0.02, 1.04, "dashed lines: silent population at the same $T_Z$",
               transform=ax[2].transAxes, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / out, bbox_inches="tight")
    plt.close(fig)
    return OUT / out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=pathlib.Path, default=RES,
                        help="Directory containing sweep_restraint.csv and sweep_aid.csv")
    args = parser.parse_args()
    RES = args.results.resolve()
    OUT = RES / "figures"
    OUT.mkdir(parents=True, exist_ok=True)
    print(fig_restraint())
    print(fig_aid())
