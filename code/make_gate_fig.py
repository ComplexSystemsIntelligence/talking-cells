"""Figure for the qualification gate: do three learnable strategies separate?"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from crl.runner import Simulation
from qualification import l1_config, FixedHarvest, TemporalRestraint

OUT = pathlib.Path(__file__).parent / "figures"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 220,
                     "legend.frameon": False})

ARMS = [("B0  always the maximum", "#b02418", lambda c: FixedHarvest(c.h_max)),
        ("B-safe  always 0.75x",   "#1f5fa8", lambda c: FixedHarvest(0.75 * c.h_max)),
        ("B1c  cut when falling",  "#2a7f4f", lambda c: TemporalRestraint())]


def run(h_max, seeds=(0, 1, 2), T_ep=300):
    out = {}
    for name, col, mk in ARMS:
        runs = []
        for s in seeds:
            cfg = l1_config(h_max=h_max, T_ep=T_ep, seed=s)
            fr = Simulation(cfg, lambda a, x, r: mk(cfg), label=name).run()
            fr["series"].attrs["stop_reason"] = fr["stop_reason"]
            runs.append(fr["series"])
        out[name] = (col, runs)
    return out


def fig(out_name="f13_gate.png"):
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 3.9), sharex=True)
    for row, h in enumerate((2.0, 4.0)):
        data = run(h)
        for name, (col, runs) in data.items():
            for k, ser in enumerate(runs):
                t = np.arange(1, len(ser) + 1)
                lab = name if k == 0 else None
                ax[row, 0].plot(t, ser["stock_frac"], color=col, lw=1.0,
                                alpha=0.85, label=lab)
                ax[row, 1].plot(t, ser["pop"], color=col, lw=1.0, alpha=0.85)
                if len(ser) and ser.attrs.get("stop_reason") != "horizon":
                    ax[row, 0].plot(t[-1], ser["stock_frac"].iloc[-1], "x", color=col, ms=5)
                    ax[row, 1].plot(t[-1], ser["pop"].iloc[-1], "x", color=col, ms=5)
        ax[row, 0].set_ylabel("standing stock $/K$")
        ax[row, 1].set_ylabel("population")
        ax[row, 0].set_ylim(0, 1.0)
        ax[row, 0].text(0.98, 0.06, f"$h_{{\\max}}={h}$", ha="right",
                        transform=ax[row, 0].transAxes, fontsize=8)
        ax[row, 1].text(0.98, 0.92, f"$h_{{\\max}}={h}$", ha="right", va="top",
                        transform=ax[row, 1].transAxes, fontsize=8)
    ax[1, 0].set_xlabel("step")
    ax[1, 1].set_xlabel("step")
    ax[0, 0].legend(fontsize=6.5, loc="lower left")
    ax[0, 0].set_title("the condition qualifies: three strategies, three outcomes,"
                       " all alive", fontsize=8, loc="left")
    ax[1, 0].set_title("stress condition: outcomes across strategies",
                       fontsize=8, loc="left")
    fig.tight_layout()
    destination = OUT / out_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, default=OUT / "f13_gate.png")
    print(fig(parser.parse_args().output))
