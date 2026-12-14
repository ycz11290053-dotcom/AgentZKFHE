import json
import os

import matplotlib.pyplot as plt
import numpy as np


def tex(s: str) -> str:
    """Restore LaTeX math delimiters at runtime using chr(36)."""
    return s.replace("#", chr(36))


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.normpath(
        os.path.join(script_dir, "..", "results", "b1_joint_quant.json")
    )
    out_pdf = os.path.join(script_dir, "fig4_quantization_utility.pdf")
    out_png = os.path.join(script_dir, "fig4_quantization_utility.png")

    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Exact MATLAB / BioZKFHE Fig. 4 palette
    c_blue = "#0072BD"
    c_orange = "#D95319"
    c_purple = "#7E2F8E"
    c_black = "#000000"
    c_grid = "#DCDCDC"
    c_spine = "#B0B0B0"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.85), dpi=300)
    plt.subplots_adjust(left=0.075, right=0.925, bottom=0.16, top=0.88, wspace=0.33)

    panels = [
        {
            "ax": axes[0],
            "env": "routing",
            "title": tex(r"(a) Routing (#L = 128#, #M = 8#)"),
            "right_key": "delay",
            "right_label": "Mean Delay (steps)",
            "right_legend": "Mean Delay",
            "right_ylim": (7.10, 7.20),
            "right_yticks": [7.10, 7.12, 7.14, 7.16, 7.18, 7.20],
            "tol_xy": (3.08, 1.045),
            "tol_va": "bottom",
            "base_x": 0.02,
            "base_dy": -0.0035,
            "base_va": "top",
        },
        {
            "ax": axes[1],
            "env": "battle",
            "title": tex(r"(b) Battle (#L = 128#, #M = 8#)"),
            "right_key": "kd_ratio",
            "right_label": "Kill-Death Ratio",
            "right_legend": "K/D Ratio",
            "right_ylim": (2.00, 2.30),
            "right_yticks": [2.00, 2.06, 2.12, 2.18, 2.24, 2.30],
            "tol_xy": (3.08, 0.955),
            "tol_va": "top",
            "base_x": 0.55,
            "base_dy": 0.007,
            "base_va": "bottom",
        },
    ]

    for cfg in panels:
        ax = cfg["ax"]
        ax_r = ax.twinx()
        env_data = data["envs"][cfg["env"]]
        fp32_ref = env_data["fp32_edge_local"]

        # Select usable tiers: (4, 32), (5, 64), (6, 128), (8, 256)
        pts = [pt for pt in env_data["points"] if int(pt["v_bits"]) >= 4]
        x = np.arange(len(pts))
        x_labels = [f"({int(pt['v_bits'])}, {int(pt['Q_w'])})" for pt in pts]

        loss_vals = [float(pt["rel_reward_loss_vs_edge_fp32_pct"]) for pt in pts]
        right_vals = [float(pt[cfg["right_key"]]) for pt in pts]
        base_right = float(fp32_ref[cfg["right_key"]])

        # Background grid
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", linewidth=0.65, color=c_grid, alpha=0.9)

        # Horizontal reference lines
        ax.axhline(1.0, color=c_purple, linestyle="--", linewidth=1.35, zorder=2)
        ax_r.axhline(base_right, color=c_black, linestyle="--", linewidth=1.25, zorder=2)

        # Left curve: Reward Loss (%)
        l1 = ax.plot(
            x,
            loss_vals,
            color=c_blue,
            linestyle="-",
            linewidth=1.65,
            marker="o",
            markersize=5.8,
            markerfacecolor="white",
            markeredgecolor=c_blue,
            markeredgewidth=1.45,
            label="Reward Loss",
            zorder=4,
        )

        # Right curve: Delay or K/D Ratio
        l2 = ax_r.plot(
            x,
            right_vals,
            color=c_orange,
            linestyle="--",
            linewidth=1.65,
            marker="s",
            markersize=5.6,
            markerfacecolor="white",
            markeredgecolor=c_orange,
            markeredgewidth=1.45,
            label=cfg["right_legend"],
            zorder=4,
        )

        # Annotations placed in open regions
        ax.text(
            cfg["tol_xy"][0],
            cfg["tol_xy"][1],
            "Tolerance",
            color=c_purple,
            fontsize=9.2,
            fontweight="bold",
            ha="right",
            va=cfg["tol_va"],
            zorder=5,
        )
        ax_r.text(
            cfg["base_x"],
            base_right + cfg["base_dy"],
            "Baseline",
            color=c_black,
            fontsize=9.2,
            fontweight="bold",
            ha="left",
            va=cfg["base_va"],
            zorder=5,
        )

        # Titles & Labels
        ax.set_title(cfg["title"], fontsize=10.8, fontweight="bold", pad=8)
        ax.set_xlabel(
            tex(r"Quantization Setting (#b_v#-bit, #Q_w#)"),
            fontsize=9.8,
            fontweight="bold",
            labelpad=5,
        )
        ax.set_ylabel(
            "Reward Loss (%)", fontsize=9.8, fontweight="bold", color=c_blue, labelpad=4
        )
        ax_r.set_ylabel(
            cfg["right_label"],
            fontsize=9.8,
            fontweight="bold",
            color=c_orange,
            rotation=270,
            labelpad=15,
        )

        # Axis limits & ticks
        ax.set_xlim(-0.18, len(pts) - 1 + 0.18)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.8)

        ax.set_ylim(-0.06, 2.00)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_yticklabels(["0", "0.5", "1", "1.5", "2"], fontsize=8.8)

        ax_r.set_ylim(*cfg["right_ylim"])
        ax_r.set_yticks(cfg["right_yticks"])
        ax_r.set_yticklabels([f"{v:.2f}" for v in cfg["right_yticks"]], fontsize=8.8)

        # Spine & tick coloring
        ax.tick_params(axis="x", colors="#444444", length=3.5, width=0.8)
        ax.tick_params(axis="y", colors=c_blue, length=3.5, width=0.8)
        ax_r.tick_params(axis="y", colors=c_orange, length=3.5, width=0.8)

        for sp in ("top", "bottom"):
            ax.spines[sp].set_color(c_spine)
            ax_r.spines[sp].set_color(c_spine)
        ax.spines["left"].set_color(c_spine)
        ax.spines["right"].set_visible(False)
        ax_r.spines["left"].set_visible(False)
        ax_r.spines["right"].set_color(c_spine)

        # Combined legend (sharp black border, top right)
        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        leg = ax_r.legend(
            lines,
            labels,
            loc="upper right",
            frameon=True,
            fancybox=False,
            framealpha=1.0,
            edgecolor="black",
            facecolor="white",
            fontsize=8.6,
            handlelength=2.1,
            borderpad=0.45,
        )
        leg.get_frame().set_linewidth(0.85)

    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved PDF] {out_pdf}")
    print(f"[Saved PNG] {out_png}")


if __name__ == "__main__":
    main()