"""VALIDATION_SIM: plot steady command probes and the measured braking pilots."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    samples = json.loads((args.folder / "steady_region_screen.json").read_text())["boundary"]
    colors = {"admissible_trim": "#187968", "unresolved": "#b36a18",
              "excluded_constant_relative_equilibrium": "#9f3853"}
    levels = (.2, .4, .8, 1.6)
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.7), sharex=True, sharey=True)
    for mu, ax in zip(levels, axes):
        for label, color in colors.items():
            selected = [r["command"] for r in samples if r["mu"] == mu and r["classification"] == label]
            if selected:
                vx, wz = np.array(selected).T[:2]
                ax.scatter(vx, wz, s=20, color=color, label=label)
        sweep = np.linspace(.02, 1.5, 400)
        curve = np.minimum(3., mu*9.81/sweep)
        for sign in (-1, 1):
            ax.plot(sign*sweep, curve, "--", lw=.8, color=".4")
            ax.plot(sign*sweep, -curve, "--", lw=.8, color=".4")
        ax.set(title=f"Friction coefficient {mu:g}", xlabel="Body forward speed (m/s)")
    axes[0].set(ylabel="Body yaw rate (rad/s)", xlim=(-1.55, 1.55), ylim=(-3.15, 3.15))
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles, ["Trim found", "Unresolved", "Excluded by friction bound"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .08))
    fig.suptitle("Five-axis command probes projected onto speed and yaw")
    fig.text(.5, .035, "Every point includes different sampled roll, pitch and height. Dashed lines show |vx·ωz| = μg.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0., .17, 1., .96))
    fig.savefig(args.folder / "steady_region_screen.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.6), sharey=True)
    with np.load(args.folder / "feedback_braking.npz") as traces:
        for ax, prefix, title in zip(axes, ("high_reverse_brake", "low_friction_brake"),
                                     ("High-posture reverse", "Low-friction forward")):
            for domain, label, color in (
                ("sim1_sphere", "Sphere, impratio 1", "#187968"),
                ("sim100_sphere", "Sphere, impratio 100", "#9f3853"),
                ("sim1_cylinder", "Cylinder, impratio 1", "#275caa"),
            ):
                a = traces[f"{prefix}_{domain}_jerk_limited"]
                keep = a[:, 0] <= 3.5
                ax.plot(a[keep, 0], a[keep, 13], color=color, label=label)
            ax.plot(a[keep, 0], np.abs(a[keep, 1]), color=".2", ls="--", label="Applied speed magnitude")
            ax.axhline(.10, color=".5", lw=.7, ls=":", label="Stop speed threshold")
            ax.set(title=title, xlabel="Time from request (s)")
    axes[0].set(ylabel="Planar speed (m/s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0., .18, 1., 1.))
    fig.savefig(args.folder / "braking_pilots.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
