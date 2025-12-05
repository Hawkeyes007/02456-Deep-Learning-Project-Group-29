from __future__ import annotations
import os
import matplotlib.pyplot as plt


def plot_coverage_vs_target(alpha: float, empirical: float, outpath: str):
    target = 1.0 - alpha
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.figure()
    plt.axhline(target, linestyle="--", label=f"Target {100*target:.0f}%")
    plt.bar(["Empirical"], [empirical])
    plt.ylim(0, 1)
    plt.ylabel("Coverage")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_hist(values, title: str, outpath: str, xlabel: str):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.figure()
    plt.hist(values, bins=30)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
