#!/usr/bin/env python3
"""Render the NaCl panels of manuscript Fig. 1(b).

Simulated Cu K-alpha1 NaCl patterns for a static lattice and for isotropic
Debye corrections at 0, 90 and 600 K with Theta_D = 320 K. Fig. 1 is
assembled by hand; this script writes the three data panels it uses
(figures/main/):

  fig01_panel_b_3d_nolabel.pdf          3D waterfall of the four treatments,
                                        Gaussian-broadened, no text
  fig01_panel_b_highangle_nolabel.pdf   95-165 deg overlay on a shared
                                        absolute scale (the inset), no text
  fig01_panel_b_legend.pdf              vertical legend of the four treatments

Inputs (data/processed/): AFLOW XRD peak lists computed for the relaxed NaCl
lattice (NaCl_CONTCAR.static), Cu K-alpha1, without a Debye-Waller factor
(NaCl_xrd_peaks_static.txt) and with an isotropic Debye-Waller factor at
Theta_D = 320 K and T = 0, 90, 600 K (NaCl_xrd_peaks_T*K_ThetaD320K.txt).
Columns: h k l, d, F(real), F(imag), |F|, 2theta, I (normalized to 100), M,
...

Each peak list is renormalized to its strongest reflection, reflections at the
same 2theta are summed, and the sticks are broadened with a Gaussian of
sigma = 0.35 deg. In the waterfall each treatment is normalized to its own
maximum; in the high-angle overlay all four share the static pattern's scale.

Ported from TEX/PICS/XRD_data/xrd_dwf_3d.py (and xrd_dwf_stems.py), which
produced the panels in the 2026-05 Fig. 1; same data, settings and styling.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Every path resolves through scripts/paths.py, the single source of truth for
# this package. Nothing outside the repository root is read or written.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import FIGURES_MAIN, PROCESSED, ensure_output_dirs  # noqa: E402

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
mpl.rcParams["mathtext.fontset"] = "dejavusans"
mpl.rcParams["axes.linewidth"] = 0.8

# (key, peak-list file, legend label)
DATASETS = [
    ("noDWF", "NaCl_xrd_peaks_static.txt", "no DWF"),
    ("dwf0K", "NaCl_xrd_peaks_T0K_ThetaD320K.txt", "DWF @ 0 K"),
    ("dwf90K", "NaCl_xrd_peaks_T90K_ThetaD320K.txt", "DWF @ 90 K"),
    ("dwf600K", "NaCl_xrd_peaks_T600K_ThetaD320K.txt", "DWF @ 600 K"),
]

TWO_TH_MIN, TWO_TH_MAX = 15.0, 165.0
SIGMA_DEG = 0.35
HIGHANGLE_LO = 95.0  # start of the high-angle window, also highlighted in 3D

# Front-to-back order on the waterfall (600 K in front, static at the back);
# drawing goes back to front so the front ribbon paints on top.
PLOT_ORDER = ["dwf600K", "dwf90K", "dwf0K", "noDWF"]
DRAW_ORDER = list(reversed(PLOT_ORDER))


def treatment_colors() -> dict[str, str]:
    """Static pattern near-black; 0/90/600 K sampled cold-to-hot from RdYlBu_r."""
    cmap = mpl.colormaps["RdYlBu_r"]
    lo, hi, t_max = 0.08, 0.95, 600.0
    colors = {key: mcolors.to_hex(cmap(lo + t / t_max * (hi - lo)))
              for key, t in (("dwf0K", 0.0), ("dwf90K", 90.0), ("dwf600K", 600.0))}
    colors["noDWF"] = "#1a1a1a"
    return colors


COLORS = treatment_colors()
LEGEND = {key: label for key, _, label in DATASETS}


def load_peaks(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """2theta and intensity (renormalized to 100) of one AFLOW peak list,
    with reflections at the same 2theta (e.g. 511/333) summed."""
    data = np.loadtxt(path, skiprows=1, dtype=float, ndmin=2)
    order = np.argsort(data[:, 7])
    two_theta, intensity = data[order, 7], data[order, 8]
    out_t, out_i = [], []
    i = 0
    while i < len(two_theta):
        j = i
        while j + 1 < len(two_theta) and abs(two_theta[j + 1] - two_theta[i]) < 1e-3:
            j += 1
        out_t.append(two_theta[i])
        out_i.append(intensity[i:j + 1].sum())
        i = j + 1
    out_t, out_i = np.array(out_t), np.array(out_i)
    return out_t, out_i / out_i.max() * 100.0


def load_all() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    bundles = {}
    for key, name, _ in DATASETS:
        two_theta, intensity = load_peaks(PROCESSED / name)
        keep = (two_theta >= TWO_TH_MIN) & (two_theta <= TWO_TH_MAX)
        bundles[key] = (two_theta[keep], intensity[keep])
    return bundles


def broaden(two_theta: np.ndarray, intensity: np.ndarray, x: np.ndarray) -> np.ndarray:
    profile = np.zeros_like(x)
    for t, i in zip(two_theta, intensity):
        profile += i * np.exp(-0.5 * ((x - t) / SIGMA_DEG) ** 2)
    return profile


def fig_waterfall(bundles) -> plt.Figure:
    """3D waterfall; each treatment normalized to its own maximum."""
    x = np.linspace(TWO_TH_MIN, TWO_TH_MAX, 2000)
    n = len(x)
    y_pos = {key: float(i) for i, key in enumerate(PLOT_ORDER)}

    fig = plt.figure(figsize=(13.0, 6.0))
    ax = fig.add_axes((-0.02, -0.04, 1.04, 1.06), projection="3d")

    # Floor patch marking the high-angle window, drawn first (behind ribbons).
    y_front, y_back = -0.45, len(PLOT_ORDER) - 1 + 0.45
    ax.add_collection3d(Poly3DCollection(
        [[(HIGHANGLE_LO, y_front, 0), (TWO_TH_MAX, y_front, 0),
          (TWO_TH_MAX, y_back, 0), (HIGHANGLE_LO, y_back, 0)]],
        facecolors=[(1.0, 0.82, 0.25, 0.22)], edgecolors="none", linewidths=0))

    for key in DRAW_ORDER:
        z = broaden(*bundles[key], x)
        z = z / z.max() * 100.0
        r, g, b = mcolors.to_rgb(COLORS[key])
        ax.plot_surface(np.array([x, x]), np.full((2, n), y_pos[key]),
                        np.array([np.zeros(n), z]), color=(r, g, b, 0.45),
                        linewidth=0, antialiased=True, shade=False)
        ax.plot(x, np.full(n, y_pos[key]), z, color=COLORS[key], lw=1.8, alpha=0.98)

    slots = np.arange(len(PLOT_ORDER), dtype=float)
    ax.set_xlim(TWO_TH_MIN, TWO_TH_MAX)
    ax.set_ylim(-0.5, len(PLOT_ORDER) - 1 + 0.5)
    ax.set_zlim(0, 112)
    ax.view_init(elev=20, azim=-58)
    ax.set_box_aspect((2.66, 1.0, 1.0))
    # Axis frame and tick marks only; the text is added in the assembled figure.
    ax.set_xticks([30, 60, 90, 120, 150])
    ax.set_xticklabels([""] * 5)
    ax.set_yticks(slots)
    ax.set_yticklabels([""] * len(slots))
    ax.set_zticks([0, 50, 100])
    ax.set_zticklabels([""] * 3)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_visible(False)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"].update({"color": (1, 1, 1, 0), "linewidth": 0.0})
    return fig


def fig_highangle(bundles) -> plt.Figure:
    """95-165 deg overlay; all treatments on the static pattern's scale."""
    x = np.linspace(TWO_TH_MIN, TWO_TH_MAX, 2000)
    profiles = {key: broaden(*bundles[key], x) for key in bundles}
    scale = profiles["noDWF"].max()
    window = (x >= HIGHANGLE_LO) & (x <= TWO_TH_MAX)
    y_top = max(1.0, max((p[window] / scale * 100.0).max() for p in profiles.values()) * 1.15)

    colors = dict(COLORS, noDWF="black")
    widths = {"noDWF": 1.7, "dwf0K": 1.9, "dwf90K": 1.9, "dwf600K": 2.1}

    fig, ax = plt.subplots(figsize=(4.34, 3.8))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.16, top=0.90)
    ax.set_facecolor((1.0, 0.97, 0.82))
    for key in ["noDWF", "dwf0K", "dwf90K", "dwf600K"]:
        ax.plot(x[window], profiles[key][window] / scale * 100.0,
                color=colors[key], lw=widths[key], alpha=0.95)
    ax.set_xlim(HIGHANGLE_LO, TWO_TH_MAX)
    ax.set_ylim(0.0, y_top)
    ax.tick_params(axis="both", direction="in", top=True, right=True,
                   length=4.0, width=0.9, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(1.0)
    return fig


def fig_legend() -> plt.Figure:
    handles = [Line2D([0], [0], color=COLORS[key], lw=2.4, label=LEGEND[key])
               for key in PLOT_ORDER]
    fig = plt.figure(figsize=(2.2, 1.4))
    fig.patch.set_alpha(0.0)
    fig.legend(handles=handles, loc="center", ncol=1, frameon=False, fontsize=10.5,
               handlelength=2.0, handletextpad=0.5, columnspacing=1.6,
               borderaxespad=0.0)
    return fig


def save_pdf(fig: plt.Figure, name: str, *, tight: bool, transparent: bool) -> None:
    # A tight bbox crops 3D axes and distorts their aspect, so the waterfall is
    # saved on its full canvas. No CreationDate, so a re-run with the same
    # libraries is byte-identical.
    kwargs = dict(facecolor="none" if transparent else "white", transparent=transparent,
                  metadata={"CreationDate": None})
    if tight:
        kwargs["bbox_inches"] = "tight"
    path = FIGURES_MAIN / name
    fig.savefig(path, **kwargs)
    plt.close(fig)
    print(f"[fig01] wrote {path}")


def main() -> None:
    ensure_output_dirs()
    bundles = load_all()
    for key, name, label in DATASETS:
        two_theta, intensity = bundles[key]
        print(f"[fig01] {label:12s} {name:38s} {len(two_theta):3d} reflections, "
              f"strongest at 2theta = {two_theta[int(np.argmax(intensity))]:.2f} deg")
    save_pdf(fig_waterfall(bundles), "fig01_panel_b_3d_nolabel.pdf", tight=False, transparent=True)
    save_pdf(fig_highangle(bundles), "fig01_panel_b_highangle_nolabel.pdf", tight=True,
             transparent=False)
    save_pdf(fig_legend(), "fig01_panel_b_legend.pdf", tight=True, transparent=True)


if __name__ == "__main__":
    main()
