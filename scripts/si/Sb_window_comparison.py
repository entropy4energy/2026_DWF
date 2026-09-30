"""Sb per-reflection intensity error over 10-100 deg versus 10-180 deg (SI table).

Checks whether the large scalar-model intensity errors of Fig. 4 persist below
100 deg 2theta. For each displacement treatment it reports, in each window, the
largest |dI/I| = |I_model - I_ref| / I_ref over the nonzero Sb reflections, the
2theta of that reflection, and the reference intensity of that reflection
relative to the strongest reference peak.

Reads only data/processed/Sb_pc4_peaks_table.csv, written by
figures/fig04_Sb_pattern.py (Cu K-alpha1, T = 293 K, reference = the
neutron-derived B_iso of Fischer et al. 1978). Run it after that script.

Output:
  data/processed/Sb_window_comparison.csv
  data/processed/Sb_window_comparison_table.tex   (LaTeX rows for the SI table)

Cross-check: the 70-180 deg maxima must reproduce Table III
(data/processed/pattern_error_propagation_summary.csv) for Sb.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PROCESSED  # noqa: E402

PEAKS_CSV = PROCESSED / "Sb_pc4_peaks_table.csv"
TABLE3_CSV = PROCESSED / "pattern_error_propagation_summary.csv"
OUT_CSV = PROCESSED / "Sb_window_comparison.csv"
OUT_TEX = PROCESSED / "Sb_window_comparison_table.tex"

WINDOWS = [(10.0, 100.0), (10.0, 180.0)]
CHECK_WINDOW = (70.0, 180.0)
CHECK_TOL_PCT = 0.01

# key, peaks-table column prefix, label, key in pattern_error_propagation_summary
TREATMENTS = [
    ("static", "I_no_DWF_static_B=", "no DWF (static)", "static"),
    ("empirical", "I_empirical_digitized_reference_B=", "empirical Debye", "empirical"),
    ("elastic", "I_elastic-derived_Debye_B=", "elastic-property-derived Debye", "elastic"),
    ("quasi_harmonic", "I_quasi-harmonic_Debye_B=", "quasi-harmonic Debye", "quasi_harmonic"),
    ("harmonic", "I_harmonic_phonon_spectrum_isotropic_B=", "harmonic phonon", "harmonic"),
]
REF_PREFIX = "I_experimental_Fischer_1978_B="

# Same rule as figures/fig04_panel_c_metrics.py: drop forbidden / zero peaks.
NONZERO_FRACTION = 1e-6


def find_column(fieldnames, prefix):
    match = [c for c in fieldnames if c.startswith(prefix)]
    if len(match) != 1:
        raise RuntimeError(f"expected one column starting with {prefix!r}, found {match}")
    return match[0]


def load_peaks():
    with PEAKS_CSV.open() as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fields = reader.fieldnames
    two_theta = np.array([float(r["two_theta_deg"]) for r in rows])
    ref_col = find_column(fields, REF_PREFIX)
    ref = np.array([float(r[ref_col]) for r in rows])
    models = {}
    for key, prefix, _label, _t3 in TREATMENTS:
        col = find_column(fields, prefix)
        models[key] = (float(col.split("_B=")[1]),
                       np.array([float(r[col]) for r in rows]))
    return two_theta, ref, float(ref_col.split("_B=")[1]), models


def window_max(two_theta, ref, model, lo, hi):
    keep = (two_theta >= lo) & (two_theta <= hi) & (ref > NONZERO_FRACTION * ref.max())
    idx = np.flatnonzero(keep)
    rel = np.abs(model[idx] - ref[idx]) / ref[idx] * 100.0
    j = idx[int(np.argmax(rel))]
    return float(rel.max()), float(two_theta[j]), float(ref[j] / ref.max() * 100.0), int(keep.sum())


def table3_sb():
    with TABLE3_CSV.open() as fh:
        rows = [r for r in csv.DictReader(ln for ln in fh if not ln.lstrip().startswith("#"))]
    return {r["treatment"]: float(r["max_abs_dI_over_I_pct_window"])
            for r in rows if r["material"] == "Sb"}


def main():
    two_theta, ref, b_ref, models = load_peaks()

    # cross-check against Table III
    t3 = table3_sb()
    worst = 0.0
    for key, _prefix, _label, t3_key in TREATMENTS:
        mx, _, _, _ = window_max(two_theta, ref, models[key][1], *CHECK_WINDOW)
        worst = max(worst, abs(mx - t3[t3_key]))
    if worst > CHECK_TOL_PCT:
        raise RuntimeError(f"70-180 deg maxima differ from Table III by {worst:.4f} pp")
    print(f"cross-check: 70-180 deg maxima match Table III (worst gap {worst:.4f} pp)")

    rows = []
    for key, _prefix, label, _t3 in TREATMENTS:
        b_model, intensities = models[key]
        row = {"treatment": key, "treatment_label": label,
               "B_model_A2": f"{b_model:.4f}", "B_ref_A2": f"{b_ref:.4f}"}
        for lo, hi in WINDOWS:
            mx, tth, irel, n = window_max(two_theta, ref, intensities, lo, hi)
            tag = f"{lo:.0f}_{hi:.0f}"
            row[f"max_abs_dI_over_I_pct_{tag}"] = f"{mx:.2f}"
            row[f"two_theta_at_max_deg_{tag}"] = f"{tth:.2f}"
            row[f"I_rel_strongest_ref_pct_{tag}"] = f"{irel:.2f}"
            row[f"n_reflections_{tag}"] = str(n)
        rows.append(row)

    with OUT_CSV.open("w", newline="") as fh:
        fh.write("# Sb, Cu K-alpha1, 293 K; reference = neutron-derived B_iso "
                 f"{b_ref:.4f} A^2 (Fischer et al. 1978).\n"
                 "# max |dI/I| over nonzero reflections in each 2theta window; "
                 "I_rel = reference intensity of that reflection / strongest reference peak.\n")
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    tex = ["% treatment & B & [10-100]: max, 2theta, I_rel & [10-180]: max, 2theta, I_rel"]
    for r in rows:
        cells = [r["treatment_label"], f"{float(r['B_model_A2']):.3f}"]
        for lo, hi in WINDOWS:
            tag = f"{lo:.0f}_{hi:.0f}"
            cells += [f"{float(r[f'max_abs_dI_over_I_pct_{tag}']):.2f}",
                      f"{float(r[f'two_theta_at_max_deg_{tag}']):.2f}",
                      f"{float(r[f'I_rel_strongest_ref_pct_{tag}']):.1f}"]
        tex.append(" & ".join(cells) + r" \\")
    OUT_TEX.write_text("\n".join(tex) + "\n")

    print(f"{'treatment':32s} {'B':>6s} | {'10-100: max':>11s} {'2th':>7s} {'I_rel':>6s} | "
          f"{'10-180: max':>11s} {'2th':>7s} {'I_rel':>6s}")
    for r in rows:
        print(f"{r['treatment_label']:32s} {r['B_model_A2']:>6s} | "
              f"{r['max_abs_dI_over_I_pct_10_100']:>10s}% {r['two_theta_at_max_deg_10_100']:>7s} "
              f"{r['I_rel_strongest_ref_pct_10_100']:>5s}% | "
              f"{r['max_abs_dI_over_I_pct_10_180']:>10s}% {r['two_theta_at_max_deg_10_180']:>7s} "
              f"{r['I_rel_strongest_ref_pct_10_180']:>5s}%")
    print(f"Wrote {OUT_CSV}\nWrote {OUT_TEX}")


if __name__ == "__main__":
    main()
