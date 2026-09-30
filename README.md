# A Debye–Waller Temperature for Computed Diffraction References

This repository contains the data behind the manuscript: the processed tables
used for the figures and supporting tables, the literature Debye–Waller values
used as references, the figure panels, and the scripts that regenerate the
tables and figures.

Seven calculations: **As, Sb, Bi** (A7, `hR2`, `R-3m`), **Bi_SOC** (same, with
spin–orbit coupling), and **C, Si, Ge** (`cF8`, diamond).

- **Raw first-principles data (not included):** the AFLOW/VASP inputs and
  outputs of the seven calculations are not distributed with this repository.
  They are available through CHAOS, <https://chaos.s4e.ai>.
- **`data/processed/`:** Analysis tables (CSV) for the figures and supporting
  tables: `B(T)` curves, residuals, benchmark metrics, phonon descriptors, and
  the Sb powder-pattern analysis. `computational_cost.csv` holds the As, Sb and
  Bi core-hours quoted in the Methods. `apl_phonon_dos.csv` (phonon DOS of the
  seven calculations), `Bi_noSOC_PHDOSCAR_dos.csv` and `Sb_structure.csv`
  (relaxed Sb cell) hold the values the figure scripts plot.
  `Sb_window_comparison.csv` holds the Sb intensity-error comparison over
  10–100° and 10–180° 2θ (Supporting Information). The `NaCl_*` files are the
  AFLOW XRD peak lists behind Fig. 1(b), computed for the relaxed NaCl lattice
  (`NaCl_CONTCAR.static`, Cu Kα₁) without a Debye–Waller factor and with an
  isotropic Debye–Waller factor at Θ_D = 320 K and T = 0, 90, 600 K.
- **`data/literature/`:** Experimental and reference `B(T)` values, one row per
  point, with the cited source and the table or figure each value came from.
  The As/Sb/Bi neutron `B` values were read from the filled (neutron) markers
  of figure 3 of Fischer, Sosnowska and Szymanski, *J. Phys. C* **11**, 1043
  (1978), and their measurement temperatures are taken from Table 1 of the same
  paper. The values were checked against a calibrated reading of figure 3;
  points found to belong to the x-ray or Mössbauer series were removed or
  replaced, and are kept in the file with `flag = excluded`. See the file header
  for details. The benchmark tables read these values from
  `scripts/vendor/dwf_plot_config.py`.
- **Empirical reference curve:** the Debye expression evaluated at Fischer et
  al.'s elastic-constant Debye temperatures (Table 3: As 229 K, Sb 204 K,
  Bi 112 K). The curve digitized from their figure 3 is kept in
  `dwf_plot_config.py` and `data/literature/` for provenance only.
- **`figures/`:** the figure panels (PDF) written by the figure scripts, one
  per panel used in the manuscript: `figures/main/` for the main text,
  `figures/si/` for the Supporting Information.

## Scripts

`scripts/` renders the figure panels from the tables in `data/processed/`,
rebuilds the tables that are computed from other tables, and rewrites the two
`data/literature/` files from the values recorded in their generators.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
MPLBACKEND=Agg python3 scripts/run_all.py --check   # regenerate, then compare (under a minute)
```

`MPLBACKEND=Agg` selects matplotlib's non-interactive backend, which an
unattended run (no display, e.g. over ssh or in CI) needs.

`run_all.py` runs the table generators in dependency order, then the figure
scripts, and stops at the first failure; `--tables-only` skips the figures.
The generators that parse the raw AFLOW/VASP outputs run only with
`--from-raw`, which expects them in `data/dft_raw/<material>/`, one directory
per calculation (`As`, `Sb`, `Bi`, `Bi_SOC`, `C`, `Si`, `Ge`), `.xz`-compressed;
`scripts/paths.py` lists the files read (`RAW_FILES`, `COST_OUTCARS`).
Scripts can also be run one at a time, e.g.
`MPLBACKEND=Agg python3 scripts/figures/fig05_Bi_phonon_dos.py`. The only ordering constraint
between figure scripts is that `fig04_Sb_pattern.py` must run before
`fig04_panel_b_waterfall.py` and `fig04_panel_c_metrics.py`, which read the
tables it writes.

- Tables overwrite the files in `data/processed/` and `data/literature/`;
  `git status` shows what changed and `git checkout data/` restores them.
- Renders overwrite the PDFs in `figures/main/` and `figures/si/` (with other
  matplotlib versions they differ slightly, see below; `git checkout figures/`
  restores them). Each script's output goes to `logs/`, which is not tracked.
- Figs. 1–6 and SI Figs. S1–S2 were assembled from these panels by hand, with
  the panel letters and some labels added at that stage. SI Fig. S3 is used as
  rendered. The schematic of Fig. 1(a) (structure rendering and illustrations)
  and the table-of-contents graphic are not script-generated.

With the versions in `requirements.txt`, `--check` reproduces every tracked
table byte for byte, with or without `--from-raw`. (It also lists the untracked
files it writes as new: a summary memo and the LaTeX rows of the Sb window
comparison, and with `--from-raw` three more LaTeX table fragments.) Other library versions can change a
few values in the last printed digit, or which member of a symmetry-equivalent
reflection family labels a row of `pattern_error_propagation.csv` and
`Sb_pc4_peaks_table.csv` (e.g. `0,-1,-11` instead of `-1,0,-11`); the numbers
are unaffected.

The PDFs in `figures/` were rendered with matplotlib 3.8.2 and numpy 1.26.4,
and a re-run of the figure and SI-figure scripts with those versions reproduces
them byte for byte (the PDFs carry no creation date). Later matplotlib versions
lay out text slightly differently, so labels can move slightly and
`bbox_inches="tight"` panels can change size a little. The table generators need numpy >= 2.0,
so use a second environment for an exact figure re-render:

```bash
python3.12 -m venv .venv-fig && source .venv-fig/bin/activate   # these pins have no wheels for 3.13+
pip install "matplotlib==3.8.2" "numpy==1.26.4" scipy pandas seaborn
MPLBACKEND=Agg python3 scripts/figures/fig02_AsSbBi_comparison.py   # etc.
```

(`fig04_Sb_pattern.py` also rewrites `Sb_pc4_peaks_table.csv`; with these
versions three symmetry-equivalent rows get a different hkl label, as above.)

## Citation

T. Li, G. Han, X. Xu, J. Hu, and C. Oses,
*A Debye–Waller temperature for computed diffraction references*,
manuscript in preparation.

If you use the values in `data/literature/`, please also cite the original
sources listed there.

## License

Copyright © 2026 Entropy for Energy Lab, Johns Hopkins University.

Released under the MIT License; see `LICENSE`. The MIT terms also cover the
data files in this repository. They do not and cannot cover material owned by
others:

- The experimental Debye–Waller values in `data/literature/` are derived from
  published papers, cited per row. The papers themselves are not redistributed
  here. Reuse of those numbers should cite the original sources listed there,
  not only this repository.
- The tables in `data/processed/` are derived from AFLOW and VASP runs
  performed by the authors. The programs that produced them are not included
  and carry their own licences.
