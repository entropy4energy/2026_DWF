"""DFT values the figure scripts plot, exported from data/dft_raw/ as CSV.

The raw AFLOW/VASP outputs are not distributed with this package (README.md,
Data), so the figure and SI scripts read these tables instead of the raw
files. Each value is copied as the text it has in the raw file (the Sb
lattice, which is scaled first, as the shortest round-tripping repr), so a
script that parses the CSV gets the same floats it got from the raw file.

  apl_phonon_dos.csv          frequency (THz) and phonon DOS columns of
                              aflow.apl.phonon_dos.out, all seven materials.
                              Read by the four SI scripts.
  Bi_noSOC_PHDOSCAR_dos.csv   energy (eV) and DOS columns of the Bi PHDOSCAR.
                              Read by fig05_Bi_phonon_dos.py.
  Sb_structure.csv            relaxed Sb cell (CONTCAR.static): lattice
                              vectors in Angstrom, scale factor applied, and
                              fractional coordinates. Read by
                              fig04_Sb_pattern.py.
"""

import csv
import lzma
import sys
from pathlib import Path

import numpy as np

# Every path resolves through scripts/paths.py, the single source of truth for
# this package. Nothing outside the repository root is read or written.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import MATERIALS, PROCESSED, calc_dir  # noqa: E402

APL_DOS_CSV = PROCESSED / "apl_phonon_dos.csv"
PHDOSCAR_CSV = PROCESSED / "Bi_noSOC_PHDOSCAR_dos.csv"
STRUCTURE_CSV = PROCESSED / "Sb_structure.csv"


def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Wrote {path.name}: {len(rows)} rows")


def apl_dos_rows(material):
    """Columns 0 (f, THz) and 3 (pDOS) of every data line, the two the SI
    scripts parse."""
    rows = []
    path = calc_dir(material) / "aflow.apl.phonon_dos.out.xz"
    with lzma.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.lstrip().startswith("#") or not line.strip():
                continue
            p = line.split()
            if len(p) < 4:
                continue
            try:  # the readers skip the same rows
                float(p[0]), float(p[3])
            except ValueError:
                continue
            rows.append([material, p[0], p[3]])
    if not rows:
        raise ValueError(f"No phonon-DOS rows found in {path}")
    return rows


def phdoscar_rows(material):
    """Columns 0 (energy, eV) and 1 (DOS) after the six-line header."""
    rows = []
    path = calc_dir(material) / "PHDOSCAR.xz"
    with lzma.open(path, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx < 6:
                continue
            p = line.split()
            if len(p) < 2:
                continue
            rows.append([p[0], p[1]])
    if not rows:
        raise ValueError(f"No phonon-DOS rows found in {path}")
    return rows


def structure_rows(material):
    """Lattice vectors (scale applied) and Direct coordinates of CONTCAR."""
    path = calc_dir(material) / "CONTCAR.static.xz"
    with lzma.open(path, "rt") as fh:
        lines = fh.readlines()
    scale = float(lines[1].strip())
    lattice = np.array(
        [[float(x) for x in lines[2 + i].split()] for i in range(3)]
    )
    if scale < 0:  # VASP scale = -|V| means volume in A^3
        current_vol = abs(np.linalg.det(lattice))
        lattice *= (abs(scale) / current_vol) ** (1.0 / 3.0)
    else:
        lattice *= scale
    labels = lines[5].split()
    counts = [int(n) for n in lines[6].split()]
    if not lines[7].strip().lower().startswith("d"):
        raise ValueError(f"Expected Direct coordinates in {path}")
    species = [label for label, n in zip(labels, counts) for _ in range(n)]
    rows = [["lattice", ""] + [repr(float(x)) for x in vector] for vector in lattice]
    for i, label in enumerate(species):
        rows.append(["atom", label] + lines[8 + i].split()[:3])
    return rows


def main():
    apl = [row for material in MATERIALS for row in apl_dos_rows(material)]
    write_csv(APL_DOS_CSV, ["material", "frequency_THz", "pdos"], apl)
    write_csv(PHDOSCAR_CSV, ["energy_eV", "dos"], phdoscar_rows("Bi"))
    write_csv(STRUCTURE_CSV, ["kind", "species", "x", "y", "z"], structure_rows("Sb"))


if __name__ == "__main__":
    main()
