#!/usr/bin/env bash
# Reproduce every table, number and figure of the paper from the released fits.
# CPU only, about 2 minutes. Refitting (GPU) is separate: python scripts/fit.py
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/evaluate.py # Sec. V-B, V-C, Fig. 4 (3-D)
python scripts/residual.py # Table I, Sec. V-D
python scripts/image_space.py # Fig. 4 (2-D), Sec. V-B, V-D
python scripts/passive.py # Sec. V-D, Fig. 6
python scripts/make_figures.py # Figs. 1-6 -> outputs/figures
python scripts/check_results.py # compare with the numbers printed in the paper
