# Exact Krein–Dirichlet-to-Neumann Law for Critical Braess Transitions in Quantum Graphs

Reproducible verification suite, 50-digit `mpmath` checks, figure generators, and LaTeX manuscript for:

> **The Exact Krein–Dirichlet-to-Neumann Law for Critical Braess Transitions in Quantum Graphs, Cubic Tangent Scaling, and Universal Multiplicity-2 Collapse**
> Lluis Eriksson (`editor@airr.science`, ORCID `0009-0006-7494-9040`)

## Contents
- `paper/main.tex` — Complete self-contained LaTeX manuscript (`amsart`).
- `scripts/verify_quantum_braess.py` — 50-digit `mpmath` verification of Theorem 4 and multi-graph Dirichlet-to-Neumann secular verification of Theorems 1–3 across intervals, asymmetric 3-stars (including the anti-equipotential $S=0, Q_M > 0$ sign transition), tadpoles, dumbbells, circles, equilateral stars, and pumpkins.
- `scripts/make_figures.py` — Generates vector figures `paper/figures/fig1_interval_laws.pdf` and `paper/figures/fig2_multigraph_and_mult2.pdf`.
- `tests/test_quantum_braess.py` — Automated pytest suite.
- `results/verification_report.json` — Archival numerical verification table.

## Quickstart
```bash
python scripts/verify_quantum_braess.py
pytest tests/test_quantum_braess.py -v
python scripts/make_figures.py
```

## License
- Manuscript (`paper/`): CC-BY-4.0
- Code (`scripts/`, `tests/`): MIT
