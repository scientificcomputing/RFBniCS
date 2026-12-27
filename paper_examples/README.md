# Scripts of the paper's figures

Each script makes one figure of *RFBniCS: An open-source simulation framework for redox flow
batteries*. The scripts are notebooks in jupytext's light format, like the demos: each states the
mathematics it solves, holds its parameters in a table at its start, and writes its figure and
data to the folder `results` of the working directory. Run one as a script, e.g.
`python3 ucc_wang_comparison.py`, or open it as a notebook with jupytext.

| Figure | Script | Output | Status |
|---|---|---|---|
| 1 | — | schematic of a redox flow battery | no script |
| 2 | — | schematics of the 1D, 2D and 3D domains | no script |
| 3 | [`ucc_limit_approach.py`](ucc_limit_approach.py) | `ucc_limit_approach_concentrations.pdf`, `ucc_limit_approach_overpotential.pdf`, a CSV of the profiles per inlet velocity | ready |
| 4 | [`ucc_wang_comparison.py`](ucc_wang_comparison.py) | `ucc_wang_overpotential.pdf`, `ucc_wang_error.pdf`, `ucc_wang_runtime.pdf`, `ucc_wang_refinement.csv` | ready; Wang et al.'s curves need [`wang_et_al`](wang_et_al/README.md) first |
| 5 | [`ese_limit_approach.py`](ese_limit_approach.py) | `ese_limit_approach_migration.pdf`, `ese_limit_approach_error.pdf`, a CSV of the measures per current density | ready |
| 6 | [`ese_pybamm_comparison.py`](ese_pybamm_comparison.py) | `ese_pybamm_overpotential.pdf`, `ese_pybamm_concentrations.pdf` | ready; PyBaMM's curves need the extra `paper-figures` |
| 7 | [`ese_pybamm_comparison.py`](ese_pybamm_comparison.py) | `ese_pybamm_error.pdf`, `ese_pybamm_runtime.pdf`, `ese_pybamm_refinement.csv` | ready |
| 8 | — | RfbFoam comparison | to do; needs RfbFoam's fields |
| 9 | — | time-step and mesh convergence of the transient 2D model | to do |
| 10 | — | one charge-rest-discharge cycle | to do |
| 11 | — | potentials and Faradaic current at two times | to do |

[`ftff_full_model.py`](ftff_full_model.py) makes no figure of the paper yet. It solves RfbFoam's
validation case with migration, every ion transported, and with an excess of supporting
electrolyte, and writes `ftff_full_model_polarization.pdf` and `ftff_full_model_h<size>.csv`.
Its finer mesh runs on 4 processes: `mpirun -n 4 python3 ftff_full_model.py` with
`SIZES = PAPER_SIZES`.

[`ftff_segregated.py`](ftff_segregated.py) makes no figure of the paper yet either. It solves the same
case's steady state with Newton's method, with RfbFoam's segregated passes, and with those passes as a
block Gauss-Seidel field split of PETSc, and writes `ftff_segregated_h<size>.csv`.

Figs. 6 and 7 compare RFBniCS with PyBaMM, which the extra `paper-figures` installs:

```bash
python3 -m pip install .[paper-figures]
cd paper_examples
MPLBACKEND=Agg python3 ese_pybamm_comparison.py
```

Without PyBaMM, the script still runs, and its figures leave PyBaMM out. Run it on an otherwise idle
machine: other jobs slow the solves and distort the runtimes of Fig. 7.
