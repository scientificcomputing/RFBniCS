# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # Segregated solves of the flow-through half-cell
#
# RfbFoam {footcite}`Barzegari2026` solves its half-cell in segregated passes:
# each field's equations in turn, with the latest values of the other fields.
# Such a pass is block Gauss-Seidel, a field split of PETSc, see the sumfem
# tutorial [Segregated solves](https://scientificcomputing.github.io/sumfem/main/docs/tutorials/14_segregated_solves.html).
# We solve the steady state of the case of `examples/ftff_validation.py` in
# three ways, and compare the iterations and the runtimes:
#
# - Newton's method with LU
# - Passes of block Gauss-Seidel, one per Newton step
# - Newton's method with GMRES, preconditioned by one pass
#
# We show how to:
#
# - Configure segregated passes with PETSc options alone
#
# We import the relevant packages:

# + tags=["hide-input"]
import functools
import importlib.util
import math
import pathlib
import time

from mpi4py import MPI

import pandas as pd
import sympy.physics.units as syu
import ufl
from IPython.display import display
from sumfem import discrete, solvers, symbolic
from sumfem.models import PorousMedium
from sumfem.symbolic.si import to_si

from rfbnics import meshes, parameters

# -

# The case, its flow and its half-cell are those of the validation example,
# which we load as a module:

spec = importlib.util.spec_from_file_location(
    "ftff_validation", pathlib.Path("../examples/ftff_validation.py")
)
ftff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ftff)

# ## The setup
#
# We read the materials, mesh the cell with cells of `SIZE` in mm, and create
# the flow and the half-cell:

# +
SIZE = 0.4
"""The cell size, in mm."""

materials = pathlib.Path("../examples")
electrolyte = parameters.load(materials / "iron_supported.toml")
felt_data = parameters.load(materials / "ftff_felt.toml")
couple = parameters.load(materials / "iron.toml")
felt = ftff.FELT
marked, domain = meshes.create_mesh(
    functools.partial(meshes.create_ftff_cell, felt=felt),
    SIZE,
    3,
    syu.millimeter,
    felt.thickness,
)
porosity, tortuosity = felt_data["porosity"], felt_data["tortuosity"]
medium = PorousMedium(
    "felt",
    domain,
    ("Electrode",),
    porosity=porosity,
    permeability=1.0 / to_si(felt_data["inverse_permeability"], 1 / syu.m**2) * syu.m**2,
    bruggeman_exponent=math.log(porosity / tortuosity) / math.log(porosity),
)
u, mu, rho, flow_systems, flow_bcs = ftff.create_flow(
    electrolyte, medium, domain, ftff.INLET_VELOCITY["fast"], 2
)
cell = ftff.create_half_cell(electrolyte, medium, felt_data, couple, domain, u, mu, rho, "fv")
# -

# We set the time derivatives to zero and discretize the steady system with
# the flow, which we solve first:

# +
steady = symbolic.build_system(
    cell.model,
    substitutions={c.dot: ufl.zero(c.ufl_shape) for c in cell.concentrations.values()},
    check_units=True,
    factorize_equations=True,
)
conditions = cell.potential_conditions()
disc = discrete.discretize(
    [*flow_systems, *flow_bcs, steady, *conditions],
    discrete.DomainMaps({domain: marked}),
    max_quadrature_degree=4,
)
for system in flow_systems:
    solvers.Solver(disc[system], flow_bcs, petsc_options=ftff.FLOW_SOLVER).solve()
# -

# ## The splits
#
# Each split holds the unknowns of one field, a concentration with its
# least-squares gradient. The order is RfbFoam's:

c, gradients = cell.concentrations, cell.gradients
SPLITS = {
    "Fe3": [c["Fe3"], gradients["Fe3"]],
    "Fe2": [c["Fe2"], gradients["Fe2"]],
    "phi_s": [cell.phi_s],
    "phi_l": [cell.phi_l],
}

# ## The solvers
#
# Every solver stops when the residual has fallen by `RTOL`. Newton's method
# takes the validation example's options:

# +
RTOL = 1e-10
"""The reduction of the residual at which every solver stops."""

MAX_PASSES = 200
"""The most passes of block Gauss-Seidel per voltage."""

NEWTON = {**ftff.CELL_SOLVER, "snes_rtol": RTOL}
# -

# Block Gauss-Seidel is a multiplicative field split, with an LU solve of each
# split. With `preonly`, each Newton step is one pass. With GMRES, the pass
# preconditions the Krylov method:

# +
BLOCK_LU = {
    f"fieldsplit_{name}_{option}": value
    for name in SPLITS
    for option, value in {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        **ftff.MUMPS,
    }.items()
}
GAUSS_SEIDEL = {"pc_type": "fieldsplit", "pc_fieldsplit_type": "multiplicative", **BLOCK_LU}
OPTIONS = {
    "Newton, LU": NEWTON,
    "Gauss-Seidel passes": {
        "snes_linesearch_type": "basic",
        "snes_max_it": MAX_PASSES,
        "snes_rtol": RTOL,
        "ksp_type": "preonly",
        **GAUSS_SEIDEL,
    },
    "Newton, GMRES": {
        **{k: v for k, v in NEWTON.items() if not k.startswith(("mat_mumps", "snes_lag"))},
        **GAUSS_SEIDEL,
    },
}
solvers_by_scheme = {
    scheme: solvers.Solver(
        disc[steady],
        conditions,
        petsc_options=options,
        field_splits=SPLITS if "pc_fieldsplit_type" in options else None,
    )
    for scheme, options in OPTIONS.items()
}
# -

# ## The sweep
#
# Every scheme starts from the initial state and steps through the voltages of
# the validation example, each from the solution at the previous one:


# +
def run_sweep(solver: solvers.Solver) -> pd.DataFrame:
    """Sweep the applied voltage with one solver.

    Args:
        solver: The solver of the steady system.

    Returns:
        The current density in mA/cm^2, the iterations, and the runtime in s
        at each voltage, the slowest process's.
    """
    cell.initialize(disc)
    rows = []
    for voltage in ftff.VOLTAGES:
        disc.set({cell.applied_voltage: voltage})
        tick = time.perf_counter()
        solver.solve()
        seconds = MPI.COMM_WORLD.allreduce(time.perf_counter() - tick, op=MPI.MAX)
        rows.append((voltage, cell.current_density(disc) / 10.0, solver.iterations, seconds))
    return pd.DataFrame(rows, columns=["V", "i", "iterations", "seconds"]).set_index("V")


sweeps = {scheme: run_sweep(solver) for scheme, solver in solvers_by_scheme.items()}
# -

# ## The comparison
#
# The table gives each scheme's iterations at each voltage, and the largest
# difference of its currents from those of Newton's method with LU:

# +
reference = sweeps["Newton, LU"]["i"]
table = pd.DataFrame({scheme: sweep["iterations"] for scheme, sweep in sweeps.items()})
summary = pd.DataFrame(
    {
        "runtime_s": {s: sweep["seconds"].sum() for s, sweep in sweeps.items()},
        "largest_difference_percent": {
            s: (100.0 * (sweep["i"] - reference).abs() / reference.abs()).max()
            for s, sweep in sweeps.items()
        },
    }
)
if MPI.COMM_WORLD.rank == 0:
    results = pathlib.Path("results")
    results.mkdir(exist_ok=True)
    table.join(reference.rename("i_mA_per_cm2")).to_csv(results / f"ftff_segregated_h{SIZE:g}.csv")
    display(table)
    display(summary.round(4))
# -

# ## Discussion
#
# All schemes reach the same currents. Block Gauss-Seidel needs several
# passes per voltage, as RfbFoam does. As the preconditioner of GMRES, one
# pass per iteration converges in as many Newton iterations as LU on the
# coupled system.
#
# ## References
#
# ```{footbibliography}
# ```
