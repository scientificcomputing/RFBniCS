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

# # Migration in the flow-through half-cell
#
# We solve the steady state of the case of `examples/ftff_validation.py`,
# RfbFoam's validation case {footcite}`Barzegari2026`, with two models of the
# electrolyte:
#
# - An excess of supporting electrolyte, as in RfbFoam, see
#   {ref}`electrolyte-supported`
# - The full model, which transports every ion with migration, see
#   {ref}`electrolyte-transport`
#
# We show how to:
#
# - Describe an electrolyte ion by ion, with one ion given by electroneutrality
# - Scale the diffusivities of the supporting ions to a given conductivity
# - Solve the steady state by Newton's method with continuation in the voltage
# - Choose a direct solver or a field split by PETSc options alone
# - Step the same half-cell in time to its steady state
#
# ```{note}
# Run the notebook in serial on the mesh of `SIZES`. For the mesh of the
# paper, set `SIZES, LAYERS, GRADING = PAPER_SIZES, PAPER_LAYERS, PAPER_GRADING`
# and run `mpirun -n 4 python3 ftff_full_model.py` in the folder
# `paper_examples`.
# ```
#
# ## The full model
#
# The solution of $\mathrm{FeCl_2}$ and $\mathrm{FeCl_3}$ in hydrochloric
# acid has four ions. We transport $\mathrm{Fe^{2+}}$, $\mathrm{Fe^{3+}}$ and
# $\mathrm{Cl^-}$, and $\mathrm{H^+}$ follows from {eq}`electroneutrality`:
#
# $$
# \begin{aligned}
#   c_{\mathrm{H^+}} &= c_{\mathrm{Cl^-}} - 2 c_{\mathrm{Fe^{2+}}}
#     - 3 c_{\mathrm{Fe^{3+}}}.
# \end{aligned}
# $$ (ftff-full-protons)
#
# No transported ion crosses the membrane, so $\mathrm{H^+}$ carries the
# membrane current.
#
# We import the relevant packages:

# + tags=["hide-input"]
import enum
import functools
import importlib.util
import math
import pathlib
import time

from mpi4py import MPI

import matplotlib.pyplot as plt
import pandas as pd
import scipy.constants
import sympy.physics.units as syu
import ufl
from IPython.display import display
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import (
    Electrolyte,
    Ion,
    NernstButlerVolmer,
    PowerLawMassTransfer,
    SupportedElectrolyte,
)
from sumfem.models import PorousMedium
from sumfem.solvers.simulation import owned
from sumfem.symbolic.si import CONCENTRATION, DIFFUSIVITY, to_si

from rfbnics import meshes, parameters
from rfbnics.cells import FiniteVolumeHalfCell
from rfbnics.materials import PorousElectrode, RedoxCouple
from rfbnics.operation import potentiostatic

# -

# The geometry, the flow and the sweep are those of the validation example,
# which we load as a module:

spec = importlib.util.spec_from_file_location(
    "ftff_validation", pathlib.Path("../examples/ftff_validation.py")
)
ftff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ftff)

# ## The parameters
#
# The material files of the folder `examples` give the felt,
# `ftff_felt.toml`, and the couple, `iron.toml`. The supported model takes
# its electrolyte from `iron_supported.toml`, and the full model from
# `iron_hcl.toml`, which lists every ion of the solution.
# {py:func}`rfbnics.parameters.load` reads them:

materials = pathlib.Path("../examples")
files = {
    "supported": materials / "iron_supported.toml",
    "full": materials / "iron_hcl.toml",
    "felt": materials / "ftff_felt.toml",
    "couple": materials / "iron.toml",
}
data = {name: parameters.load(file) for name, file in files.items()}
if MPI.COMM_WORLD.rank == 0:
    for name, table in data.items():
        print(f"{name}:\n{parameters.describe(table, '  ')}")

# We solve on the meshes of `SIZES`, with the cell size in mm. With `LAYERS`,
# the felt has that many layers of cells through its thickness, each `GRADING`
# times as thick as the one below it, see
# {py:func}`create_ftff_cell <rfbnics.meshes.create_ftff_cell>`. The paper's
# layers grow away from the membrane, where the full model forms a thin layer:

# +
SIZES = (0.4,)
"""The cell sizes of the meshes the notebook runs, in mm."""

LAYERS: int | None = None
"""The layers of cells through the felt, or ``None`` for cells of the size
throughout."""

GRADING = 1.0
"""The ratio of the thickness of each layer to that of the layer below it."""

PAPER_SIZES, PAPER_LAYERS, PAPER_GRADING = (0.4,), 16, 1.2
"""The cell sizes, the layers and the grading of the paper's meshes."""


def create_mesh_name(size: float) -> str:
    """Create the name of a mesh, for the files of its results.

    Args:
        size: The cell size, in mm.

    Returns:
        The name: the size, and the layers and their grading if any.
    """
    name = f"h{size:g}"
    return name if LAYERS is None else f"{name}_layers{LAYERS}_grading{GRADING:g}"


# -

# ## The conductivity
#
# The diffusivities of $\mathrm{H^+}$ and $\mathrm{Cl^-}$ in `iron_hcl.toml`
# hold at infinite dilution {footcite}`Vanysek2016`. In the concentrated
# electrolyte, they make {eq}`ionic-conductivity` exceed the measured
# conductivity $\kappa_0$ of `iron_supported.toml`. We therefore fit the
# acid's diffusivities to $\kappa_0$ with a factor $s$. The two models then
# conduct equally at the inlet, and the comparison isolates the
# supporting-electrolyte assumption:
#
# $$
# \begin{aligned}
#   \kappa_{\mathrm{Fe}} + s \, \kappa_{\mathrm{HCl}} &= \kappa_0,
# \end{aligned}
# $$ (ftff-full-scaling)
#
# with the terms $\kappa_{\mathrm{Fe}}$ of the iron ions and
# $\kappa_{\mathrm{HCl}}$ of the acid in {eq}`ionic-conductivity`. Each
# ion's share of the sum is its transference number.

# +
SUPPORTING = ("H", "Cl")
"""The ions of the acid, whose diffusivities we scale."""


def create_inlet_terms(table: parameters.Parameters) -> dict[str, float]:
    """Compute each ion's term of the conductivity at the inlet, in S/m.

    Args:
        table: The parameters of an electrolyte, with its ions and its
            composition, which lacks the ion given by electroneutrality.

    Returns:
        The term of each ion, by name.
    """
    ions = {ion["name"]: ion for ion in table["ions"]}
    c = {name: to_si(value, CONCENTRATION) for name, value in table["composition"].items()}
    (balanced,) = set(ions) - set(c)
    c[balanced] = -sum(ions[k]["charge"] * c[k] for k in c) / ions[balanced]["charge"]
    F, R = scipy.constants.value("Faraday constant"), scipy.constants.R
    T = to_si(table["temperature"], syu.kelvin)
    return {
        name: F**2 / (R * T) * ion["charge"] ** 2 * to_si(ion["diffusivity"], DIFFUSIVITY) * c[name]
        for name, ion in ions.items()
    }


terms = create_inlet_terms(data["full"])
target = to_si(data["supported"]["conductivity"], syu.siemens / syu.m)
acid = sum(terms[k] for k in SUPPORTING)
scale = (target - (sum(terms.values()) - acid)) / acid
scaled = {k: v * (scale if k in SUPPORTING else 1.0) for k, v in terms.items()}
if MPI.COMM_WORLD.rank == 0:
    print(f"Conductivity at infinite dilution: {sum(terms.values()):.2f} S/m")
    print(f"Scale factor s of the acid's diffusivities: {scale:.4f}")
    print(f"Conductivity after scaling: {sum(scaled.values()):.2f} S/m")
    for name, value in scaled.items():
        print(f"  transference number of {name}: {value / target:.3f}")
# -

# ## The electrolytes
#
# The full electrolyte takes the scaled diffusivities. Its ion without a
# concentration in the composition, $\mathrm{H^+}$, is the balanced one:


def create_electrolyte(
    model: str, domain: symbolic.Domain, mu: symbolic.Parameter, rho: symbolic.Parameter
) -> SupportedElectrolyte | Electrolyte:
    """Create the electrolyte of a model.

    Args:
        model: ``"supported"`` or ``"full"``.
        domain: The domain.
        mu: The viscosity of the electrolyte.
        rho: The density of the electrolyte.

    Returns:
        The electrolyte.
    """
    table = data[model]
    temperature = to_si(table["temperature"], syu.kelvin)
    if model == "supported":
        ions = [Ion(ion["name"], ion["charge"], ion["diffusivity"]) for ion in table["ions"]]
        return SupportedElectrolyte(
            "electrolyte",
            domain,
            ions,
            conductivity=table["conductivity"],
            temperature=temperature,
            density=rho,
            viscosity=mu,
        )
    ions = [
        Ion(
            ion["name"],
            ion["charge"],
            ion["diffusivity"] * (scale if ion["name"] in SUPPORTING else 1.0),
        )
        for ion in table["ions"]
    ]
    return Electrolyte(
        "electrolyte", domain, ions, temperature=temperature, density=rho, viscosity=mu
    )


# ## The half-cell
#
# The half-cell is that of the validation example, with finite volumes, see
# {py:class}`FiniteVolumeHalfCell <rfbnics.cells.FiniteVolumeHalfCell>`:


def create_half_cell(
    model: str,
    domain: symbolic.Domain,
    felt: PorousMedium,
    u: symbolic.Field,
    mu: symbolic.Parameter,
    rho: symbolic.Parameter,
) -> FiniteVolumeHalfCell:
    """Create the half-cell of a model in the flow.

    Args:
        model: ``"supported"`` or ``"full"``.
        domain: The domain.
        felt: The felt, the porous medium of the electrode.
        u: The velocity of the flow.
        mu: The viscosity of the electrolyte.
        rho: The density of the electrolyte.

    Returns:
        The half-cell, at the first voltage of the sweep.
    """
    felt_data, kinetics = data["felt"], data["couple"]
    porosity = felt_data["porosity"]
    solid = to_si(felt_data["effective_conductivity"], syu.siemens / syu.m)
    electrode = PorousElectrode(
        "electrode",
        felt,
        conductivity=solid / (1.0 - porosity) ** 1.5 * syu.siemens / syu.m,
        specific_area=felt_data["specific_area"],
    )
    i0 = to_si(kinetics["exchange_current_density"], syu.ampere / syu.m**2)
    c_ref = to_si(kinetics["reference_concentration"], CONCENTRATION)
    couple = RedoxCouple(
        reduced=kinetics["reduced"],
        oxidized=kinetics["oxidized"],
        rate_constant=i0 / (scipy.constants.value("Faraday constant") * c_ref) * syu.m / syu.second,
        formal_potential=kinetics["formal_potential"],
        oxidation_on_discharge=kinetics["oxidation_on_discharge"],
    )
    transfer = felt_data["mass_transfer"]
    return FiniteVolumeHalfCell(
        domain,
        create_electrolyte(model, domain, mu, rho),
        data[model]["composition"],
        couple,
        electrode,
        channels=meshes.CHANNELS,
        velocity=u,
        mass_transfer=PowerLawMassTransfer(
            transfer["coefficient"], transfer["exponent"], transfer["reference_speed"]
        ),
        kinetics=NernstButlerVolmer,
        outlet=("Outlet",),
        applied_voltage=ftff.VOLTAGES[0] * syu.volt,
        inlet=("Inlet",),
        walls=("Walls",),
    )


# ## The solvers
#
# Newton's method solves the coupled system with LU. A multiplicative field
# split instead solves one split at a time, block Gauss-Seidel, see sumfem's
# tutorial
# [Segregated solves](https://scientificcomputing.github.io/sumfem/main/docs/tutorials/14_segregated_solves.html).
# With one pass per Newton step, the iteration is segregated, as in RfbFoam.
# With GMRES, the pass preconditions Newton's linear systems. The pass needs no
# LU factorization: incomplete LU factorizations precondition the splits of the
# ions, and BoomerAMG's algebraic multigrid those of the potentials, which
# saves most of the memory on fine meshes. `SOLVER` picks the solver of the
# sweep:


# +
class SolverKind(enum.Enum):
    """The solvers of the half-cell."""

    DIRECT = enum.auto()
    """Newton's method with LU."""

    SEGREGATED = enum.auto()
    """Newton's method with one pass of block Gauss-Seidel per step."""

    PRECONDITIONED = enum.auto()
    """Newton's method with GMRES, preconditioned by block Gauss-Seidel with
    LU of each split."""

    ITERATIVE = enum.auto()
    """Newton's method with GMRES, preconditioned by block Gauss-Seidel with
    incomplete LU and algebraic multigrid."""


SOLVER = SolverKind.ITERATIVE
"""The solver of the steady state."""

MAX_PASSES = 200
"""The most passes of block Gauss-Seidel per voltage step."""


def create_splits(cell: FiniteVolumeHalfCell) -> dict[str, list[symbolic.Field]]:
    """Group the unknowns of the half-cell into the splits of the field split.

    Args:
        cell: The half-cell.

    Returns:
        The unknowns of each split, by name: each ion's concentration with its
        gradient, then the solid and the electrolyte potential.
    """
    c, gradients = cell.concentrations, cell.gradients
    splits = {ion: [c[ion], gradients[ion]] for ion in c}
    return {**splits, "phi_s": [cell.phi_s], "phi_l": [cell.phi_l]}


def create_petsc_options(solver: SolverKind, splits: dict[str, list[symbolic.Field]]) -> dict:
    """Create the PETSc options of a solver of the half-cell.

    Args:
        solver: The solver.
        splits: The splits of the field split, see :func:`create_splits`.

    Returns:
        The PETSc options.
    """
    if solver is SolverKind.DIRECT:
        return ftff.CELL_SOLVER
    lu = {"pc_type": "lu", "pc_factor_mat_solver_type": "mumps", **ftff.MUMPS}
    ilu = {"pc_type": "bjacobi", "sub_pc_type": "ilu", "sub_pc_factor_levels": 1}
    amg = {"pc_type": "hypre", "pc_hypre_type": "boomeramg"}

    def create_block(name: str) -> dict:
        """Create the options of one split's preconditioner.

        Args:
            name: The name of the split.

        Returns:
            The options, without the split's prefix.
        """
        if solver is not SolverKind.ITERATIVE:
            return lu
        return amg if name in ("phi_s", "phi_l") else ilu

    gauss_seidel = {
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "multiplicative",
        **{
            f"fieldsplit_{name}_{key}": value
            for name in splits
            for key, value in {"ksp_type": "preonly", **create_block(name)}.items()
        },
    }
    if solver is SolverKind.SEGREGATED:
        return {
            "snes_linesearch_type": "basic",
            "snes_max_it": MAX_PASSES,
            "ksp_type": "preonly",
            **gauss_seidel,
        }
    newton = {k: v for k, v in ftff.CELL_SOLVER.items() if k not in ftff.MUMPS}
    if solver is SolverKind.ITERATIVE:
        newton |= {"ksp_gmres_restart": 200, "ksp_max_it": 2000}
    return {**newton, **gauss_seidel}


# -

# ## The problem
#
# The two electrolytes have the same density and viscosity, so they share the
# flow. On each mesh, we solve the flow once:

# +
Flow = tuple[
    discrete.DomainMaps,
    PorousMedium,
    symbolic.Field,
    symbolic.Parameter,
    symbolic.Parameter,
    discrete.Discretization,
]
"""The meshes, the felt, the velocity, the viscosity and the density of the
electrolyte, and the discretization of the flow."""


def create_flow(size: float) -> Flow:
    """Create the mesh and the felt of one size, and solve the flow on them.

    Args:
        size: The cell size, in mm.

    Returns:
        The flow.

    Raises:
        ValueError: If the electrolytes differ in density or viscosity.
    """
    properties = ("density", "kinematic_viscosity")
    if any(data["supported"][key] != data["full"][key] for key in properties):
        raise ValueError("The electrolytes differ in density or viscosity.")
    felt = ftff.FELT
    marked, domain = meshes.create_mesh(
        functools.partial(meshes.create_ftff_cell, felt=felt, layers=LAYERS, grading=GRADING),
        size,
        3,
        syu.millimeter,
        felt.thickness,
    )
    # The felt: its permeability from RfbFoam's inverse permeability, and the
    # Bruggeman exponent that gives RfbFoam's correction eps / tau of the
    # diffusivities and the conductivity
    felt_data = data["felt"]
    porosity, tortuosity = felt_data["porosity"], felt_data["tortuosity"]
    medium = PorousMedium(
        "felt",
        domain,
        ("Electrode",),
        porosity=porosity,
        permeability=1.0 / to_si(felt_data["inverse_permeability"], 1 / syu.m**2) * syu.m**2,
        forchheimer=to_si(felt_data["forchheimer"], 1 / syu.m) / syu.m,
        bruggeman_exponent=math.log(porosity / tortuosity) / math.log(porosity),
    )
    u, mu, rho, flow, bcs = ftff.create_flow(
        data["supported"], medium, domain, ftff.INLET_VELOCITY["fast"], 2
    )
    maps = discrete.DomainMaps({domain: marked})
    disc = discrete.discretize([flow, *bcs], maps, max_quadrature_degree=4)
    ftff.solve_flow(disc, flow, bcs)
    if MPI.COMM_WORLD.rank == 0:
        cells = marked.mesh.topology.index_map(3).size_global
        print(f"h = {size} mm: {cells} cells", flush=True)
    return maps, medium, u, mu, rho, disc


flows = {size: create_flow(size) for size in SIZES}
# -

# For each model, we discretize the half-cell twice: its steady state, with the
# time derivatives set to zero, and the half-cell itself, which keeps them.
# Both share the unknowns, and take the velocity from the flow:

# +
Problem = tuple[FiniteVolumeHalfCell, symbolic.System, list, discrete.Discretization]
"""The half-cell, its steady system, its potential conditions and the
discretization."""


def create_problem(flow: Flow, model: str) -> Problem:
    """Discretize the half-cell of one model in a flow.

    Args:
        flow: The flow, see :func:`create_flow`.
        model: ``"supported"`` or ``"full"``.

    Returns:
        The problem.
    """
    maps, medium, u, mu, rho, flow_disc = flow
    cell = create_half_cell(model, u.domain, medium, u, mu, rho)
    steady = symbolic.build_system(
        cell.model,
        substitutions={c.dot: ufl.zero(c.ufl_shape) for c in cell.concentrations.values()},
        check_units=True,
        factorize_equations=True,
    )
    conditions = cell.potential_conditions()
    disc = discrete.discretize([steady, cell.model, *conditions], maps, max_quadrature_degree=4)
    disc.function(u).interpolate(flow_disc.function(u))
    return cell, steady, conditions, disc


problems = {
    (size, model): create_problem(flows[size], model)
    for size in SIZES
    for model in ("supported", "full")
}
# -

# ## The steady state
#
# We step the applied voltage towards each voltage of the sweep. A failed solve
# restores the previous solution and halves the step:

# +
INCREMENT = 0.05
"""The largest step of the applied voltage, in V."""

SMALLEST_INCREMENT = 1e-4
"""The step of the applied voltage below which the continuation gives up, in V."""


def solve_steady_state(
    solver: solvers.Solver,
    disc: discrete.Discretization,
    cell: FiniteVolumeHalfCell,
    unknowns: list[symbolic.Field],
    start: float,
    target: float,
) -> int:
    """Step the applied voltage from start to target, solving at each step.

    The last step solves at the target, also if it is the start.

    Args:
        solver: The solver of the steady system.
        disc: The discretization, which holds the solution.
        cell: The half-cell.
        unknowns: The unknowns of the steady system, which a failed step
            restores.
        start: The applied voltage of the current solution, in V.
        target: The applied voltage to reach, in V.

    Returns:
        The iterations of all steps.

    Raises:
        RuntimeError: If the increment falls below ``SMALLEST_INCREMENT``.
    """
    functions = [disc.function(f) for f in unknowns]
    increment, iterations, voltage = INCREMENT, 0, start
    while True:
        distance = target - voltage
        step = (
            target if abs(distance) <= increment else voltage + math.copysign(increment, distance)
        )
        saved = [owned(f).copy() for f in functions]
        disc.set({cell.applied_voltage: step})
        try:
            solver.solve()
        except RuntimeError:
            for f, values in zip(functions, saved, strict=True):
                owned(f)[:] = values
                f.x.scatter_forward()
            increment /= 2
            if increment < SMALLEST_INCREMENT:
                raise RuntimeError(f"No convergence towards {target} V.") from None
            continue
        iterations += solver.iterations
        if step == target:
            return iterations
        voltage = step
        increment = min(2 * increment, INCREMENT)


def run_sweep(problem: Problem) -> pd.DataFrame:
    """Sweep the applied voltage from the initial state with ``SOLVER``.

    Args:
        problem: The problem, see :func:`create_problem`.

    Returns:
        The current density in mA/cm^2, the iterations and the runtime in s
        at each applied voltage, the slowest process's.
    """
    cell, steady, conditions, disc = problem
    comm = MPI.COMM_WORLD
    splits = create_splits(cell)
    solver = solvers.Solver(
        disc[steady],
        conditions,
        petsc_options=create_petsc_options(SOLVER, splits),
        field_splits=None if SOLVER is SolverKind.DIRECT else splits,
    )
    cell.initialize(disc)
    rows, voltage = [], ftff.VOLTAGES[0]
    for target in ftff.VOLTAGES:
        tick = time.perf_counter()
        iterations = solve_steady_state(solver, disc, cell, steady.unknowns, voltage, target)
        seconds = comm.allreduce(time.perf_counter() - tick, op=MPI.MAX)
        voltage = target
        rows.append((target, cell.current_density(disc) / 10.0, iterations, seconds))
        if comm.rank == 0:
            print(
                f"  V = {target:.2f} V: i = {rows[-1][1]:9.3f} mA/cm^2, "
                f"{iterations} iterations, {seconds:.1f} s",
                flush=True,
            )
    return pd.DataFrame(rows, columns=["V", "i", "iterations", "seconds"]).set_index("V")


# -

# We sweep both models on each mesh:

sweeps = {key: run_sweep(problem) for key, problem in problems.items()}

# ## The polarization curves
#
# We tabulate both curves and their relative difference, and write them to
# the folder `results`:

results = pathlib.Path("results")
formal_potential = to_si(data["couple"]["formal_potential"], syu.volt)
tables = {}
for size in SIZES:
    supported, full = sweeps[size, "supported"], sweeps[size, "full"]
    table = pd.DataFrame(
        {
            "eta_V": supported.index - formal_potential,
            "supported_mA_per_cm2": supported["i"],
            "full_mA_per_cm2": full["i"],
            "difference_percent": 100.0 * (full["i"] - supported["i"]) / supported["i"].abs(),
            "supported_s": supported["seconds"],
            "full_s": full["seconds"],
        }
    )
    tables[size] = table
    if MPI.COMM_WORLD.rank == 0:
        results.mkdir(exist_ok=True)
        table.to_csv(results / f"ftff_full_model_{create_mesh_name(size)}.csv")
        print(f"h = {size} mm:")
        display(table.round(4))

# The figure adds RfbFoam's stored curve if a checkout of RfbFoam lies next to
# this repository:

# +
if MPI.COMM_WORLD.rank == 0:
    table = tables[SIZES[-1]]
    checkout = pathlib.Path("../../RfbFoam")
    reference = ftff.load_reference(checkout) if checkout.exists() else None
    figure, (curves, difference) = plt.subplots(
        2, 1, figsize=(5.0, 5.6), sharex=True, layout="constrained", height_ratios=(2, 1)
    )
    eta = 1e3 * table["eta_V"]
    if reference is not None:
        curves.plot(eta, reference["RfbFoam"], "-", color="k", label="RfbFoam")
    curves.plot(eta, table["supported_mA_per_cm2"], "o", fillstyle="none", label="Supported")
    curves.plot(eta, table["full_mA_per_cm2"], "s", fillstyle="none", label="Full")
    curves.set_ylabel(r"Current density (mA/cm$^2$)")
    curves.grid(True)
    curves.legend()
    difference.plot(eta, table["difference_percent"], "s-", fillstyle="none")
    difference.set_xlabel(r"Overpotential, $V - E_0$ (mV)")
    difference.set_ylabel("Full - supported (%)")
    difference.grid(True)
    figure.savefig(results / "ftff_full_model_polarization.pdf")
    plt.show()
# -

# ## The transient
#
# The half-cell keeps its time derivatives, e.g. to charge, rest and discharge.
# From the initial state, we step the voltage to `TRANSIENT_VOLTAGE` and step
# in time until the cell is steady, with the backward Euler scheme and
# `SolverKind.ITERATIVE`. The time steps grow from short ones, as the
# layer at the membrane, {eq}`redox-half-cell-membrane-balance`, is thin when
# the current sets in:

# +
TRANSIENT_VOLTAGE = 1.0
"""The applied voltage after the step, in V."""

FIRST_STEP, STEP_GROWTH, LARGEST_STEP, MAX_STEPS = 1e-3, 1.5, 10.0, 200
"""The time steps: the first, in s, the factor by which each grows, the
largest, in s, and the most steps to take."""


def run_transient(problem: Problem, model: str) -> pd.DataFrame:
    """Step the half-cell in time after a step of the applied voltage.

    Args:
        problem: The problem, see :func:`create_problem`.
        model: ``"supported"`` or ``"full"``.

    Returns:
        The current density in mA/cm^2 after each time step, by time in s.
    """
    cell, _, conditions, disc = problem
    splits = create_splits(cell)
    cell.initialize(disc)
    clock = symbolic.Clock(cell.phi_l.domain, dt=FIRST_STEP)
    simulation = solvers.Simulation(
        disc,
        cell.model,
        conditions,
        clock=clock,
        scheme=solvers.BDF(1),
        petsc_options=create_petsc_options(SolverKind.ITERATIVE, splits),
        check_units=True,
        factorize_equations=True,
        time_scale=1e3,
        field_splits=splits,
    )
    disc.set({cell.applied_voltage: TRANSIENT_VOLTAGE})
    # The criterion compares the concentrations to the largest at the inlet,
    # and stops a run whose concentrations leave a wide range of it
    inlet = max(to_si(c, CONCENTRATION) for c in data[model]["composition"].values())
    state = potentiostatic.SteadyState(disc, cell, inlet, (-0.05 * inlet, 4.0 * inlet))
    history = []

    def settled(t: float, step: int) -> bool:
        """Record the current density and check for the steady state.

        Args:
            t: The time, in s.
            step: The step number.

        Returns:
            Whether the cell is steady.
        """
        done = state(t, step)
        history.append((t, state.current_density / 10.0))
        return done

    simulation.run_until(
        settled,
        (min(FIRST_STEP * STEP_GROWTH**k, LARGEST_STEP) for k in range(MAX_STEPS)),
    )
    return pd.DataFrame(history, columns=["t", "i"]).set_index("t")


# -

# We step both models on the finest mesh:

# +
size = SIZES[-1]
transients = {model: run_transient(problems[size, model], model) for model in ("supported", "full")}
if MPI.COMM_WORLD.rank == 0:
    figure, axes = plt.subplots(figsize=(5.0, 3.6), layout="constrained")
    for (model, history), marker in zip(transients.items(), "os", strict=True):
        steady_current = sweeps[size, model].loc[TRANSIENT_VOLTAGE, "i"]
        line = axes.semilogx(
            history.index,
            history["i"],
            marker + "-",
            fillstyle="none",
            markersize=3,
            label=model.capitalize(),
        )[0]
        axes.axhline(steady_current, color=line.get_color(), linestyle=":")
        history.to_csv(results / f"ftff_full_model_transient_{model}_{create_mesh_name(size)}.csv")
    axes.set_xlabel("Time (s)")
    axes.set_ylabel(r"Current density (mA/cm$^2$)")
    axes.grid(True)
    axes.legend()
    figure.savefig(results / "ftff_full_model_transient.pdf")
    plt.show()
# -

# ## Discussion
#
# The two models agree where transport through the felt limits the current,
# at high overpotentials. Near equilibrium, the full model gives the larger
# current. The difference comes from the membrane: in the full model, the
# ions that do not cross it form a layer there, which the supported model
# lacks, see {eq}`redox-half-cell-membrane-balance` and
# {eq}`redox-half-cell-membrane-supported`. Meshes that resolve this layer
# give a difference of a few percent near equilibrium. The full model needs as
# many Newton iterations, each costlier by its extra ion. After the step of the
# voltage, both models settle at the currents of their sweeps.
#
# ## References
#
# ```{footbibliography}
# ```
