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
#
# ```{note}
# Run the notebook in serial on the mesh of `SIZES`. For the finer mesh of
# `PAPER_SIZES`, set `SIZES = PAPER_SIZES` and run
# `mpirun -n 4 python3 ftff_full_model.py` in the folder `paper_examples`.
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

# We solve on the meshes of `SIZES`, with the cell size in mm, and the paper
# uses `PAPER_SIZES`:

# +
SIZES = (0.4,)
"""The cell sizes of the meshes the notebook runs, in mm."""

PAPER_SIZES = (0.25,)
"""The cell sizes of the meshes of the paper, in mm."""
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


# ## The steady state
#
# We set the time derivatives to zero and step the applied voltage towards
# each voltage of the sweep. A failed Newton solve restores the previous
# solution and halves the step:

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
        solver: Newton's method for the steady system.
        disc: The discretization, which holds the solution.
        cell: The half-cell.
        unknowns: The unknowns of the steady system, which a failed step
            restores.
        start: The applied voltage of the current solution, in V.
        target: The applied voltage to reach, in V.

    Returns:
        The Newton iterations of all steps.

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


# -

# ## The sweep
#
# On each mesh, we solve the flow, then sweep the voltage with each model:


def run_sweep(size: float, model: str) -> pd.DataFrame:
    """Solve the flow and the sweep of one model on one mesh.

    Args:
        size: The cell size, in mm.
        model: ``"supported"`` or ``"full"``.

    Returns:
        The current density in mA/cm^2, the Newton iterations and the runtime
        in s at each applied voltage, the slowest process's.
    """
    comm = MPI.COMM_WORLD
    felt = ftff.FELT
    marked, domain = meshes.create_mesh(
        functools.partial(meshes.create_ftff_cell, felt=felt),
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
        bruggeman_exponent=math.log(porosity / tortuosity) / math.log(porosity),
    )
    u, mu, rho, flow_systems, flow_bcs = ftff.create_flow(
        data[model], medium, domain, ftff.INLET_VELOCITY["fast"], 2
    )
    cell = create_half_cell(model, domain, medium, u, mu, rho)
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
    cell.initialize(disc)
    solver = solvers.Solver(disc[steady], conditions, petsc_options=ftff.CELL_SOLVER)
    if comm.rank == 0:
        cells = marked.mesh.topology.index_map(3).size_global
        print(f"{model}, h = {size} mm: {cells} cells", flush=True)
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
                f"{iterations} Newton iterations, {seconds:.1f} s",
                flush=True,
            )
    return pd.DataFrame(rows, columns=["V", "i", "iterations", "seconds"]).set_index("V")


# We run both models on each mesh:

sweeps = {
    (size, model): run_sweep(size, model) for size in SIZES for model in ("supported", "full")
}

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
        table.to_csv(results / f"ftff_full_model_h{size:g}.csv")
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

# ## Discussion
#
# The two curves overlap. With the conductivity matched at the inlet, an
# excess of supporting electrolyte is accurate for this case. The full model
# needs as many Newton iterations, each costlier by its extra ion.
#
# ## References
#
# ```{footbibliography}
# ```
