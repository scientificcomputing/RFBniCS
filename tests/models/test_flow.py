"""The flow through a felt fed by channels, with a velocity in H(div)."""

import functools

from mpi4py import MPI

import dolfinx.fem
import numpy as np
import sympy.physics.units as syu
import ufl
from sumfem import discrete, solvers, symbolic

from rfbnics import meshes
from rfbnics.models import ChannelFeltFlowFacets, CreepingChannelFeltFlow


def test_velocity_in_hdiv_carries_the_inlet_flow_rate():
    """The creeping flow of Brezzi-Douglas-Marini velocities through a felt fed
    by slots carries the inlet's flow rate to the outlet, free of divergence."""
    felt = meshes.SlottedFelt(
        width=15.0,
        length=17.0,
        thickness=0.47,
        slot_width=1.0,
        slot_depth=1.0,
        slot_ends=(1.0, 14.0),
        slot_centers=(1.0, 16.0),
    )
    marked, domain = meshes.create_mesh(
        functools.partial(meshes.create_ftff_section, felt=felt),
        0.4,
        2,
        syu.millimeter,
        felt.thickness,
    )
    velocity = syu.m / syu.second
    speed = symbolic.Parameter("inlet_speed", domain, default=1e-2, unit=velocity)
    mu = symbolic.Parameter("viscosity", domain, default=1e-3, unit=syu.pascal * syu.second)
    permeability = symbolic.Parameter("permeability", domain, default=1e-10, unit=syu.m**2)
    porosity = 0.9
    inflow = ufl.as_vector([0.0, -speed])
    walls = ("Walls", "CurrentCollector", "Membrane")
    u = symbolic.Field("u", domain, ("BDM", 1), unit=velocity, scale=1e-2)
    p = symbolic.Field("p", domain, ("DG", 0), unit=syu.pascal, scale=1e3)
    flow = CreepingChannelFeltFlow(
        "flow", u, p, porosity, permeability, mu, ("Electrode",), meshes.CHANNELS
    ) + ChannelFeltFlowFacets(
        "facets",
        u,
        p,
        porosity,
        mu,
        ("Electrode",),
        meshes.CHANNELS,
        penalty=10.0,
        boundary_velocities={"Inlet": inflow, **dict.fromkeys(walls, ufl.zero(2))},
    )
    system = symbolic.build_system(flow, check_units=True)
    bcs = [symbolic.DirichletBC(u, "Inlet", inflow), symbolic.DirichletBC(u, walls, 0.0)]
    disc = discrete.discretize([system, *bcs], discrete.DomainMaps({domain: marked}))
    solvers.Solver(disc[system], bcs).solve()

    mesh = marked.mesh
    u_h, n = disc.function(u), ufl.FacetNormal(mesh)
    tags, markers = marked.tags[1], marked.markers[1]
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=tags)

    def integrate(integrand: ufl.Form) -> float:
        """The integral over the whole mesh, on every process."""
        local = dolfinx.fem.assemble_scalar(dolfinx.fem.form(integrand))
        return mesh.comm.allreduce(local, op=MPI.SUM)

    inlet, outlet = ds(markers["Inlet"]), ds(markers["Outlet"])
    rate = 1e-2 * integrate(1.0 * inlet)
    assert np.isclose(-integrate(ufl.dot(u_h, n) * inlet), rate, rtol=1e-10)
    assert np.isclose(integrate(ufl.dot(u_h, n) * outlet), rate, rtol=1e-10)
    divergence = np.sqrt(integrate(ufl.div(u_h) ** 2 * ufl.dx(domain=mesh)))
    speed_norm = np.sqrt(integrate(ufl.dot(u_h, u_h) * ufl.dx(domain=mesh)))
    assert divergence <= 1e-8 * speed_norm / (felt.thickness * 1e-3)
