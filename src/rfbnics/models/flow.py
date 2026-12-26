"""Steady flow of the electrolyte through a felt fed by channels.

In the felt, the flow is Brinkman flow, with the felt's porosity and
permeability, or Brinkman-Forchheimer flow, which adds the inertial drag of
the fibers. In the channels, it is Navier-Stokes flow. The models hold the
laws alone: the caller chooses the elements of the velocity and the
pressure, the boundary conditions and how to solve the flow, e.g. from
:class:`CreepingChannelFeltFlow`, the creeping limit, which is linear. A
velocity in H(div) adds the facet terms of :class:`ChannelFeltFlowFacets`.
"""

import collections.abc
import typing

import ufl
from sumfem.models import (
    Brinkman,
    BrinkmanForchheimer,
    NavierStokes,
    NitscheDirichlet,
    Stokes,
    WeightedInteriorPenalty,
)
from sumfem.symbolic import Field, ResidualSum

__all__ = [
    "ChannelFeltFlow",
    "ChannelFeltFlowFacets",
    "ChannelFeltForchheimerFlow",
    "CreepingChannelFeltFlow",
]

Coefficient: typing.TypeAlias = float | ufl.core.expr.Expr
"""A coefficient of the flow: a number, or an expression with a unit."""


class CreepingChannelFeltFlow(ResidualSum):
    """Creeping flow through a felt fed by channels.

    Brinkman flow in the felt and Stokes flow in the channels: the limit of
    :class:`ChannelFeltFlow` without inertia, which is linear.

    Args:
        name: Name of the flow, and prefix of its summands' names.
        velocity: The superficial velocity.
        pressure: The pressure.
        porosity: The porosity of the felt.
        permeability: The permeability of the felt.
        viscosity: The viscosity of the electrolyte.
        felt: The cell markers of the felt.
        channels: The cell markers of the channels.
    """

    def __init__(
        self,
        name: str,
        velocity: Field,
        pressure: Field,
        porosity: Coefficient,
        permeability: Coefficient,
        viscosity: Coefficient,
        felt: tuple[str, ...],
        channels: tuple[str, ...],
    ):
        u, p = velocity, pressure
        felt_flow = Brinkman(f"{name}_felt", u, p, porosity, permeability, viscosity, markers=felt)
        channel_flow = Stokes(f"{name}_channels", u, p, viscosity, markers=channels)
        super().__init__([felt_flow, channel_flow], name=name)


class ChannelFeltFlow(ResidualSum):
    """Steady flow through a felt fed by channels.

    Brinkman flow in the felt and Navier-Stokes flow in the channels.

    Args:
        name: Name of the flow, and prefix of its summands' names.
        velocity: The superficial velocity.
        pressure: The pressure.
        porosity: The porosity of the felt.
        permeability: The permeability of the felt.
        viscosity: The viscosity of the electrolyte.
        density: The density of the electrolyte.
        felt: The cell markers of the felt.
        channels: The cell markers of the channels.
    """

    def __init__(
        self,
        name: str,
        velocity: Field,
        pressure: Field,
        porosity: Coefficient,
        permeability: Coefficient,
        viscosity: Coefficient,
        density: Coefficient,
        felt: tuple[str, ...],
        channels: tuple[str, ...],
    ):
        u, p = velocity, pressure
        felt_flow = Brinkman(f"{name}_felt", u, p, porosity, permeability, viscosity, markers=felt)
        channel_flow = NavierStokes(f"{name}_channels", u, p, viscosity, density, markers=channels)
        super().__init__([felt_flow, channel_flow], name=name)


class ChannelFeltForchheimerFlow(ResidualSum):
    """Steady flow through a felt fed by channels, with inertial drag in the felt.

    Brinkman-Forchheimer flow in the felt and Navier-Stokes flow in the
    channels.

    Args:
        name: Name of the flow, and prefix of its summands' names.
        velocity: The superficial velocity.
        pressure: The pressure.
        porosity: The porosity of the felt.
        permeability: The permeability of the felt.
        forchheimer: The Forchheimer coefficient of the felt.
        viscosity: The viscosity of the electrolyte.
        density: The density of the electrolyte.
        felt: The cell markers of the felt.
        channels: The cell markers of the channels.
    """

    def __init__(
        self,
        name: str,
        velocity: Field,
        pressure: Field,
        porosity: Coefficient,
        permeability: Coefficient,
        forchheimer: Coefficient,
        viscosity: Coefficient,
        density: Coefficient,
        felt: tuple[str, ...],
        channels: tuple[str, ...],
    ):
        u, p = velocity, pressure
        felt_flow = BrinkmanForchheimer(
            f"{name}_felt",
            u,
            p,
            porosity,
            permeability,
            forchheimer,
            viscosity,
            density,
            markers=felt,
        )
        channel_flow = NavierStokes(f"{name}_channels", u, p, viscosity, density, markers=channels)
        super().__init__([felt_flow, channel_flow], name=name)


class ChannelFeltFlowFacets(ResidualSum):
    """The facet terms of a flow through a felt fed by channels, with a velocity in H(div).

    A velocity in H(div), e.g. of Brezzi-Douglas-Marini elements, has a
    continuous normal component, but its tangential component may jump. The
    weighted interior penalty terms enforce its continuity weakly, and
    Nitsche's method imposes the velocity on the boundaries, with the stress
    ``2 mu_e epsilon(u) - p I`` as the flux: the consistency, symmetry and
    penalty terms of `John et al., 2017 <https://doi.org/10.1137/15M1047696>`_,
    Eq. (4.20). The viscosity ``mu_e`` is ``mu / eps`` in the felt and ``mu``
    in the channels, that of :class:`CreepingChannelFeltFlow` and
    :class:`ChannelFeltFlow`. Their convection needs no facet terms, because
    the exact velocity has no jumps.

    Args:
        name: Name of the terms, and prefix of their summands' names.
        velocity: The superficial velocity, in H(div).
        pressure: The pressure.
        porosity: The porosity of the felt.
        viscosity: The viscosity of the electrolyte.
        felt: The cell markers of the felt.
        channels: The cell markers of the channels.
        penalty: The penalty parameter of the interior penalty and Nitsche
            terms.
        boundary_velocities: The velocity on each facet marker on which
            Nitsche's method imposes it.
    """

    def __init__(
        self,
        name: str,
        velocity: Field,
        pressure: Field,
        porosity: Coefficient,
        viscosity: Coefficient,
        felt: tuple[str, ...],
        channels: tuple[str, ...],
        penalty: float,
        boundary_velocities: collections.abc.Mapping[str, Coefficient],
    ):
        u, p = velocity, pressure
        mu_e = u.domain.piecewise({felt: viscosity / porosity, channels: viscosity})

        def stress(v: ufl.core.expr.Expr, grad_v: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
            """The stress of the velocity ``v`` with the gradient ``grad_v``."""
            return 2 * mu_e * ufl.sym(grad_v) - p * ufl.Identity(len(v))

        interior = WeightedInteriorPenalty(f"{name}_interior", u, mu_e, penalty, flux=stress)
        boundaries = [
            NitscheDirichlet(
                f"{name}_{marker}", u, mu_e, value, penalty, markers=(marker,), flux=stress
            )
            for marker, value in boundary_velocities.items()
        ]
        super().__init__([interior, *boundaries], name=name)
