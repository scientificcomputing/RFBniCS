"""Steady flow of the electrolyte through a felt fed by channels.

In the felt, the flow is Brinkman flow, with the felt's porosity and
permeability, or Brinkman-Forchheimer flow, which adds the inertial drag of
the fibers. In the channels, it is Navier-Stokes flow. The models hold the
laws alone: the caller chooses the elements of the velocity and the
pressure, the boundary conditions and how to solve the flow, e.g. from
:class:`CreepingChannelFeltFlow`, the creeping limit, which is linear. A
velocity in H(div) adds the facet terms of ``create_hdiv_facets``.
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

__all__ = ["ChannelFeltFlow", "ChannelFeltForchheimerFlow", "CreepingChannelFeltFlow"]

Coefficient: typing.TypeAlias = float | ufl.core.expr.Expr
"""A coefficient of the flow: a number, or an expression with a unit."""


class _ChannelFeltFlow(ResidualSum):
    """A flow through a felt fed by channels, the sum of each region's flow.

    Args:
        name: Name of the flow.
        felt_flow: The flow in the felt.
        channel_flow: The flow in the channels.
        felt: The cell markers of the felt.
        channels: The cell markers of the channels.
        porosity: The porosity of the felt.
        viscosity: The viscosity of the electrolyte.
    """

    def __init__(
        self,
        name: str,
        felt_flow: Brinkman,
        channel_flow: Stokes | NavierStokes,
        felt: tuple[str, ...],
        channels: tuple[str, ...],
        porosity: Coefficient,
        viscosity: Coefficient,
    ):
        super().__init__([felt_flow, channel_flow], name=name)
        self._velocity = felt_flow.velocity
        self._regions = {felt: felt_flow, channels: channel_flow}
        # The open channels have no fibers, a porosity of one
        domain = self._velocity.domain
        self._stress_viscosity = viscosity / domain.piecewise({felt: porosity, channels: 1.0})

    def viscous_flux(self, u: ufl.core.expr.Expr, grad_u: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        """Create the stress of each region's flow on its cells.

        Args:
            u: The velocity.
            grad_u: The gradient of the velocity.

        Returns:
            The stress, see :meth:`sumfem.models.Stokes.viscous_flux`, with
            the viscosity ``mu / eps`` in the felt and ``mu`` in the channels.
        """
        return self._velocity.domain.piecewise(
            {markers: region.viscous_flux(u, grad_u) for markers, region in self._regions.items()}
        )

    def create_hdiv_facets(
        self,
        name: str,
        penalty: Coefficient,
        boundary_velocities: collections.abc.Mapping[str | tuple[str, ...], Coefficient],
    ) -> ResidualSum:
        """Create the facet terms of the stress for a velocity in H(div).

        A velocity in H(div), e.g. of Brezzi-Douglas-Marini elements, has a
        continuous normal component, but its tangential component may jump.
        The terms of `John et al. (2017) <https://doi.org/10.1137/15M1047696>`_,
        Eq. (4.20), enforce its continuity weakly, with
        :class:`~sumfem.models.WeightedInteriorPenalty`, and impose the
        velocity on the boundaries, with
        :class:`~sumfem.models.NitscheDirichlet`. Their flux is
        :meth:`viscous_flux`, and their diffusivity its viscosity.

        Args:
            name: Prefix of the terms' names.
            penalty: The penalty constant, e.g. ten times the square of the
                degree.
            boundary_velocities: The velocity on each boundary, by its facet
                markers: a marker or a tuple of them.

        Returns:
            The sum of the terms.
        """
        u, mu, flux = self._velocity, self._stress_viscosity, self.viscous_flux
        facets: ResidualSum = WeightedInteriorPenalty(f"{name}_interior", u, mu, penalty, flux=flux)
        for key, value in boundary_velocities.items():
            markers = (key,) if isinstance(key, str) else tuple(key)
            facets += NitscheDirichlet(
                f"{name}_{'_'.join(markers)}", u, mu, value, penalty, markers, flux=flux
            )
        return facets


class CreepingChannelFeltFlow(_ChannelFeltFlow):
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
        super().__init__(name, felt_flow, channel_flow, felt, channels, porosity, viscosity)


class ChannelFeltFlow(_ChannelFeltFlow):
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
        super().__init__(name, felt_flow, channel_flow, felt, channels, porosity, viscosity)


class ChannelFeltForchheimerFlow(_ChannelFeltFlow):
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
        super().__init__(name, felt_flow, channel_flow, felt, channels, porosity, viscosity)
