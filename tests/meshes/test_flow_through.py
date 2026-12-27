"""The Gmsh models of the flow-through flow field cell."""

import math

import gmsh
import numpy as np
import pytest

from rfbnics import meshes

FELT = meshes.SlottedFelt(
    width=15.0,
    length=17.0,
    thickness=0.47,
    slot_width=1.0,
    slot_depth=1.0,
    slot_ends=(1.0, 14.0),
    slot_centers=(1.0, 16.0),
)
"""The felt and slots of RfbFoam's validation case, in mm."""

OPENING = (FELT.slot_ends[1] - FELT.slot_ends[0] - FELT.slot_width) * FELT.slot_width + math.pi * (
    FELT.slot_width / 2
) ** 2
"""The area of a slot's opening, a rectangle with half disks at its ends, in mm^2."""

PERIMETER = (
    2 * (FELT.slot_ends[1] - FELT.slot_ends[0] - FELT.slot_width) + math.pi * FELT.slot_width
)
"""The perimeter of a slot's opening, in mm."""


@pytest.fixture
def model():
    """A Gmsh model of its own, removed afterwards."""
    initialized = gmsh.isInitialized()
    if not initialized:
        gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("test_flow_through")
    yield gmsh.model
    gmsh.model.remove()
    if not initialized:
        gmsh.finalize()


def create_measures(model) -> dict[str, float]:
    """Compute the volume or area of each physical group of the model.

    Args:
        model: The Gmsh model.

    Returns:
        The volume in mm^3 of each region and the area in mm^2 of each
        boundary, by name.
    """
    measures = {}
    for dim in (2, 3):
        for _, group in model.getPhysicalGroups(dim):
            entities = model.getEntitiesForPhysicalGroup(dim, group)
            name = model.getPhysicalName(dim, group)
            measures[name] = sum(model.occ.getMass(dim, e) for e in entities)
    return measures


@pytest.mark.parametrize("layers", [None, 1, 4])
def test_regions_and_boundaries(model, layers):
    """Both meshings have the felt, the slots and the boundaries of the geometry."""
    meshes.create_ftff_cell(0.5, FELT, layers)
    expected = {
        "Electrode": FELT.width * FELT.length * FELT.thickness,
        "InletChannel": OPENING * FELT.slot_depth,
        "OutletChannel": OPENING * FELT.slot_depth,
        "Membrane": FELT.width * FELT.length,
        "CurrentCollector": FELT.width * FELT.length - 2 * OPENING,
        "Inlet": OPENING,
        "Outlet": OPENING,
        "Walls": 2 * (FELT.width + FELT.length) * FELT.thickness + 2 * PERIMETER * FELT.slot_depth,
    }
    measures = create_measures(model)
    assert measures.keys() == expected.keys()
    for name, value in expected.items():
        assert measures[name] == pytest.approx(value, rel=1e-9), name


@pytest.mark.parametrize("layers", [1, 4])
def test_layers_through_the_felt(model, layers):
    """The felt's nodes lie in the planes of its layers."""
    meshes.create_ftff_cell(0.5, FELT, layers)
    _, coordinates, _ = model.mesh.getNodes()
    z = coordinates.reshape(-1, 3)[:, 2]
    heights = np.unique(np.round(z[z <= FELT.thickness + 1e-9], 9))
    np.testing.assert_allclose(heights, np.linspace(0.0, FELT.thickness, layers + 1))


def test_graded_layers(model):
    """With a grading of 2, the three layers are 1/7, 2/7 and 4/7 of the felt."""
    meshes.create_ftff_cell(0.5, FELT, 3, grading=2.0)
    _, coordinates, _ = model.mesh.getNodes()
    z = coordinates.reshape(-1, 3)[:, 2]
    heights = np.unique(np.round(z[z <= FELT.thickness + 1e-9], 9))
    np.testing.assert_allclose(heights, FELT.thickness * np.array([0, 1, 3, 7]) / 7)


def test_no_layers(model):
    """The felt needs at least one layer."""
    with pytest.raises(ValueError, match="at least one layer"):
        meshes.create_ftff_cell(0.5, FELT, 0)


@pytest.mark.parametrize(
    ("layers", "grading", "match"),
    [(4, 0.0, "must be positive"), (None, 2.0, "Only layers")],
)
def test_invalid_grading(model, layers, grading, match):
    """The grading is positive, and only of layers."""
    with pytest.raises(ValueError, match=match):
        meshes.create_ftff_cell(0.5, FELT, layers, grading=grading)
