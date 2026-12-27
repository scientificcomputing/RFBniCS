"""Flow-through cells: a felt fed by two slots of rounded ends, built with Gmsh in mm.

The slots run across the felt's width, one near each end of its length. The
electrolyte enters through the open face of one slot, crosses the felt along
its length and leaves through the other. The models are in mm, which
:func:`rfbnics.meshes.create_mesh` takes as their unit.
"""

import dataclasses

import gmsh
import numpy as np

__all__ = [
    "CHANNELS",
    "FACETS",
    "SlottedFelt",
    "create_flow_through_cell",
    "create_ftff_cell",
    "create_ftff_section",
]

CHANNELS = ("InletChannel", "OutletChannel")
"""The cell markers of the two channels."""

FACETS = ("Inlet", "Outlet", "CurrentCollector", "Membrane", "Walls")
"""The facet markers of a flow-through cell."""


@dataclasses.dataclass(frozen=True)
class SlottedFelt:
    """A felt fed by two slots of rounded ends, in mm.

    The slots run across the felt's width, one near each end of its length.
    The electrolyte enters through the open face of one slot, crosses the
    felt along its length and leaves through the other.

    Attributes:
        width: The felt's extent along the slots.
        length: The felt's extent from slot to slot.
        thickness: The felt's thickness, from the membrane to the collector.
        slot_width: The width of a slot, along the felt's length.
        slot_depth: The depth of a slot, along the felt's thickness.
        slot_ends: Where the slots start and end along the felt's width.
        slot_centers: The centers of the inlet and the outlet slot along the
            felt's length.
    """

    width: float
    length: float
    thickness: float
    slot_width: float
    slot_depth: float
    slot_ends: tuple[float, float]
    slot_centers: tuple[float, float]


def _add_regions(dim: int, fragments: list[list[tuple[int, int]]]) -> None:
    """Add the physical groups of the felt and the two slots.

    Args:
        dim: The dimension of the regions.
        fragments: The entities of the felt and of each slot, as Gmsh's
            ``fragment`` returns them.
    """
    for name, entities in zip(("Electrode", *CHANNELS), fragments, strict=True):
        gmsh.model.addPhysicalGroup(dim, [t for d, t in entities if d == dim], name=name)


def _add_boundaries(dim: int, boundaries: dict[str, list[int]]) -> None:
    """Add the physical groups of the boundaries of a flow-through cell.

    Args:
        dim: The dimension of the boundaries.
        boundaries: The entities of each facet marker.
    """
    for name, tags in boundaries.items():
        gmsh.model.addPhysicalGroup(dim, tags, name=name)


def _mark_ftff_boundaries(felt: SlottedFelt) -> None:
    """Add the physical groups of the boundaries of the 3D flow-through flow field cell.

    A flat face at z = 0 is the membrane, at the felt's top the current
    collector, and at the slots' top the inlet or the outlet, by the half of
    the felt's length it lies in. Every other boundary face is a wall.

    Args:
        felt: The felt.
    """
    boundaries: dict[str, list[int]] = {name: [] for name in FACETS}
    top, tol = felt.thickness + felt.slot_depth, 1e-6
    for dim, tag in gmsh.model.getEntities(2):
        volumes, _ = gmsh.model.getAdjacencies(dim, tag)
        if len(volumes) == 2:
            continue
        _, ymin, zmin, _, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        flat = abs(zmax - zmin) < tol
        if flat and abs(zmin) < tol:
            boundaries["Membrane"].append(tag)
        elif flat and abs(zmin - felt.thickness) < tol:
            boundaries["CurrentCollector"].append(tag)
        elif flat and abs(zmin - top) < tol:
            inlet = (ymin + ymax) / 2 < felt.length / 2
            boundaries["Inlet" if inlet else "Outlet"].append(tag)
        else:
            boundaries["Walls"].append(tag)
    _add_boundaries(2, boundaries)


def create_ftff_cell(
    size: float, felt: SlottedFelt, layers: int | None = None, grading: float = 1.0
) -> None:
    """Create the Gmsh model of the flow-through flow field cell, in mm.

    The felt spans its width along x, its length along y and its thickness
    along z: the membrane at z = 0, the current collector at the felt's top,
    and the slots above it, open at their top.

    With ``layers``, the felt is the membrane's triangles extruded through its
    thickness in that many layers of prisms, each split into tetrahedra, and
    the slots are their openings' triangles extruded in layers of about
    ``size``. A felt far thinner than it is long then has cells across its
    thickness without small cells along its length and width. Each layer is
    ``grading`` times as thick as the one below it, so a grading above one
    resolves a boundary layer at the membrane.

    Args:
        size: The largest cell size, in mm; with ``layers``, the size along
            the membrane.
        felt: The felt.
        layers: The number of layers of cells through the felt's thickness,
            or ``None`` for cells of ``size`` throughout.
        grading: The ratio of the thickness of each layer to that of the
            layer below it.

    Raises:
        ValueError: If ``layers`` is less than one, if ``grading`` is not
            positive, or if ``grading`` is not one without ``layers``.
    """
    if layers is not None and layers < 1:
        raise ValueError(f"The felt needs at least one layer, got {layers}.")
    if grading <= 0.0:
        raise ValueError(f"The grading must be positive, got {grading}.")
    if layers is None and grading != 1.0:
        raise ValueError("Only layers can be graded.")
    occ = gmsh.model.occ
    radius = felt.slot_width / 2
    start, end = felt.slot_ends[0] + radius, felt.slot_ends[1] - radius

    def create_slot(center: float) -> int:
        """Create a slot, a box with half cylinders at its ends.

        Args:
            center: The center of the slot along the felt's length, in mm.

        Returns:
            The tag of the slot's volume.
        """
        box = occ.addBox(
            start,
            center - radius,
            felt.thickness,
            end - start,
            felt.slot_width,
            felt.slot_depth,
        )
        caps = [
            occ.addCylinder(x, center, felt.thickness, 0.0, 0.0, felt.slot_depth, radius)
            for x in (start, end)
        ]
        fused, _ = occ.fuse([(3, box)], [(3, cap) for cap in caps])
        return fused[0][1]

    def create_opening(center: float) -> int:
        """Create a slot's opening in the plane z = 0, a rectangle with half disks at its ends.

        Args:
            center: The center of the slot along the felt's length, in mm.

        Returns:
            The tag of the opening's surface.
        """
        rectangle = occ.addRectangle(start, center - radius, 0.0, end - start, felt.slot_width)
        disks = [occ.addDisk(x, center, 0.0, radius, radius) for x in (start, end)]
        fused, _ = occ.fuse([(2, rectangle)], [(2, disk) for disk in disks])
        return fused[0][1]

    if layers is None:
        box = occ.addBox(0.0, 0.0, 0.0, felt.width, felt.length, felt.thickness)
        slots = [create_slot(center) for center in felt.slot_centers]
        occ.synchronize()
        _, fragments = occ.fragment([(3, box)], [(3, s) for s in slots])
        occ.synchronize()
        _add_regions(3, fragments)
    else:
        # The membrane, split by the slots' openings, extruded through the felt
        membrane = occ.addRectangle(0.0, 0.0, 0.0, felt.width, felt.length)
        openings = [create_opening(center) for center in felt.slot_centers]
        _, pieces = occ.fragment([(2, membrane)], [(2, o) for o in openings])
        openings = [piece[0][1] for piece in pieces[1:]]
        thicknesses = grading ** np.arange(layers)
        felt_columns = occ.extrude(
            pieces[0],
            0.0,
            0.0,
            felt.thickness,
            numElements=[1] * layers,
            heights=list(np.cumsum(thicknesses) / thicknesses.sum()),
            recombine=False,
        )
        occ.synchronize()

        def is_top(dim: int, tag: int) -> bool:
            """Whether a face lies in the plane of the felt's top."""
            _, _, zmin, _, _, zmax = gmsh.model.getBoundingBox(dim, tag)
            return abs(zmin - felt.thickness) < 1e-6 and abs(zmax - felt.thickness) < 1e-6

        def center_of(dim: int, tag: int) -> tuple[float, float]:
            """The center of mass of a face, along the felt's width and length."""
            x, y, _ = occ.getCenterOfMass(dim, tag)
            return round(x, 6), round(y, 6)

        # The slots, extruded from the tops of the openings' columns
        tops = {center_of(d, t): t for d, t in felt_columns if d == 2 and is_top(d, t)}
        slot_layers = max(1, round(felt.slot_depth / size))
        slots = [
            occ.extrude(
                [(2, tops[center_of(2, opening)])],
                0.0,
                0.0,
                felt.slot_depth,
                numElements=[slot_layers],
                recombine=False,
            )
            for opening in openings
        ]
        occ.synchronize()
        _add_regions(3, [[(d, t) for d, t in entities] for entities in (felt_columns, *slots)])
    _mark_ftff_boundaries(felt)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(3)


def create_ftff_section(size: float, felt: SlottedFelt) -> None:
    """Create the Gmsh model of the 2D section of the flow-through flow field cell, in mm.

    The section is the plane of the felt's length and thickness: the length
    along x and the thickness along y, with the membrane at y = 0, the
    current collector at the felt's top and the slots above it.

    Args:
        size: The largest cell size, in mm.
        felt: The felt.
    """
    occ = gmsh.model.occ
    box = occ.addRectangle(0.0, 0.0, 0.0, felt.length, felt.thickness)
    half = felt.slot_width / 2
    slots = [
        occ.addRectangle(center - half, felt.thickness, 0.0, felt.slot_width, felt.slot_depth)
        for center in felt.slot_centers
    ]
    occ.synchronize()
    _, fragments = occ.fragment([(2, box)], [(2, s) for s in slots])
    occ.synchronize()
    _add_regions(2, fragments)
    boundaries: dict[str, list[int]] = {name: [] for name in FACETS}
    top, tol = felt.thickness + felt.slot_depth, 1e-6
    for dim, tag in gmsh.model.getEntities(1):
        surfaces, _ = gmsh.model.getAdjacencies(dim, tag)
        if len(surfaces) == 2:
            continue
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        horizontal = abs(ymax - ymin) < tol
        if horizontal and abs(ymin) < tol:
            boundaries["Membrane"].append(tag)
        elif horizontal and abs(ymin - felt.thickness) < tol:
            boundaries["CurrentCollector"].append(tag)
        elif horizontal and abs(ymin - top) < tol:
            inlet = (xmin + xmax) / 2 < felt.length / 2
            boundaries["Inlet" if inlet else "Outlet"].append(tag)
        else:
            boundaries["Walls"].append(tag)
    _add_boundaries(1, boundaries)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(2)


def create_flow_through_cell(size: float, felt: SlottedFelt) -> None:
    """Create the Gmsh model of a flow-through cell with the slots below the felt, in mm.

    The felt spans its thickness along x, its length along y and its width
    along z. The slots lie at x in [0, depth], open at x = 0, and the felt at
    x in [depth, depth + thickness]: the current collector at x = depth and
    the membrane at the far face. The mesh is optimized with Netgen.

    Args:
        size: The largest cell size, in mm; the smallest is half of it.
        felt: The felt.
    """
    occ = gmsh.model.occ

    def create_slot(center: float) -> int:
        """Create a slot, a box with half cylinders at its ends.

        Args:
            center: The center of the slot along the felt's length, in mm.

        Returns:
            The tag of the slot's volume.
        """
        radius = felt.slot_width / 2
        start, end = felt.slot_ends
        box = occ.addBox(0.0, center - radius, start, felt.slot_depth, felt.slot_width, end - start)
        caps = [
            occ.addCylinder(0.0, center, z, felt.slot_depth, 0.0, 0.0, radius) for z in (start, end)
        ]
        fused, _ = occ.fuse([(3, box)], [(3, cap) for cap in caps])
        return fused[0][1]

    box = occ.addBox(felt.slot_depth, 0.0, 0.0, felt.thickness, felt.length, felt.width)
    slots = [create_slot(center) for center in felt.slot_centers]
    occ.synchronize()
    _, fragments = occ.fragment([(3, box)], [(3, s) for s in slots])
    occ.synchronize()
    _add_regions(3, fragments)
    boundaries: dict[str, list[int]] = {name: [] for name in FACETS}
    tol = 1e-4
    for dim, tag in gmsh.model.getEntities(2):
        volumes, _ = gmsh.model.getAdjacencies(dim, tag)
        if len(volumes) == 2:
            continue
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        flat = abs(xmax - xmin) < tol
        if flat and abs(xmin) < tol:
            center = (ymin + ymax) / 2
            inlet, outlet = felt.slot_centers
            near_inlet = abs(center - inlet) < abs(center - outlet)
            boundaries["Inlet" if near_inlet else "Outlet"].append(tag)
        elif flat and abs(xmin - felt.slot_depth) < tol:
            boundaries["CurrentCollector"].append(tag)
        elif flat and abs(xmin - felt.slot_depth - felt.thickness) < tol:
            boundaries["Membrane"].append(tag)
        else:
            boundaries["Walls"].append(tag)
    _add_boundaries(2, boundaries)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size / 2)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.optimize("Netgen")
