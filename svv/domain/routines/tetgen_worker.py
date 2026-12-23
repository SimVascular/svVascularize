# tetgen_worker.py
import sys
import json
import numpy as np
import pyvista as pv
import tetgen
from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints


def _inside(surface, points):
    """Count shell crossings, independent of the input winding."""
    selector = vtkSelectEnclosedPoints()
    selector.SetSurfaceData(surface)
    selector.SetInputData(pv.PolyData(points))
    selector.SetTolerance(0.0)
    selector.Update()
    return pv.wrap(selector.GetOutput()).point_data["SelectedPoints"].astype(bool)


def _cavity_points(surface):
    """Find one point just inside each shell at odd nesting depth."""
    # Discard any stored normals before orienting each shell outwards.
    shells = pv.PolyData(surface.points, surface.faces).connectivity()
    if not shells.n_cells or shells.cell_data["RegionId"].max() == 0:
        return []

    shells = shells.compute_normals(auto_orient_normals=True, point_normals=False)
    shells = shells.compute_cell_sizes(length=False, volume=False)
    regions = shells.cell_data["RegionId"]
    areas = shells.cell_data["Area"]
    points = []
    for region in np.unique(regions):
        # A shell's center can lie outside it or inside a nested solid. Step
        # inward from a large face, stopping short of every other triangle.
        face = np.argmax(np.where(regions == region, areas, 0))
        center = shells.points[shells.regular_faces[face]].mean(axis=0, dtype=float)
        _, nearest = shells.remove_cells([face]).find_closest_cell(center, return_closest_point=True)
        offset = 0.5 * np.linalg.norm(center - nearest)
        points.append(center - offset * shells.cell_normals[face])

    points = np.asarray(points)
    return points[~_inside(shells, points)]


def main(surface_path: str, out_path: str, config_path: str):
    # Load surface mesh
    surface = pv.read(surface_path)

    # Load tetrahedralize args/kwargs
    with open(config_path, "r") as f:
        cfg = json.load(f)

    args = cfg.get("args", [])
    kwargs = cfg.get("kwargs", {})

    # Run TetGen
    tgen = tetgen.TetGen(surface)
    holes = _cavity_points(surface) if cfg.get("detect_cavities") else []
    supports_holes = hasattr(tgen, "add_hole")
    if supports_holes:
        for point in holes:
            tgen.add_hole(point)
    result = tgen.tetrahedralize(*args, **kwargs)

    # Handle different return formats from tetgen versions
    # Older versions return (nodes, elems), newer may return more values
    if isinstance(result, tuple):
        nodes, elems = result[0], result[1]
    else:
        # Some versions return a grid directly
        nodes = tgen.node
        elems = tgen.elem

    if len(holes) and not supports_holes:
        # Older bindings still constrain tetrahedra to the input facets, so
        # each cell lies entirely on one side of every cavity wall.
        centers = nodes[elems[:, :4]].mean(axis=1)
        kept = elems[_inside(surface, centers)]
        used, indices = np.unique(kept, return_inverse=True)
        nodes, elems = nodes[used], indices.reshape(kept.shape)

    # Save result
    np.savez(out_path, nodes=nodes, elems=elems)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(
            "Usage: python tetgen_worker.py <surface_path> <out_path> <config_path>",
            file=sys.stderr,
        )
        sys.exit(1)

    main(sys.argv[1], sys.argv[2], sys.argv[3])
