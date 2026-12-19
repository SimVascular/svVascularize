import numpy
import trimesh
import pyvista
import pymeshfix


def convert_to_trimesh(pyvista_object):
    """
    Convert a PyVista triangle surface mesh
    to a Trimesh object.
    :param pyvista_object:
    :return:
    """
    msh = pyvista_object.triangulate()
    faces = msh.faces.reshape((-1, 4))[:, 1:].astype(int)
    vertices = msh.points.astype(float)
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def convert_to_pyvista(trimesh_object):
    """
    Convert a Trimesh object to a PyVista
    triangle surface mesh.
    :param trimesh_object:
    :return:
    """
    faces = numpy.hstack([numpy.full((len(trimesh_object.faces), 1), 3),
                          trimesh_object.faces])
    vertices = trimesh_object.vertices
    return pyvista.PolyData(vertices, faces.flatten())


def boolean(pyvista_object_1, pyvista_object_2, operation='union', fix_mesh=True, engine='manifold',
            *, allow_vtk=True):
    """
    Perform a boolean operation between two
    PyVista triangle surface meshes.
    :param pyvista_object_1:
    :param pyvista_object_2:
    :param operation:
    :param allow_vtk: Allow PyVista operations when no Trimesh backend is available.
    :return:
    """
    if operation not in ('union', 'intersection', 'difference'):
        raise ValueError("Unsupported boolean operation.")

    # Use Trimesh's default if it cannot list installed engines.
    engines = getattr(trimesh.boolean, 'engines_available', {None})
    if engines:
        backend = engine if engine in engines else None
        left = convert_to_trimesh(pyvista_object_1)
        right = convert_to_trimesh(pyvista_object_2)
        try:
            result_tm = getattr(left, operation)(right, engine=backend)
        except Exception as exc:
            raise RuntimeError(f"Trimesh {operation} ({backend or 'default'}): {exc}") from exc
        result = convert_to_pyvista(result_tm)
    else:
        # Fallback to PyVista/VTK boolean operations when no trimesh
        # boolean backend is available on the current platform.
        if not allow_vtk:
            raise RuntimeError("A Trimesh backend is required. Run `pip install manifold3d`.")
        if operation == 'union':
            result = pyvista_object_1.boolean_union(pyvista_object_2)
        elif operation == 'intersection':
            result = pyvista_object_1.boolean_intersection(pyvista_object_2)
        else:
            result = pyvista_object_1.boolean_difference(pyvista_object_2)

    if fix_mesh and not result.is_manifold:
        if operation == 'union':
            return _repair_union_surface(result)
        fix = pymeshfix.MeshFix(result)
        fix.repair(verbose=False)
        result = fix.mesh
    return result


def _repair_union_surface(surface):
    """Join coincident seam vertices so MeshFix sees connected branches."""
    surface = surface.clean(tolerance=0.0, absolute=True)
    if surface.is_manifold:
        return surface
    fix = pymeshfix.MeshFix(surface)
    fix.repair(verbose=False, remove_smallest_components=False)
    return fix.mesh
