"""Orient independently solved patches using their shared source points."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree


def _align_patches(agreement):
    """Propagate relative signs along the strongest overlaps in each component."""
    tree = minimum_spanning_tree(-abs(agreement))
    edges = (tree + tree.T).astype(bool).multiply(agreement.sign()).tolil()
    signs = np.zeros(agreement.shape[0], dtype=int)
    components = []
    for root in range(len(signs)):
        if signs[root]:
            continue
        signs[root] = 1
        group = [root]
        for i in group:
            for j, sign in zip(edges.rows[i], edges.data[i]):
                if not signs[j]:
                    signs[j] = signs[i] * sign
                    group.append(j)
        components.append(group)
    return signs, components


def _orient_shells(points, patches, components, signs, normals):
    """Orient each shell outward and count the shells enclosing each patch."""
    axes = np.arange(points.shape[1])
    shells = []
    for group in components:
        ids = np.unique(np.concatenate([patches[i].point_indices for i in group]))
        if len(ids) <= len(axes):
            continue
        x, n = points[ids], normals[ids]
        # A closed surface must have normals facing both ways on every axis.
        if np.any(n.min(axis=0) >= 0) or np.any(n.max(axis=0) <= 0):
            continue
        # At a coordinate maximum the outward normal points along that axis.
        # This also works when the centroid lies outside a concave surface.
        if np.sum(n[x.argmax(axis=0), axes] - n[x.argmin(axis=0), axes]) < 0:
            signs[group] *= -1
            n = -n
        shells.append((group, x, n))

    if len(shells) < 2:
        return None
    depths = np.zeros(len(patches), dtype=int)
    lower = np.array([x.min(axis=0) for _, x, _ in shells])
    upper = np.array([x.max(axis=0) for _, x, _ in shells])
    for i, (_, x, n) in enumerate(shells):
        candidates = np.all((lower >= lower[i]) & (upper <= upper[i]), axis=1)
        candidates[i] = False
        if not candidates.any():
            continue
        # A bounding box alone can enclose an object in the hole of a torus.
        # Check which side of the nearest tangent planes its samples occupy.
        tree = cKDTree(x)
        for j in np.flatnonzero(candidates):
            group, other, _ = shells[j]
            _, nearest = tree.query(other)
            if np.median(np.sum((other - x[nearest]) * n[nearest], axis=1)) < 0:
                depths[group] += 1
    return depths if depths.any() else None


def orient_patches(points, patches):
    """Align estimated normals and implicit functions, returning any nesting depths."""
    # One sparse row per patch. Its dot product with another row sums the
    # normal agreements at exactly the source points shared by the two.
    dim = points.shape[1]
    indices = np.concatenate([p.point_indices for p in patches])
    columns = indices[:, None] * dim + np.arange(dim)
    offsets = np.cumsum([0] + [p.points.size for p in patches])
    normals = np.concatenate([p.solver.get_normals() for p in patches])
    samples = csr_matrix((normals.ravel(), columns.ravel(), offsets),
                         shape=(len(patches), points.size))
    signs, components = _align_patches(samples @ samples.T)
    aligned = (samples.T @ signs).reshape(points.shape)
    lengths = np.linalg.norm(aligned, axis=1, keepdims=True)
    np.divide(aligned, lengths, out=aligned, where=lengths > 0)
    depths = _orient_shells(points, patches, components, signs, aligned)
    if depths is not None:
        signs[depths % 2 == 1] *= -1

    for patch, sign in zip(patches, signs):
        if sign < 0:
            patch.solver.normal_sign *= -1
            patch.constants *= -1
    return depths
