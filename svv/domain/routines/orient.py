"""Orient independently solved patches using their shared source points."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree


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


def orient_patches(points, patches):
    """Align estimated normals and the corresponding implicit functions."""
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

    for patch, sign in zip(patches, signs):
        if sign < 0:
            patch.solver.normal_sign *= -1
            patch.constants *= -1
