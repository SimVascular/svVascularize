"""Local surface connectivity for point clouds without supplied normals."""

from heapq import heappop, heappush

import numpy as np
from scipy.sparse import csr_matrix


def _normal_axes(offsets, distances):
    """Fit an unsigned normal to each neighborhood by weighted PCA."""
    # Give the farthest sample about 5% of the center's weight.
    weights = np.exp(-3 * np.square(distances / distances[:, -1:]))
    weights /= weights.sum(axis=1, keepdims=True)
    center = np.einsum('nk,nkd->nd', weights, offsets)
    centered = offsets - center[:, None, :]
    covariance = centered.transpose(0, 2, 1) @ (weights[:, :, None] * centered)
    _, vectors = np.linalg.eigh(covariance)
    return vectors[:, :, 0]


def surface_graph(tree, pca_neighbors, feature_angle, tangent_angle):
    """Connect mutual neighbors along a surface, with edge lengths in input units."""
    if not isinstance(pca_neighbors, (int, np.integer)) or pca_neighbors < tree.m:
        raise ValueError("pca_neighbors must be an integer at least as large as the point dimension.")
    if not 0 <= feature_angle <= 180:
        raise ValueError("feature_angle must be between 0 and 180 degrees.")
    if not 0 <= tangent_angle <= 90:
        raise ValueError("tangent_angle must be between 0 and 90 degrees.")
    if tree.n < 2:
        return csr_matrix((tree.n, tree.n))

    distances, indices = tree.query(tree.data, k=min(pca_neighbors, tree.n))
    offsets = tree.data[indices] - tree.data[:, None, :]
    axes = _normal_axes(offsets, distances)
    other = axes[indices]
    alignment = np.einsum('nd,nkd->nk', axes, other)
    start = np.einsum('nd,nkd->nk', axes, offsets)
    end = np.einsum('nkd,nkd->nk', other, offsets)
    keep = distances > 0
    keep &= np.abs(alignment) >= np.cos(np.deg2rad(feature_angle))
    keep &= np.abs(start) <= distances * np.sin(np.deg2rad(tangent_angle))

    # After sign alignment, curvature tends to give opposite offsets at the
    # two ends. Reject unusually large sums to avoid jumping between sheets.
    residual = start + np.sign(alignment) * end
    tolerance = np.sqrt(np.finfo(float).eps) * distances[:, -1:]
    keep &= np.abs(residual) <= residual.std(axis=1, keepdims=True) + tolerance
    rows, cols = np.nonzero(keep)
    graph = csr_matrix((distances[rows, cols], (rows, indices[rows, cols])),
                       shape=(tree.n, tree.n))
    # Each endpoint must accept the edge in its own tangent plane.
    return graph.minimum(graph.T)


def surface_patch(graph, seed, limit):
    """Stop Dijkstra's search after the nearest reachable patch points."""
    queue = [(0.0, seed)]
    distances = {seed: 0.0}
    patch = []
    while queue:
        distance, i = heappop(queue)
        if distance > distances[i]:
            continue
        patch.append(i)
        if len(patch) == limit:
            break
        start, stop = graph.indptr[i:i + 2]
        for j, length in zip(graph.indices[start:stop], graph.data[start:stop]):
            candidate = distance + length
            if candidate < distances.get(j, np.inf):
                distances[j] = candidate
                heappush(queue, (candidate, j))
    return np.asarray(patch, dtype=np.int64)
