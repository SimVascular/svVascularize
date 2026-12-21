"""Local surface connectivity for point clouds without supplied normals."""

from heapq import heappop, heappush

import numpy as np
from scipy.sparse import csr_matrix


def _tangent_planes(offsets, distances):
    """Fit unsigned normal axes and measure the RMS thickness of each neighborhood."""
    weights = np.exp(-np.square(distances / distances[:, -1:]))
    weights /= weights.sum(axis=1, keepdims=True)
    center = np.einsum('nk,nkd->nd', weights, offsets)
    centered = offsets - center[:, None, :]
    covariance = centered.transpose(0, 2, 1) @ (weights[:, :, None] * centered)
    values, vectors = np.linalg.eigh(covariance)
    variance = np.maximum(values[:, 0], np.finfo(float).eps * values[:, -1])
    return vectors[:, :, 0], np.sqrt(variance)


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
    axes, thickness = _tangent_planes(offsets, distances)

    neighbors = indices[:, 1:]
    lengths = distances[:, 1:]
    delta = offsets[:, 1:]
    other = axes[neighbors]
    alignment = np.einsum('nd,nkd->nk', axes, other)
    start = np.einsum('nd,nkd->nk', axes, delta)
    end = np.einsum('nkd,nkd->nk', other, delta)
    keep = np.abs(alignment) >= np.cos(np.deg2rad(feature_angle))
    keep &= np.abs(start) <= lengths * np.sin(np.deg2rad(tangent_angle))

    # Curvature gives opposite offsets at the two ends. A jump to a parallel
    # sheet gives offsets of the same sign, even for a nearly tangent edge.
    keep &= np.abs(start + np.sign(alignment) * end) <= 2 * thickness[:, None]
    rows, cols = np.nonzero(keep)
    graph = csr_matrix((lengths[rows, cols], (rows, neighbors[rows, cols])),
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
