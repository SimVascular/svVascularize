import numpy as np
import pyvista as pv
from scipy.spatial import ConvexHull, cKDTree
from svv.domain.patch import Patch, _prepare_queries
from svv.domain.routines.allocate import allocate
from svv.domain.routines.orient import orient_patches
from svv.domain.routines.discretize import closed_surfaces, contour
from svv.domain.io.read import read
from svv.domain.routines.tetrahedralize import tetrahedralize, triangulate
from svv.domain.routines.c_sample import pick_from_tetrahedron, pick_from_triangle, pick_from_line
from concurrent.futures import ProcessPoolExecutor, as_completed
from svv.domain.routines.boolean import boolean
# from svtoolkit.tree.utils.KDTreeManager import KDTreeManager
from svv.tree.utils.TreeManager import KDTreeManager, USearchTree
from time import perf_counter
from typing import Optional
from tqdm import trange, tqdm
from sklearn.neighbors import BallTree
import random


def _invoke_progress(progress_callback, progress=None, label=None, indeterminate=None):
    if progress_callback is None:
        return
    if progress is not None:
        progress = float(np.clip(progress, 0.0, 1.0))
    progress_callback(progress, label, indeterminate)


class Domain(object):
    def __init__(self, *args, **kwargs):
        """
        The Domain class defines the region in space that
        will be recognized by svtoolkit when generating
        vascular networks. The class abstracts the physical
        representation of the space to allow for efficient
        interrogation and data manipulation.

        Parameters
        ----------
        args : list
            A list of arguments to be passed to the Domain
            object. The arguments can be a single numpy array
            of points, a single numpy array of points and
            normals, or a PyVista object.
        kwargs : dict
            A dictionary of keyword arguments to be passed
            to the Domain object.
        """
        self.patches = []
        self.functions = []
        self.function_tree = None
        self._patch_depths = None
        self._layer_trees = []
        self._composite_operation = None
        self._composite_operands = None
        self.points = None
        self.normals = None
        self.boundary = None
        self.original_boundary = None
        self.grid = None
        self.mesh = None
        self.random_seed = None
        self.random_generator = None
        self.characteristic_length = None
        self.mesh_tree = None
        self.boundary_nodes = None
        self.boundary_vertices = None
        self.mesh_nodes = None
        self.mesh_vertices = None
        self.convexity = None
        self.random_points = None
        if len(args) > 0:
            self.set_data(*args, **kwargs)

    # ---------------------------
    # Persistence: .dmn format
    # ---------------------------
    def save(self, path, include_boundary=False, include_mesh=False, include_patch_normals=True):
        """
        Save this Domain to a custom .dmn file.

        Parameters
        ----------
        path : str
            Output filename. If no extension is provided, ".dmn" is appended.
        include_boundary : bool, optional
            When True, persist the boundary mesh arrays (points + faces/lines) so
            visualization can be restored without recomputation. Requires pyvista
            at load time. Default False.
        include_mesh : bool, optional
            When True, persist the interior mesh arrays (nodes + connectivity) so
            interior sampling and mesh metrics can be restored without recomputation.
            Requires pyvista and scikit-learn (BallTree) at load time. Default False.
        include_patch_normals : bool, optional
            When True (default), include per‑patch normals (if available) alongside
            patch points to fully restore Patch objects on load. This enables a
            subsequent `Domain.build()` to use reconstructed patches rather than
            the stored fast‑eval arrays.

        Notes
        -----
        - The .dmn container is a compressed NumPy archive written with the .dmn
          extension. It contains precomputed arrays (A/B/C/D/PTS) used by the fast
          evaluator and metadata necessary to rebuild the k‑d tree and optional
          boundary/mesh. Ensure `create()`, `solve()`, and `build()` have run so
          these arrays exist; otherwise save() will raise an error.
        - Boundary and mesh persistence are optional to keep files compact.

        Returns
        -------
        str
            The path written to (with the ``.dmn`` extension enforced).
        """
        from svv.domain.io.dmn import write_dmn
        return write_dmn(
            self,
            path,
            include_boundary=include_boundary,
            include_mesh=include_mesh,
            include_patch_normals=include_patch_normals,
        )

    @classmethod
    def load(cls, path):
        """
        Load a Domain from a .dmn file produced by `save`.

        Parameters
        ----------
        path : str
            Path to a .dmn file.

        Returns
        -------
        Domain
            A fully initialized Domain instance:
            - Ready for fast evaluation via `__call__` (evaluate_fast path).
            - With `function_tree` rebuilt.
            - With `patches` reconstructed from stored arrays (including per‑patch
              normals when saved), enabling you to call `build()` again to derive
              boundary/mesh artifacts in the usual workflow.

        Notes
        -----
        If boundary/mesh were stored, they are also reconstructed to speed up
        visualization and interior point queries.
        """
        from svv.domain.io.dmn import read_dmn
        return read_dmn(path)

    def set_data(self, *args, **kwargs):
        """
        Set the data for the domain from point-wise data
        or a PyVista object.
        """
        if not args:
            raise ValueError("No data provided.")
        if len(args) > 2:
            raise ValueError("Too many arguments.")
        if len(args) == 1 and isinstance(args[0], pv.DataSet):
            boundary = args[0]
            if isinstance(boundary, pv.UnstructuredGrid):
                boundary = boundary.extract_surface()
            self.points, self.normals, self.n, self.d = read(boundary, **kwargs)
            self.original_boundary = boundary.copy(deep=True)
            return None

        points = np.asarray(args[0], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError("Expected points of shape (n, d) with d >= 2.")
        normals = None
        if len(args) == 2 and args[1] is not None:
            normals = np.asarray(args[1], dtype=np.float64)
            if normals.shape != points.shape:
                raise ValueError("Normals must have the same shape as points.")
        self.points = points
        self.normals = normals
        self.n, self.d = points.shape
        self.original_boundary = None
        return None

    def set_random_seed(self, seed):
        """
        Set the random seed for the domain.
        """
        self.random_seed = seed
        return None

    def set_random_generator(self):
        """
        Set the random generator for the domain.
        """
        self.random_generator = np.random.Generator(np.random.PCG64(seed=self.random_seed))
        return None

    def create(self,
               min_patch_size: int = 10,
               max_patch_size: int = 20,
               overlap: float = 0.2,
               feature_angle: float = 30,
               progress_callback=None, *,
               tangent_angle: float = 15,
               pca_neighbors: Optional[int] = None) -> None:
        """
        Partition input data into spatial patches and initialize Patch objects.

        This is the first step of the domain pipeline (create → solve → build).
        It groups the input point cloud (and optional normals) into overlapping
        local neighborhoods (“patches”) and instantiates a Patch for each one.
        Internally this delegates to `svv.domain.routines.allocate.allocate`,
        which performs the neighbor search, duplicate handling, and optional
        feature‑angle filtering.

        Parameters
        ----------
        min_patch_size : int, optional
            Target minimum number of points per patch. Default 10.
        max_patch_size : int, optional
            Target maximum points per patch (nearest‑neighbor window). Default 20.
        overlap : float, optional
            Fraction [0, 1] controlling allowed overlap of point indices between
            patches; higher permits more shared points. Default 0.2.
        feature_angle : float, optional
            Maximum angle in degrees between supplied normals or between local
            tangent planes when normals are absent. Default 30.
        progress_callback : callable, optional
            Receives the progress fraction, status text and indeterminate flag.
        tangent_angle : float, optional
            For points without normals, maximum angle in degrees between an
            edge and the tangent plane at each endpoint. Default 15.
        pca_neighbors : int, optional
            Samples per local plane fit when normals are absent, including
            the center. Defaults to the larger of 40 and the point dimension.

        Side Effects
        ------------
        - Populates `self.patches` with Patch instances. Each Patch receives its
          subset of points (and normals if available) and, by default, builds a
          Kernel and sets initial values in `Patch.set_data`.

        Notes
        -----
        - Without normals, patches grow along shortest paths between neighbors
          with compatible tangent planes. PCA guides allocation only. The solver
          estimates the normals. Small connected regions can yield undersized patches.
        - If normals are provided, the `feature_angle` criterion is enforced and
          duplicate points with incompatible normals are handled by `allocate`.
        - No solving or function assembly happens here; call `solve()` next to fit
          per‑patch coefficients, then `build()` to assemble the global implicit
          function and precompute fast‑evaluation arrays.
        """
        last_progress = 0.0

        def report(progress=None, label=None, indeterminate=None, force=False):
            nonlocal last_progress
            if progress is not None:
                progress = max(last_progress, float(np.clip(progress, 0.0, 1.0)))
                if not force and progress < 1.0 and (progress - last_progress) < 0.005:
                    return
                last_progress = progress
            _invoke_progress(progress_callback, progress, label, indeterminate)

        def map_stage(start, end):
            span = end - start

            def _stage_report(progress=None, label=None, indeterminate=None):
                if progress is None:
                    report(None, label, indeterminate)
                else:
                    report(start + span * progress, label, indeterminate)

            return _stage_report

        self.patches = []
        report(0.0, "Preparing domain patches...", force=True)
        if pca_neighbors is None:
            pca_neighbors = max(40, self.d)
        patch_data = allocate(self.points, self.normals,
                              min_patch_size=min_patch_size,
                              max_patch_size=max_patch_size,
                              overlap=overlap,
                              feature_angle=feature_angle,
                              tangent_angle=tangent_angle,
                              pca_neighbors=pca_neighbors,
                              return_indices=True,
                              progress_callback=map_stage(0.0, 0.7))
        total_patches = len(patch_data)
        if total_patches == 0:
            report(1.0, "No patches created", force=True)
            return None
        update_every = max(1, total_patches // 100)
        for i in trange(total_patches, desc='Creating patches', unit='patch', leave=False,
                        disable=progress_callback is not None):
            points, normals, indices = patch_data[i]
            patch = Patch()
            patch.set_data(points, normals, point_indices=indices)
            self.patches.append(patch)
            if (i + 1) % update_every == 0 or i + 1 == total_patches:
                report(
                    0.7 + 0.3 * ((i + 1) / total_patches),
                    f"Creating patch kernels ({i + 1}/{total_patches})...",
                )
        report(1.0, "Domain patch creation complete", force=True)
        return None

    def solve(self, method: str = "L-BFGS-B", precision: int = 9, progress_callback=None) -> None:
        """
        Solve each Patch's interpolation problem before blending.

        Parameters
        ----------
        method : str, optional
            Optimization method passed to the underlying SciPy optimizer via
            `Patch.solve`. Default "L-BFGS-B".
        precision : int, optional
            Number of decimal places for rounding the solved constants per patch.
            Default 9.

        Notes
        -----
        This step computes per‑patch coefficients used later by `build()` to
        assemble the global implicit function and fast‑evaluation arrays.
        Without supplied normals, shared point indices align patch signs.
        On closed surfaces, normals point out of the material, including
        into cavities. Open surfaces have no unique outward direction.
        """
        total_patches = len(self.patches)
        if total_patches == 0:
            _invoke_progress(progress_callback, 1.0, "No patches to solve", None)
            return None
        update_every = max(1, total_patches // 100)
        for i in trange(total_patches, desc='Solving patches', unit='patch', leave=False,
                        disable=progress_callback is not None):
            self.patches[i].solve(method=method, precision=precision)
            if progress_callback is not None and ((i + 1) % update_every == 0 or i + 1 == total_patches):
                _invoke_progress(
                    progress_callback,
                    (i + 1) / total_patches,
                    f"Solving patches ({i + 1}/{total_patches})...",
                    None,
                )
        self._patch_depths = None
        if self.normals is None:
            self._patch_depths = orient_patches(self.points, self.patches)
        _invoke_progress(progress_callback, 1.0, "Domain solve complete", None)
        return None

    def build(self, resolution: int = 25, skip_boundary: bool = False,
              progress_callback=None, *, padding=None, spacing=None, **interior_kwargs) -> None:
        """
        Assemble the global implicit function and optional boundary/mesh artifacts.

        This combines per‑patch solutions into a structure that supports fast
        evaluation of the implicit field via `evaluate_fast`/`__call__`. When a
        Domain is loaded from a .dmn file, precomputed arrays may be present and
        this method will reuse them, only rebuilding missing lightweight indices.

        Parameters
        ----------
        resolution : int, optional
            Grid resolution used when extracting the boundary surface/curve.
            Higher values yield finer boundaries at increased cost. Default 25.
        skip_boundary : bool, optional
            When True, skip building boundary and interior mesh artifacts and
            only assemble fast‑evaluation structures. Above three dimensions,
            build always stops after assembling the interpolant.
        padding : float, optional
            Fraction of each 3D axis span added on each side. Default 0.1.
        spacing : float or tuple of three floats, optional
            Physical distance between 3D grid points, uniform or per axis.
            Overrides resolution and rounds the bounds outward to whole cells.
        interior_kwargs : dict, optional
            Additional keyword arguments forwarded to get_interior(), including
            TetGen options and remeshing fallback controls.
        """
        skip_boundary = skip_boundary or self.d > 3
        last_progress = 0.0

        def report(progress=None, label=None, indeterminate=None, force=False):
            nonlocal last_progress
            if progress is not None:
                progress = max(last_progress, float(np.clip(progress, 0.0, 1.0)))
                if not force and progress < 1.0 and (progress - last_progress) < 0.005:
                    return
                last_progress = progress
            _invoke_progress(progress_callback, progress, label, indeterminate)

        if getattr(self, '_composite_operation', None) is not None:
            report(0.0, "Building composite domain structures...", force=True)
            self._build_composite_function_tree()
            report(0.55, "Composite evaluator ready")
            if self.random_generator is None:
                self.set_random_generator()
            if not skip_boundary:
                report(0.65, "Extracting domain boundary...")
                self.get_boundary(resolution, padding=padding, spacing=spacing)
                report(0.8, "Domain boundary extracted")
                if self.points.shape[1] == 3:
                    report(None, "Tetrahedralizing domain interior...", True)
                else:
                    report(0.82, "Triangulating domain interior...")
                self.get_interior(**interior_kwargs)
                report(0.97, "Interior mesh ready", False)
            report(1.0, "Domain build complete", False, force=True)
            return None

        if len(getattr(self, 'patches', [])) == 0 and hasattr(self, 'PTS'):
            report(0.0, "Rebuilding cached domain structures...", force=True)
            if getattr(self, 'function_tree', None) is None:
                # Find the first non-NaN point per patch
                firsts = []
                for pts in self.PTS:
                    valid = np.any(~np.isnan(pts), axis=1)
                    if np.any(valid):
                        firsts.append(pts[np.argmax(valid)])
                if len(firsts) == 0:
                    raise ValueError("Loaded domain lacks valid PTS to rebuild function_tree.")
                self._build_function_tree(np.asarray(firsts))
            if self.random_generator is None:
                self.set_random_generator()
            report(0.35, "Cached evaluator ready")
            if not skip_boundary:
                # Explicit grid options override the boundary and mesh saved in .dmn.
                rebuild = padding is not None or spacing is not None
                has_boundary = getattr(self, 'boundary', None) is not None
                has_mesh = (
                    getattr(self, 'mesh', None) is not None and
                    getattr(self, 'mesh_tree', None) is not None
                )
                if rebuild or not has_boundary:
                    report(0.5, "Extracting domain boundary...")
                    self.get_boundary(resolution, padding=padding, spacing=spacing)
                    report(0.7, "Domain boundary extracted")
                if rebuild or not has_mesh:
                    if self.points.shape[1] == 3:
                        report(None, "Tetrahedralizing domain interior...", True)
                    else:
                        report(0.75, "Triangulating domain interior...")
                    self.get_interior(**interior_kwargs)
                    report(0.95, "Interior mesh ready", False)
            report(1.0, "Domain build complete", False, force=True)
            return None
        functions = []
        firsts = []
        total_patches = len(self.patches)
        update_every = max(1, total_patches // 100) if total_patches > 0 else 1
        report(0.0, "Building patch functions...", force=True)
        for i, patch in enumerate(self.patches):
            func = patch.build()
            firsts.append(func.first)
            functions.append(func)
            if (i + 1) % update_every == 0 or i + 1 == total_patches:
                report(0.4 * ((i + 1) / total_patches), f"Building patch functions ({i + 1}/{total_patches})...")
        self._build_function_tree(np.array(firsts))
        self.functions = functions

        # Pad the sample axis. Each point or vector has one coordinate axis.
        point_shape = (total_patches, max(len(f.points) for f in functions))
        self.A = np.full(point_shape, np.nan)
        self.B = np.full(point_shape + (self.d,), np.nan)
        self.C = np.empty((total_patches, self.d))
        self.D = np.empty(total_patches)
        self.PTS = np.full_like(self.B, np.nan)
        for i, function in enumerate(functions):
            n = len(function.points)
            self.A[i, :n] = function.a
            self.B[i, :n] = function.b
            self.C[i] = function.c
            self.D[i] = function.d
            self.PTS[i, :n] = function.pts
        report(0.55, "Fast evaluation structures assembled")
        if self.random_generator is None:
            self.set_random_generator()
        if not skip_boundary:
            report(0.65, "Extracting domain boundary...")
            self.get_boundary(resolution, padding=padding, spacing=spacing)
            report(0.8, "Domain boundary extracted")
            if self.points.shape[1] == 3:
                report(None, "Tetrahedralizing domain interior...", True)
            else:
                report(0.82, "Triangulating domain interior...")
            self.get_interior(**interior_kwargs)
            report(0.97, "Interior mesh ready", False)
        report(1.0, "Domain build complete", False, force=True)
        return None

    def __call__(self, points, **kwargs):
        """Evaluate points of shape (..., d) and return values of shape (..., 1)."""
        return self.evaluate_fast(points, **kwargs)

    def _build_function_tree(self, firsts):
        """Index each nesting level separately when a domain has cavities."""
        self.function_tree = cKDTree(firsts)
        self._layer_trees = []
        if self._patch_depths is not None:
            for depth in np.unique(self._patch_depths):
                ids = np.flatnonzero(self._patch_depths == depth)
                self._layer_trees.append((cKDTree(firsts[ids]), ids))

    def _build_composite_function_tree(self):
        """Build a representative-point index for a composite domain."""
        tree_points = []
        for operand in self._composite_operands:
            if getattr(operand, '_composite_operation', None) is not None:
                operand._build_composite_function_tree()
            operand_tree = operand.function_tree
            if operand_tree is None:
                raise ValueError(
                    "Composite domain operands must be built before the composite domain."
                )
            points = np.asarray(getattr(operand_tree, 'data', None))
            if points.ndim != 2 or points.shape[0] == 0:
                raise ValueError("Composite domain operand has an invalid function tree.")
            if points.shape[1] != self.d:
                raise ValueError("Composite domain operand dimension mismatch.")
            tree_points.append(points)
        self.function_tree = cKDTree(np.vstack(tree_points))
        return None

    def _evaluate_composite(self, points, **kwargs):
        """Evaluate the boolean operation represented by this domain."""
        if self.function_tree is None:
            raise ValueError("Domain not built.")
        first, second = self._composite_operands
        first_values = first(points, **kwargs)
        second_values = second(points, **kwargs)
        if self._composite_operation == 'union':
            return (
                np.logical_and(first_values > 0, second_values > 0)
                * (np.abs(first_values) + np.abs(second_values))
                + (first_values < 0) * first_values
                + (second_values < 0) * second_values
            )
        if self._composite_operation == 'difference':
            return (
                np.logical_and(first_values < 0, second_values < 0)
                * (np.abs(first_values) + np.abs(second_values))
                + first_values
            )
        raise ValueError(f"Unsupported composite operation: {self._composite_operation}")

    def _combine(self, other, operation):
        """Create a domain representing a boolean operation on two domains."""
        if not isinstance(other, Domain):
            return NotImplemented
        if self.points is None or other.points is None:
            raise ValueError("Both domains must define point data before combination.")
        if self.points.ndim != 2 or other.points.ndim != 2:
            raise ValueError("Domain point data must be two-dimensional.")
        if self.points.shape[1] != other.points.shape[1]:
            raise ValueError("Cannot combine domains with different dimensions.")

        points = np.vstack((self.points, other.points))
        if self.normals is not None and other.normals is not None:
            normals = np.vstack((self.normals, other.normals))
            new_domain = Domain(points, normals)
        else:
            new_domain = Domain(points)
        new_domain._composite_operation = operation
        new_domain._composite_operands = (self, other)
        return new_domain

    def __sub__(self, other):
        """
        Subtract two domains. This is the set difference operation.

        """
        return self._combine(other, 'difference')

    def __add__(self, other):
        """
        Add two domains. This is the set union operation.
        """
        return self._combine(other, 'union')

    def evaluate_fast(self, points, k=1, normalize=True, tolerance=np.finfo(float).eps * 4, show=False):
        if getattr(self, '_composite_operation', None) is not None:
            return self._evaluate_composite(
                points, k=k, normalize=normalize, tolerance=tolerance, show=show
            )
        if self.function_tree is None:
            raise ValueError("Domain not built.")
        points, output_shape = _prepare_queries(points, self.d)
        if not len(points):
            return np.empty(output_shape)
        # A nearby patch center can lie on the opposite side of a thin wall.
        # Intersect with cavity exteriors and union with solids inside them.
        layers = self._layer_trees or [(self.function_tree, None)]
        values = np.empty(len(points), dtype=np.result_type(points, self.PTS, self.A))
        for batch in self._evaluation_batches(len(points)):
            result = values[batch]
            result[:] = self._evaluate_layer(points[batch], *layers[0], tolerance, show)
            for depth, (tree, ids) in enumerate(layers[1:], start=1):
                layer = self._evaluate_layer(points[batch], tree, ids, tolerance, show)
                combine = np.maximum if depth % 2 else np.minimum
                combine(result, layer, out=result)
        if np.isnan(values).any():
            raise ValueError("All values are NaN in rows {}".format(np.flatnonzero(np.isnan(values))))
        if normalize:
            values /= np.linalg.norm(np.ptp(self.points, axis=0))
        return np.tanh(values, out=values).reshape(output_shape)

    def _evaluation_batches(self, count, patches_per_point=1):
        """Target 512 KiB per (query, sample, coordinate) array."""
        batch_size = max(1, (512 * 1024) // (self.PTS[0].nbytes * patches_per_point))
        for start in range(0, count, batch_size):
            yield slice(start, start + batch_size)

    def _evaluate_layer(self, points, tree, ids, tolerance, show):
        """Evaluate the nearest patch, taking the maximum across ties."""
        distances, nearest = tree.query(points, k=2)
        dists, inds = distances[:, 0], nearest[:, 0]
        if show:
            print("Distances: ", dists)
        radii = dists + tolerance * dists
        tied = distances[:, 1] <= radii
        if not tied.any():
            return self._evaluate_patches(points, inds, ids, show)

        values = np.empty(len(points), dtype=np.result_type(points, self.PTS, self.A))
        if not tied.all():
            values[~tied] = self._evaluate_patches(points[~tied], inds[~tied], ids, show)
        # At a shell's center every patch can tie for the shortest distance.
        rows = np.flatnonzero(tied)
        for batch in self._evaluation_batches(len(rows), tree.n):
            idx = rows[batch]
            groups = tree.query_ball_point(points[idx], radii[idx])
            for i, group in zip(idx, groups):
                if not group:
                    # Roundoff can exclude the nearest patch at zero tolerance.
                    group.append(tree.query(points[i])[1])
            counts = np.fromiter(map(len, groups), dtype=np.intp)
            repeated = points[np.repeat(idx, counts)]
            candidates = self._evaluate_patches(repeated, np.concatenate(groups), ids, show)
            values[idx] = np.fmax.reduceat(candidates, np.cumsum(counts) - counts)
        return values

    def _evaluate_patches(self, points, inds, ids, show):
        """Evaluate one patch per point, mapping layer indices to domain indices."""
        if ids is not None:
            inds = ids[inds]
        if show:
            print("Points: ", points)
            print("Indices: ", inds)
        diff = points[:, None, :] - self.PTS[inds]
        diff_2 = np.nansum(np.square(diff), axis=-1)
        if show:
            print("Diff: ", diff)
            print("Diff^2: ", diff_2)
        # A Value
        value = np.nansum(self.A[inds] * np.power(diff_2, 3 / 2), axis=1)
        if show:
            print("A Value: ", value)
        # B Value
        projection = np.nansum(-self.B[inds] * diff, axis=-1)
        value += np.nansum(3 * projection * np.power(diff_2, 3 / 2 - 1), axis=1)
        if show:
            print("A + B Value: ", value)
        # C Value
        value += np.nansum(self.C[inds] * points, axis=-1)
        if show:
            print("A + B + C Value: ", value)
        # D Value
        value += self.D[inds]
        if show:
            print("A + B + C + D Value: ", value)
        return value

    def evaluate(self, points, k=1, normalize=True, tolerance=np.finfo(float).eps * 10, layer=None, show=False):
        """
        Evaluate the implicit function at a point or set of points.
        :param points:
        :param k:
        :param normalize
        :param tolerance:
        :return:
        """
        # Use the same layer composition for nested and reloaded domains.
        if not self.functions or self._layer_trees:
            return self.evaluate_fast(
                points, k=k, normalize=normalize, tolerance=tolerance, show=show
            )
        if self.function_tree is None:
            raise ValueError("Domain not built.")
        points, output_shape = _prepare_queries(points, self.d)
        values = np.zeros((points.shape[0], 1))
        dists, indices_first = self.function_tree.query(points, k=1)
        dists_first = dists.reshape(-1, 1)[:, -1].flatten()
        indices = self.function_tree.query_ball_point(points, dists_first + tolerance*dists_first)
        if normalize:
            normalize_scale = np.linalg.norm(np.max(self.points, axis=0) - np.min(self.points, axis=0))
        else:
            normalize_scale = 1
        if show:
            print("Points: ", points)
            print("Indices: ", indices)
            print("Distances: ", dists)
            print("First Indices: ", indices_first)
            print("First Distances: ", dists_first)
        if k > 1:
            extra_dists, extra_indices_first = self.function_tree.query(points, k=k)
            extra_dists = extra_dists.reshape(-1, k)[:, -1].flatten()
            extra_indices = self.function_tree.query_ball_point(points, extra_dists + tolerance)
        else:
            extra_indices_first = None
            extra_indices = None
        for i in range(len(indices)):
            tmp_value = []
            weights = []
            if len(indices[i]) == 0:
                indices[i].append(indices_first[i])
            for j in range(len(indices[i])):
                if not show:
                    func = self.functions[indices[i][j]](points[i, :])
                else:
                    func = self.functions[indices[i][j]](points[i, :], show=True)
                tmp_value.append(func.flatten()[0])
            tmp_value = np.array(tmp_value)
            if show:
                print("Values: ", tmp_value)
            sign = np.sign(np.max(tmp_value))
            tmp_value_sign = np.argwhere(np.sign(tmp_value) == sign).flatten()
            #tmp_sum = np.sum(tmp_value[tmp_value_sign])
            bools = np.isclose(tmp_value, 0)
            weights = np.ones(tmp_value.shape[0])
            weights[bools] = np.inf
            weights[~bools] = 1 / np.abs(tmp_value[~bools])
            #if np.any(np.isclose(tmp_value, 0)):
            #    weights.append(np.inf)
            #else:
            #    weights.append(1 / np.min(abs(tmp_sum)))
            #tmp_value = [tmp_sum]
            #weights = [weights]
            #if k > 1:
            #    if len(extra_indices[i]) == 0:
            #        extra_indices[i].extend(extra_indices_first[i, :].tolist())
            #    for j in range(len(indices[i]), len(extra_indices[i])):
            #        func = self.functions[extra_indices[i][j]](points[i, :])
            #        if np.isclose(func.flatten()[0], 0):
            #            weights.append(np.inf)
            #            tmp_value.append(tmp_sum)
            #        else:
            #            weights.append(1 / abs(func.flatten()[0]))
            #            tmp_value.append(func.flatten()[0])
            #tmp_value = np.array(tmp_value)
            #weights = np.array(weights)
            signs = np.sign(tmp_value)
            idx = np.argwhere(signs == sign).flatten()
            if np.any(np.isinf(weights)):
                if sign > 0:
                    jdx = np.argmax(tmp_value[idx]).flatten()
                else:
                    jdx = np.argwhere(np.isinf(weights[idx])).flatten()
                values[i] = np.tanh(sign*np.sqrt(np.sum(np.square(tmp_value[idx][jdx])))/normalize_scale)
            else:
                if sign > 0:
                    jdx = np.argmax(tmp_value[idx]).flatten()
                else:
                    jdx = np.argmin(abs(tmp_value[idx])).flatten()
                #partition = weights[idx] / np.sum(weights[idx])
                value = np.tanh(sign*np.sqrt(np.sum(np.square(tmp_value[idx][jdx])))/normalize_scale)
                values[i] = value
        return values.reshape(output_shape)

    def within(self, points, level=0, **kwargs):
        """
        Determine if a point or set of points is within the domain.

        """
        level = kwargs.pop('layer', 0.0)
        values = self.__call__(points, **kwargs)
        return values <= level

    def _check_mesh_dimension(self):
        if self.points is None or self.d not in (2, 3):
            raise ValueError("Boundary extraction and meshing require a 2D or 3D domain.")

    def get_boundary(self, resolution=25, *, padding=None, spacing=None, **kwargs):
        """Extract the largest 2D curve or all closed 3D surfaces.

        In 3D, padding defaults to 10% of each axis span on each side.
        Pass a physical spacing (scalar or one per axis) to override resolution.
        The returned 3D grid stores the field in ``pv.ImageData`` under ``point_data["values"]``.
        """
        self._check_mesh_dimension()
        if self.d == 2 and (padding is not None or spacing is not None):
            raise ValueError("padding and spacing are only supported for 3D domains.")
        boundary, self.grid = contour(self, self.points, resolution, buffer=padding, spacing=spacing)
        if self.original_boundary is not None:
            boundary = self.original_boundary
            if not boundary.is_all_triangles:
                boundary = boundary.triangulate()
        if self.d == 2:
            self._set_boundary_mesh(boundary.connectivity(extraction_mode='largest'))
        else:
            self._set_boundary_mesh(closed_surfaces(boundary))
        return self.boundary, self.grid

    def _set_boundary_mesh(self, boundary):
        self.boundary = boundary.copy(deep=True)
        self.boundary = self.boundary.compute_cell_sizes()
        if self.points.shape[1] == 2:
            self.boundary.cell_data['Normalized_Length'] = (self.boundary.cell_data['Length'] /
                                                            sum(self.boundary.cell_data['Length']))
            self.boundary_nodes = self.boundary.points.astype(np.float64)
            self.boundary_vertices = self.boundary.lines.reshape(-1, 3)[:, 1:].astype(np.int64)
        elif self.points.shape[1] == 3:
            self.boundary.cell_data['Normalized_Area'] = (self.boundary.cell_data['Area'] /
                                                          sum(self.boundary.cell_data['Area']))
            self.boundary_nodes = self.boundary.points.astype(np.float64)
            self.boundary_vertices = self.boundary.faces.reshape(-1, 4)[:, 1:].astype(np.int64)
        else:
            raise ValueError("Only 2D and 3D domains are supported.")

    def get_interior(self, verbose=False, **kwargs):
        """
        Tetrahedralize the implicit function describing the domain

        Parameters
        ----------
        verbose : bool
            A flag to indicate if mesh fixing should be verbose.
        kwargs : dict
            A dictionary of keyword arguments to be passed to TetGen. In 3D,
            this also accepts tetrahedralize() retry controls such as
            remesh_on_failure, remesh_subdivisions, remesh_clusters, and
            remesh_clean_tolerance.

        Returns
        -------
        mesh : PyMesh mesh object
            The tetrahedralized mesh.
        """
        self._check_mesh_dimension()
        if self.boundary is None:
            raise ValueError("Boundary not defined. Call get_boundary() method first.")
        if self.points.shape[1] == 2:
            _mesh, nodes, vertices = triangulate(self.boundary, verbose=verbose, **kwargs)
            _mesh = _mesh.compute_cell_sizes()
            _mesh.cell_data['Normalized_Area'] = (_mesh.cell_data['Area'] / sum(_mesh.cell_data['Area']))
            self.all_mesh_cells = np.arange(_mesh.n_cells, dtype=np.int64)
            self.cumulative_probability = np.cumsum(_mesh.cell_data['Normalized_Area'])
            self.characteristic_length = _mesh.area**(1/self.points.shape[1])
            self.area = _mesh.area
            self.volume = 0.0
        else:
            tetgen_options = dict(kwargs)
            tetgen_options["return_surface"] = True
            tetgen_options["detect_cavities"] = True
            _mesh, nodes, vertices, selected_surface = tetrahedralize(
                self.boundary,
                order=1,
                nobisect=True,
                verbose=verbose,
                **tetgen_options,
            )
            _mesh = _mesh.compute_cell_sizes()
            _mesh.cell_data['Normalized_Volume'] = (_mesh.cell_data['Volume'] / sum(_mesh.cell_data['Volume']))
            self.all_mesh_cells = np.arange(_mesh.n_cells, dtype=np.int64)
            self.cumulative_probability = np.cumsum(_mesh.cell_data['Normalized_Volume'])
            self.characteristic_length = _mesh.volume**(1/self.points.shape[1])
            self.area = _mesh.area
            self.volume = _mesh.volume
        self.mesh_tree = cKDTree(_mesh.cell_centers().points[:, :self.points.shape[1]], leafsize=4)
        self.mesh_tree_2 = BallTree(_mesh.cell_centers().points[:, :self.points.shape[1]])
        self.mesh = _mesh
        self.mesh_nodes = nodes.astype(np.float64)
        self.mesh_vertices = vertices.astype(np.int64)
        if self.points.shape[1] == 2:
            delaunay = pv.PolyData()
            tmp_points = np.zeros((self.points.shape[0], 3))
            tmp_points[:, :2] = self.points
            delaunay.points = tmp_points
            delaunay = delaunay.delaunay_2d(offset=2*np.linalg.norm(np.max(self.points, axis=0) -
                                                                    np.min(self.points, axis=0)))
            self.convexity = self.mesh.area / delaunay.area
        else:
            self.convexity = self.volume / ConvexHull(self.points).volume
            self._set_boundary_mesh(selected_surface)
        return _mesh

    def get_interior_points(self, n, tree=None, volume_threshold=None,
                            threshold=None, method=None, implicit_range=(-1.0, 0.0), **kwargs):
        """
        Pick n points randomly from the domain.
        """
        use_random_int = kwargs.get('use_random_int', False)
        convex = kwargs.get('convex', False)
        #print(f"method={method}, implicit_range={implicit_range}")
        #if method is None:
        #    print("method not specified")
        #if self.mesh is None:
        #    print("mesh not defined")
        if self.mesh is None or method == 'implicit_only':
            min_dims = np.min(self.points, axis=0)
            max_dims = np.max(self.points, axis=0)
            points = np.ones((n, self.points.shape[1]), dtype=np.float64)*np.nan
            remaining_points = n
            while remaining_points > 0:
                tmp_points = ((self.random_generator.random((n, self.points.shape[1]))-0.5) *
                              (max_dims - min_dims).reshape(1, -1) + (max_dims + min_dims).reshape(1, -1)/2)
                values = self.__call__(tmp_points[:, :self.points.shape[1]]).flatten()
                tmp_points = tmp_points[values < implicit_range[1], :]
                values = values[values < implicit_range[1]]
                tmp_points = tmp_points[values > implicit_range[0], :]
                added_points = min(remaining_points, tmp_points.shape[0])
                points[n - remaining_points:n - remaining_points + added_points, :] = tmp_points[:added_points,
                                                                                                 :self.points.shape[1]]
                remaining_points -= added_points
            cells = np.ones((n,), dtype=np.int64)*-1
        elif method == 'preallocate':
            # random tree structure for selecting points
            if isinstance(self.random_points,type(None)) or self.random_points.shape[0] < 2*n:
                pts, _ = self.get_interior_points(10*n)
                self.random_points = pts
            points = np.ones((n, self.points.shape[1]), dtype=np.float64) * np.nan
            remaining_points = n
            while remaining_points > 0:
                pt_dists, pt_ids = tree.query(self.random_points)
                if not isinstance(threshold, type(None)) and not isinstance(volume_threshold, type(None)):
                    mask = np.logical_and(pt_dists > threshold, pt_dists < volume_threshold)
                else:
                    mask = pt_dists > 0.0
                tmp_points = self.random_points[mask.flatten(),:]
                added_points = min(remaining_points, tmp_points.shape[0])
                points[n - remaining_points:n - remaining_points + added_points, :] = tmp_points[:added_points, :]
                remaining_points -= added_points
                if remaining_points > 0:
                    pts, _ = self.get_interior_points(10 * n)
                    self.random_points = pts
            cells = np.ones((n,), dtype=np.int64) * -1
        else:
            #print("default")
            #print(f"n: {n}, self.points.shape[1]: {self.points.shape[1]}")
            replace = kwargs.get('replace', True)
            points = np.ones((n, 3), dtype=np.float64) * np.nan
            remaining_points = n
            ball_point = 0
            set_calc = 0
            choice_calc = 0
            domain_calc = 0
            while remaining_points > 0:
                if self.points.shape[1] == 3:
                    #if isinstance(tree, KDTreeManager) and isinstance(threshold, float) and not convex:
                    #print(f"threshold: {threshold}; threshold_volume: {volume_threshold}")
                    if isinstance(threshold, float) and not convex:
                        #print("inside loop")
                        #cells_outer = []
                        start = perf_counter()
                        #cells_0 = tree.query_ball_tree(self.mesh_tree, volume_threshold, eps=volume_threshold/100)
                        #start = perf_counter()
                        if volume_threshold is None:
                            cells_outer = np.arange(self.mesh.n_cells, dtype=np.int64)
                        else:
                            #cells_0 = self.mesh_tree_2.query_radius(tree.active_tree.data, volume_threshold)
                            cells_0 = self.mesh_tree_2.query_radius(tree, volume_threshold)
                            cells_outer = np.unique(np.concatenate(cells_0))
                        #_ = [cells_outer.extend(cell) for cell in cells_0]
                        #cells_1 = tree.query_ball_tree(self.mesh_tree, threshold, eps=threshold/100)
                        #cells_1 = self.mesh_tree_2.query_radius(tree.active_tree.data, threshold)
                        cells_1 = self.mesh_tree_2.query_radius(tree, threshold)
                        #cells_inner = []
                        #_ = [cells_inner.extend(cell) for cell in cells_1]
                        cells_inner = np.unique(np.concatenate(cells_1))
                        #end = perf_counter()
                        #ball_point += end - start
                        #start = perf_counter()
                        #cells = np.array(list(cells_outer - cells_inner))
                        #_, idx = self.mesh_tree.query_ball_point(tree.active_tree.data, k=min(100, self.mesh.n_cells))
                        #cells = np.unique(idx[:, 50:].flatten())
                        cells = np.setdiff1d(cells_outer, cells_inner)
                        #if len(cells) == 0:
                        #    print("No cells found")
                        #else:
                        #    #print(cells)
                        #    pass
                        #plotter = pv.Plotter()
                        #plotter.add_mesh(self.boundary, show_edges=False, opacity=0.2)
                        #plotter.add_mesh(self.mesh.extract_cells(cells), color='blue', opacity=0.6)
                        #plotter.show()
                        end = perf_counter()
                        set_calc += end - start
                        start = perf_counter()
                        if len(cells) == 0:
                            if not use_random_int:
                                #cells = self.random_generator.choice(list(range(self.mesh.n_cells)), n,
                                #                                     p=self.mesh.cell_data['probability'],
                                #                                     replace=replace)
                                cells = np.array(random.choices(self.all_mesh_cells,
                                                       cum_weights=self.cumulative_probability,k=n))
                            else:
                                cells = self.random_generator.integers(0, self.mesh.n_cells, n)
                        else:
                            if not use_random_int:
                                #cells = self.random_generator.choice(cells, n,
                                #                                     p=(self.mesh.cell_data['probability'][cells] /
                                #                                        np.sum(self.mesh.cell_data['probability'][cells])),
                                #                                     replace=replace)
                                cumulative_probability = np.cumsum(self.mesh.cell_data['Normalized_Volume'][cells])
                                cells = np.array(random.choices(cells.tolist(),
                                                                cum_weights=cumulative_probability, k=n))
                            else:
                                cells = self.random_generator.choice(cells, n, replace=True)
                        end = perf_counter()
                        choice_calc += end - start
                    else:
                        start = perf_counter()
                        if not use_random_int:
                            #cells = self.random_generator.choice(list(range(self.mesh.n_cells)), n,
                            #                                     p=self.mesh.cell_data['probability'],
                            #                                     replace=replace)
                            cells = np.array(random.choices(self.all_mesh_cells,
                                                            cum_weights=self.cumulative_probability, k=n))
                        else:
                            cells = self.random_generator.integers(0, self.mesh.n_cells, n)
                        end = perf_counter()
                        choice_calc += end - start
                        #if use_random_int:
                        #    print("Time from random int: ", end - start)
                    start = perf_counter()
                    rdx = self.random_generator.random((n, 4, 1))
                    simplices = self.mesh_nodes[self.mesh_vertices[cells, :], :]
                    tmp_points = pick_from_tetrahedron(simplices, rdx)
                    assert len(tmp_points) == n, "Length of points not equal to n!"
                    if implicit_range[1] == 0 and implicit_range[0] == -1:
                        pass
                    else:
                        values = self.__call__(tmp_points).flatten()
                        tmp_points = tmp_points[values <= implicit_range[1], :]
                        values = values[values <= implicit_range[1]]
                        tmp_points = tmp_points[values >= implicit_range[0], :]
                    added_points = min(remaining_points, tmp_points.shape[0])
                    points[n - remaining_points:n - remaining_points + added_points, :] = tmp_points[:added_points, :]
                    remaining_points -= added_points
                    end = perf_counter()
                    domain_calc += end - start
                elif self.points.shape[1] == 2:
                    cells = self.random_generator.choice(list(range(self.mesh.n_cells)), n,
                                                         p=self.mesh.cell_data['Normalized_Area'],
                                                         replace=replace)
                    rdx = self.random_generator.random((n, 3, 1))
                    simplices = self.mesh_nodes[self.mesh_vertices[cells, :], :]
                    tmp_points = pick_from_triangle(simplices, rdx)
                    values = self.__call__(tmp_points[:, :2]).flatten()
                    tmp_points = tmp_points[values <= implicit_range[1], :]
                    tmp_points = tmp_points[values >= implicit_range[0], :]
                    added_points = min(remaining_points, tmp_points.shape[0])
                    points[n - remaining_points:n - remaining_points + added_points, :] = tmp_points[:added_points, :2]
                    remaining_points -= added_points
            #if tree is not None and tree.active_tree.data.shape[0] <= 3 and not convex:
            #    mesh_cells = np.setdiff1d(cells_outer, cells_inner)
            #    if mesh_cells.shape[0] > 0:
            #        plotter = pv.Plotter()
            #        plotter.add_mesh(self.mesh, color='white', opacity=0.25)
            #        plotter.add_mesh(self.mesh.extract_cells(mesh_cells), color='red', opacity=0.5)
            #        plotter.add_points(points, color='blue', point_size=5)
            #        if isinstance(tree.active_tree, cKDTree) and isinstance(threshold, float):
            #            plotter.add_points(tree.active_tree.data, color='green', point_size=10)
            #        plotter.show()
            #if ball_point > 0.01:
            #    print(f'Ball Point took {ball_point} seconds')
            #if set_calc > 0.01:
            #    print(f'Set Calculation took {set_calc} seconds')
            #if choice_calc > 0.01:
            #    print(f'Choice Calculation took {choice_calc} seconds')
            #if domain_calc > 0.01:
            #    print(f'Domain Calculation took {domain_calc} seconds')
        return points, cells

    def get_boundary_points(self, n, method=None, **kwargs):
        """
        Pick n points randomly from the boundary of the domain.
        """
        if self.mesh is None or method == 'implicit_only':
            raise NotImplementedError("Implicit only not implemented.")
        else:
            replace = kwargs.get('replace', True)
            points = np.ones((n, self.points.shape[1]), dtype=np.float64) * np.nan
            remaining_points = n
            while remaining_points > 0:
                if self.points.shape[1] == 3:
                    cells = self.random_generator.choice(list(range(self.boundary.n_cells)), n,
                                                         p=self.boundary.cell_data['Normalized_Area'],
                                                         replace=replace)
                    rdx = self.random_generator.random((n, 3, 1))
                    simplices = self.boundary_nodes[self.boundary_vertices[cells, :], :]
                    tmp_points = pick_from_triangle(simplices, rdx)
                    added_points = min(remaining_points, tmp_points.shape[0])
                    points[n - remaining_points:n - remaining_points + added_points, :] = tmp_points[:added_points, :]
                    remaining_points -= added_points
                elif self.points.shape[1] == 2:
                    cells = self.random_generator.choice(list(range(self.boundary.n_cells)), n,
                                                         p=self.boundary.cell_data['Normalized_Length'],
                                                         replace=replace)
                    rdx = self.random_generator.random((n, 2, 1))
                    simplices = self.boundary_nodes[self.boundary_vertices[cells, :], :]
                    tmp_points = pick_from_line(simplices, rdx)
                    added_points = min(remaining_points, tmp_points.shape[0])
                    points[n - remaining_points:n - remaining_points + added_points, :] = tmp_points[:added_points, :2]
                    remaining_points -= added_points
        return points

    def get_exterior_points(self, n, method=None, implicit_range=(0.0, 1.0), **kwargs):
        raise NotImplementedError("Not implemented.")
