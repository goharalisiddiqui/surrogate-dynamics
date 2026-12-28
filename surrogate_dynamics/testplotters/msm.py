from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from collective_encoder.utils import compute_mfpt_matrix
from matplotlib import cm
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.neighbors import KernelDensity

from surrogate_dynamics.testplotters.simple import TimeseriesSimplePlotter
from surrogate_dynamics.utils import (
    periodic_average,
    periodic_distance,
    periodic_norm_distance,
)

ALA2_MINIMA_POSITIONS = np.array([
    [-1.3144, -0.3401],
    [-1.2843, 2.6713],
    [-2.6904, 2.7835],
    [-1.4946, -3.0109],
    [-2.6308, -2.9918],
    [3.0341, 2.7583],
    [1.2012, 0.0580],
    [3.0745, -3.0108],
    [3.0320, -0.6649],
    [1.0283, -2.7108],
    [1.2054, 2.9642],
    [3.0375, -1.9775],
])


class MSMPlotter(TimeseriesSimplePlotter):
    """
    Test plotter that estimates a 2-D Free Energy Surface (FES) via Gaussian Kernel
    Density Estimation (KDE), identifies metastable local minima via multi-start
    BFGS optimization, optionally matches discovered minima against reference
    positions via the Hungarian algorithm, and constructs a Markov State Model (MSM)
    with transition counts, transition probability matrix, and Mean First Passage
    Time (MFPT) matrix.

    Inherits from :class:`~surrogate_dynamics.testplotters.simple.TimeseriesSimplePlotter`
    to support decoding latent trajectory predictions via ``embedding_model`` as well
    as cosine/sine angle resolution.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary supporting all :class:`TimeseriesSimplePlotter`
        keys plus:
        - ``x`` (str, optional): Name of the first 2-D coordinate in selections.
        - ``y`` (str, optional): Name of the second 2-D coordinate in selections.
        - ``msm_plots`` (list of dict, optional): List of plot specifications, each
          with keys ``{"name": str, "x": str, "y": str}``, allowing FES and MSM
          evaluation on multiple coordinate pairs (e.g., predicted and ground-truth).
        - ``periodic`` (bool, default True): Whether coordinates are periodic in
          ``[-pi, pi]``.
        - ``kbt`` (float, default 0.415): Thermal energy factor $k_B T$ in kJ/mol.
        - ``kde_sigma`` (float, default 0.2): Gaussian KDE bandwidth.
        - ``kde_bin_x`` (int, default 200): Number of grid points along X for FES.
        - ``kde_bin_y`` (int, default 200): Number of grid points along Y for FES.
        - ``n_BFGS_runs`` (int, default 100): Number of random-restart BFGS runs
          used to locate local minima on the FES.
        - ``minima_tolerance`` (float, default 0.1): Distance tolerance (in radians
          when periodic) for deduplicating and matching minima.
        - ``lag`` (int, default 1): Lag time (in trajectory steps) for MSM transition
          matrix and MFPT estimation.
        - ``reference_minima`` (str or list or numpy.ndarray or None, default "ALA2"):
          Reference minima positions for recall evaluation (``"ALA2"`` uses the
          12 reference Alanine Dipeptide minima, a custom ``(M, 2)`` array/list, or
          ``None`` to skip reference matching).
        - ``n_minima_compare`` (int, default 3): Number of top reference minima to
          compare against when ``reference_minima`` is provided.
    kwargs : dict
        Additional keyword arguments forwarded to :class:`TimeseriesSimplePlotter`.
    """

    _IDENTIFIER = "MSM"
    _OPTIONAL_ARGS = TimeseriesSimplePlotter._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "x": None,
        "y": None,
        "msm_plots": None,
        "periodic": True,
        "kbt": 0.415,
        "kde_sigma": 0.2,
        "kde_bin_x": 200,
        "kde_bin_y": 200,
        "n_BFGS_runs": 100,
        "minima_tolerance": 0.1,
        "lag": 1,
        "reference_minima": "ALA2",
        "n_minima_compare": 3,
        "random_seed": None,
    })

    def __init__(self, args: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """
        Initialize ``MSMPlotter`` and resolve reference minima coordinates.

        Parameters
        ----------
        args : dict, optional
            Plotter configuration dictionary.
        **kwargs
            Runtime keyword arguments forwarded to :class:`TimeseriesSimplePlotter`.
        """
        super().__init__(args=args, **kwargs)
        self.ref_minima_array = self._resolve_reference_minima(self.reference_minima)
        if (
            self.ref_minima_array is not None
            and self.n_minima_compare > len(self.ref_minima_array)
        ):
            self.log_warn(
                f"n_minima_compare ({self.n_minima_compare}) is greater than the "
                f"number of reference minima ({len(self.ref_minima_array)}). "
                f"Setting n_minima_compare to {len(self.ref_minima_array)}."
            )
            self.n_minima_compare = len(self.ref_minima_array)

    def _resolve_reference_minima(
        self, ref: Union[str, List[List[float]], np.ndarray, None]
    ) -> Optional[np.ndarray]:
        """
        Resolve ``reference_minima`` into a 2-D NumPy array of shape ``(M, 2)`` or ``None``.

        Parameters
        ----------
        ref : str or list or numpy.ndarray or None
            Reference minima specification.

        Returns
        -------
        numpy.ndarray or None
            Array of shape ``(M, 2)`` or ``None``.
        """
        if ref is None:
            return None
        if isinstance(ref, str):
            if ref.upper() == "ALA2":
                return ALA2_MINIMA_POSITIONS.copy()
            self.raise_error(
                f"Unknown reference_minima preset '{ref}'. Supported preset is 'ALA2', "
                "a 2-D list/array of coordinates, or None."
            )
        arr = np.asarray(ref, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            self.raise_error(
                f"reference_minima must have shape (M, 2), got {arr.shape}."
            )
        return arr

    def _build_kde(self, x: np.ndarray, y: np.ndarray) -> KernelDensity:
        """
        Fit a 2-D Gaussian Kernel Density Estimator on ``(x, y)`` samples.

        When ``self.periodic`` is ``True``, wraps coordinates into ``[-pi, pi)``
        and tiles them across the 3x3 periodic image neighborhood so density and
        gradients are continuous across the ``-pi / +pi`` branch cuts.

        Parameters
        ----------
        x : numpy.ndarray
            1-D array of first coordinate values.
        y : numpy.ndarray
            1-D array of second coordinate values.

        Returns
        -------
        sklearn.neighbors.KernelDensity
            Fitted 2-D Gaussian KDE instance.
        """
        coords = np.stack([x.reshape(-1), y.reshape(-1)], axis=-1)
        if self.periodic:
            two_pi = 2.0 * np.pi
            coords = ((coords + np.pi) % two_pi) - np.pi
            shifts = [
                np.array([dx, dy], dtype=np.float64)
                for dx in (-two_pi, 0.0, two_pi)
                for dy in (-two_pi, 0.0, two_pi)
            ]
            tiled = np.concatenate([coords + s for s in shifts], axis=0)
            return KernelDensity(kernel="gaussian", bandwidth=float(self.kde_sigma)).fit(
                tiled
            )
        return KernelDensity(kernel="gaussian", bandwidth=float(self.kde_sigma)).fit(
            coords
        )

    def _plot_kde(
        self,
        kde: KernelDensity,
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        xlabel: str = r"$\Phi$",
        ylabel: str = r"$\Psi$",
    ) -> Tuple[plt.Figure, plt.Axes, np.ndarray]:
        """
        Evaluate the 2-D Free Energy Surface on a grid and generate a contour plot.

        Parameters
        ----------
        kde : sklearn.neighbors.KernelDensity
            Fitted 2-D KDE model.
        x_vals : numpy.ndarray
            Observed X coordinates (used to determine grid bounds when non-periodic).
        y_vals : numpy.ndarray
            Observed Y coordinates (used to determine grid bounds when non-periodic).
        xlabel : str, optional
            X-axis label.
        ylabel : str, optional
            Y-axis label.

        Returns
        -------
        tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes, numpy.ndarray)
            Generated figure, axes, and 2-D FES grid array.
        """
        if self.periodic:
            x_min, x_max = -np.pi, np.pi
            y_min, y_max = -np.pi, np.pi
        else:
            x_min, x_max = float(np.min(x_vals)), float(np.max(x_vals))
            y_min, y_max = float(np.min(y_vals)), float(np.max(y_vals))

        xg = np.linspace(x_min, x_max, int(self.kde_bin_x))
        yg = np.linspace(y_min, y_max, int(self.kde_bin_y))
        x_grid, y_grid = np.meshgrid(xg, yg)

        grid_pts = np.vstack([x_grid.ravel(), y_grid.ravel()]).T
        fes = float(self.kbt) * -kde.score_samples(grid_pts).reshape(x_grid.shape)
        fes -= fes.min()

        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        cf = ax.contourf(x_grid, y_grid, fes, levels=30, cmap=cm.viridis)
        fig.colorbar(cf, ax=ax, label="Free Energy (kJ/mol)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
        if self.periodic:
            ticks = [-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi]
            tick_labels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
            ax.set_xticks(ticks)
            ax.set_xticklabels(tick_labels)
            ax.set_yticks(ticks)
            ax.set_yticklabels(tick_labels)
        plt.tight_layout()
        return fig, ax, fes

    def _find_kde_minima(
        self,
        kde: KernelDensity,
        bounds: Tuple[Tuple[float, float], Tuple[float, float]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Identify local minima of the negative log-density via multi-start BFGS.

        Parameters
        ----------
        kde : sklearn.neighbors.KernelDensity
            Fitted 2-D KDE model.
        bounds : tuple of ((float, float), (float, float))
            Sampling range ``((x_min, x_max), (y_min, y_max))`` for initial guesses.

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray)
            - ``min_points``: Deduplicated minima coordinates of shape ``(K, 2)``,
              sorted from lowest to highest objective value.
            - ``min_vals``: Objective values ``-log P(x)`` at each minimum.
        """
        def objective(pt: np.ndarray) -> float:
            if self.periodic:
                pt = ((pt + np.pi) % (2.0 * np.pi)) - np.pi
            return float(-kde.score_samples(pt.reshape(1, -1))[0])

        (x_min, x_max), (y_min, y_max) = bounds
        rng = np.random.default_rng(self.random_seed)
        raw_points: List[np.ndarray] = []
        for _ in range(int(self.n_BFGS_runs)):
            x0 = np.array([
                rng.uniform(x_min, x_max),
                rng.uniform(y_min, y_max),
            ])
            res = minimize(objective, x0, method="BFGS")
            if res.success:
                pt = res.x
                if self.periodic:
                    pt = ((pt + np.pi) % (2.0 * np.pi)) - np.pi
                raw_points.append(pt)

        if not raw_points:
            return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)

        clusters: List[List[np.ndarray]] = []
        tol = float(self.minima_tolerance)
        for p in raw_points:
            matched_cluster = False
            for cluster in clusters:
                if any(
                    (
                        periodic_norm_distance(np.asarray(p), np.asarray(r))
                        if self.periodic
                        else float(np.linalg.norm(np.asarray(p) - np.asarray(r)))
                    )
                    <= tol
                    for r in cluster
                ):
                    cluster.append(p)
                    matched_cluster = True
                    break
            if not matched_cluster:
                clusters.append([p])

        if self.periodic:
            min_points = np.array([periodic_average(c) for c in clusters])
        else:
            min_points = np.array([np.mean(c, axis=0) for c in clusters])

        min_vals = np.array([objective(p) for p in min_points])
        order = np.argsort(min_vals)
        return min_points[order], min_vals[order]

    def _match_reference_minima(
        self, minima_model: np.ndarray, minima_ref: np.ndarray
    ) -> Tuple[np.ndarray, List[float], np.ndarray]:
        """
        Match discovered model minima to reference minima via the Hungarian algorithm.

        Parameters
        ----------
        minima_model : numpy.ndarray
            Model-discovered minima of shape ``(N, 2)``.
        minima_ref : numpy.ndarray
            Reference minima of shape ``(M, 2)``.

        Returns
        -------
        tuple of (numpy.ndarray, list of float, numpy.ndarray)
            - ``matched_minima``: Model minima within ``self.minima_tolerance`` of
              their assigned reference minimum.
            - ``correct_dists``: Distances for matched pairs within tolerance.
            - ``all_dists``: Assigned pairwise distances for all Hungarian matches.
        """
        n_model = len(minima_model)
        n_ref = len(minima_ref)
        if n_model == 0 or n_ref == 0:
            return np.empty((0, 2)), [], np.empty((0,))

        cost_matrix = np.zeros((n_model, n_ref), dtype=np.float64)
        for i in range(n_model):
            for j in range(n_ref):
                if self.periodic:
                    cost_matrix[i, j] = periodic_norm_distance(
                        minima_model[i], minima_ref[j], period=2.0 * np.pi
                    )
                else:
                    cost_matrix[i, j] = float(
                        np.linalg.norm(minima_model[i] - minima_ref[j])
                    )

        model_indices, ref_indices = linear_sum_assignment(cost_matrix)
        matched_minima: List[np.ndarray] = []
        correct_dists: List[float] = []
        dists: List[float] = []
        tol = float(self.minima_tolerance)
        for m_idx, r_idx in zip(model_indices, ref_indices):
            dist = float(cost_matrix[m_idx, r_idx])
            dists.append(dist)
            if dist <= tol:
                matched_minima.append(minima_model[m_idx])
                correct_dists.append(dist)

        matched_arr = (
            np.array(matched_minima, dtype=np.float64)
            if matched_minima
            else np.empty((0, 2), dtype=np.float64)
        )
        return matched_arr, correct_dists, np.array(dists, dtype=np.float64)

    def _resolve_msm_plot_specs(self) -> List[Dict[str, str]]:
        """
        Determine the list of 2-D coordinate pairs ``[{"name": ..., "x": ..., "y": ...}]``
        on which to run FES and MSM analysis.

        Returns
        -------
        list of dict
            Plot specification dictionaries.
        """
        if self.msm_plots:
            return list(self.msm_plots)
        if self.x is not None and self.y is not None:
            return [{"name": f"{self.x}_{self.y}", "x": self.x, "y": self.y}]
        if self.plots_2dscatter_cb:
            return [
                {
                    "name": spec.get("name", f"{spec['x']}_{spec['y']}"),
                    "x": spec["x"],
                    "y": spec["y"],
                }
                for spec in self.plots_2dscatter_cb
                if "x" in spec and "y" in spec
            ]
        keys = list(getattr(self, "vals", {}).keys())
        if len(keys) >= 2:
            return [{"name": f"{keys[0]}_{keys[1]}", "x": keys[0], "y": keys[1]}]
        return []

    @staticmethod
    def _compute_mfpt_from_counts(
        transition_counts: np.ndarray, lag: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute row-normalized transition probability matrix and exact MFPT
        matrix (in real trajectory frame units, scaled by ``lag``) from
        ``transition_counts``.

        Uses exact graph reachability so states in reducible chains, absorbing
        traps, or unvisited states that cannot hit target state ``j`` almost
        surely receive ``np.inf`` instead of spurious finite or negative values.

        Parameters
        ----------
        transition_counts : numpy.ndarray
            2-D count matrix of shape ``(K, K)``.
        lag : int
            Positive lag time in trajectory frames.

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray)
            ``(transition_matrix, mfpt_matrix)``.
        """
        lag_time = int(lag)
        if lag_time <= 0:
            raise ValueError(f"'lag' must be a positive integer, got {lag}.")

        counts = np.asarray(transition_counts, dtype=np.float64)
        n_states = counts.shape[0]
        raw_row_sums = counts.sum(axis=1)
        safe_sums = np.where(raw_row_sums > 0.0, raw_row_sums, 1.0)
        transition_matrix = counts / safe_sums[:, np.newaxis]

        mfpt_matrix = np.full((n_states, n_states), np.inf, dtype=np.float64)
        np.fill_diagonal(mfpt_matrix, 0.0)

        # Build reverse adjacency list for positive-probability transitions
        rev_adj: List[List[int]] = [[] for _ in range(n_states)]
        for u in range(n_states):
            if raw_row_sums[u] <= 0.0:
                continue
            for v in range(n_states):
                if transition_matrix[u, v] > 0.0:
                    rev_adj[v].append(u)

        for j in range(n_states):
            # States that can reach j via a positive-probability path
            can_reach_j = {j}
            stack = [j]
            while stack:
                curr = stack.pop()
                for prev in rev_adj[curr]:
                    if prev not in can_reach_j:
                        can_reach_j.add(prev)
                        stack.append(prev)

            # States that cannot reach j (disconnected components, traps, dead-ends)
            bad = {u for u in range(n_states) if u not in can_reach_j}
            # Any state u != j that can reach a bad state without first hitting j
            # has positive probability of never hitting j -> MFPT = inf.
            can_reach_bad = set(bad)
            stack = list(bad)
            while stack:
                curr = stack.pop()
                for prev in rev_adj[curr]:
                    if prev != j and prev not in can_reach_bad:
                        can_reach_bad.add(prev)
                        stack.append(prev)

            good = [u for u in range(n_states) if u != j and u not in can_reach_bad]
            if not good:
                continue

            sub_p = transition_matrix[np.ix_(good, good)]
            a_mat = np.eye(len(good), dtype=np.float64) - sub_p
            rhs = np.full(len(good), float(lag_time), dtype=np.float64)
            try:
                tau = np.linalg.solve(a_mat, rhs)
            except np.linalg.LinAlgError:
                continue
            for idx_g, state_u in enumerate(good):
                val = float(tau[idx_g])
                if np.isfinite(val) and val >= 0.0:
                    mfpt_matrix[state_u, j] = val

        np.fill_diagonal(mfpt_matrix, 0.0)
        return transition_matrix, mfpt_matrix

    def _compute_msm_matrices(
        self, traj_2d: np.ndarray, msm_centers: np.ndarray, lag: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute transition counts, transition probability matrix, and MFPT matrix
        (in real frame units, scaled by ``lag``).

        Supports both single 2-D trajectories ``(T, 2)`` and batches of
        independent 3-D trajectory chunks ``(N, T, 2)`` without bridging across
        chunk boundaries or compacting away NaN frames. Uses periodic
        minimum-image Voronoi assignment when ``self.periodic`` is ``True``.

        Parameters
        ----------
        traj_2d : numpy.ndarray
            2-D trajectory ``(T, 2)`` or 3-D trajectory batch ``(N, T, 2)``.
        msm_centers : numpy.ndarray
            State center coordinates of shape ``(K, 2)``.
        lag : int
            Positive lag time in frames.

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
            ``(transition_counts, transition_matrix, mfpt_matrix)``.
        """
        lag_time = int(lag)
        if lag_time <= 0:
            self.raise_error(f"'lag' must be a positive integer, got {lag}.")

        arr = np.asarray(traj_2d, dtype=np.float64)
        centers = np.asarray(msm_centers, dtype=np.float64)

        if not self.periodic and arr.ndim == 2 and np.all(np.isfinite(arr)):
            return compute_mfpt_matrix(arr, centers, lag=lag_time)

        if arr.ndim == 2:
            segments = [arr]
        elif arr.ndim == 3:
            segments = [arr[i] for i in range(arr.shape[0])]
        else:
            self.raise_error(
                f"Expected 2-D (T, 2) or 3-D (N, T, 2) trajectory for MSM, "
                f"got shape {arr.shape}."
            )

        n_states = len(centers)
        transition_counts = np.zeros((n_states, n_states), dtype=np.float64)

        for seg in segments:
            if seg.shape[0] <= lag_time:
                continue
            finite_mask = np.all(np.isfinite(seg), axis=1)
            if not np.any(finite_mask):
                continue
            state_assignments = np.full(seg.shape[0], -1, dtype=np.int64)
            valid_pts = seg[finite_mask]
            if self.periodic:
                disp = periodic_distance(
                    valid_pts[:, np.newaxis, :],
                    centers[np.newaxis, :, :],
                    period=2.0 * np.pi,
                )
                sq_dists = np.sum(disp**2, axis=-1)
            else:
                diff = valid_pts[:, np.newaxis, :] - centers[np.newaxis, :, :]
                sq_dists = np.sum(diff**2, axis=-1)
            state_assignments[finite_mask] = np.argmin(sq_dists, axis=1)

            src = state_assignments[:-lag_time]
            dst = state_assignments[lag_time:]
            valid_pairs = (src >= 0) & (dst >= 0)
            if np.any(valid_pairs):
                np.add.at(
                    transition_counts,
                    (src[valid_pairs], dst[valid_pairs]),
                    1.0,
                )

        transition_matrix, mfpt_matrix = self._compute_mfpt_from_counts(
            transition_counts, lag=lag_time
        )
        return transition_counts, transition_matrix, mfpt_matrix

    def _plot_matrix(
        self,
        matrix: np.ndarray,
        label: str,
        tag: str = "Source_Target",
        vmin: Optional[float] = 0.0,
        vmax: Optional[float] = None,
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Render a 2-D matrix heatmap without artificially clipping counts or MFPT
        values to ``vmax=1``, masking non-finite (e.g. ``np.inf``) entries cleanly.

        Parameters
        ----------
        matrix : numpy.ndarray
            2-D numeric matrix to visualize.
        label : str
            Colorbar label.
        tag : str, default ``"Source_Target"``
            Axis label specification formatted as ``"YLabel_XLabel"``.
        vmin : float or None, default 0.0
            Minimum color scale bound (``None`` for automatic scaling).
        vmax : float or None, default None
            Maximum color scale bound (``None`` scales to maximum finite entry).

        Returns
        -------
        tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
            Generated figure and axes.
        """
        mat = np.asarray(matrix, dtype=np.float64)
        masked = np.ma.masked_invalid(mat)
        cmap = plt.get_cmap("viridis").with_extremes(bad="lightgray")

        eff_vmax = vmax
        if eff_vmax is None:
            finite_vals = mat[np.isfinite(mat)]
            if finite_vals.size > 0:
                eff_vmax = float(np.max(finite_vals))
                if vmin is not None and eff_vmax <= vmin:
                    eff_vmax = float(vmin) + 1.0

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(masked, vmin=vmin, vmax=eff_vmax, cmap=cmap)
        fig.colorbar(im, ax=ax, label=label)
        parts = tag.split("_")
        y_tag = parts[0] if len(parts) >= 1 else "Source"
        x_tag = parts[1] if len(parts) >= 2 else "Target"
        ax.set_xlabel(f"{x_tag} State")
        ax.set_ylabel(f"{y_tag} State")
        ax.set_xticks(range(mat.shape[1]))
        ax.set_yticks(range(mat.shape[0]))
        ax.set_xticklabels(
            [str(i) for i in range(mat.shape[1])], rotation=45, ha="right"
        )
        ax.set_yticklabels([str(i) for i in range(mat.shape[0])])
        plt.tight_layout()
        return fig, ax

    def _run_msm_for_pair(
        self, x_vals: np.ndarray, y_vals: np.ndarray, suffix: str = ""
    ) -> None:
        """
        Execute KDE FES estimation, BFGS minima finding, reference matching, and
        MFPT matrix plotting for a single 2-D coordinate pair.

        Preserves original NaN spacing and optional 2-D ``(N, T)`` trajectory
        chunk boundaries when computing MSM transition counts and MFPT matrices.

        Parameters
        ----------
        x_vals : numpy.ndarray
            1-D ``(T,)`` or 2-D ``(N, T)`` array of first coordinate values.
        y_vals : numpy.ndarray
            1-D ``(T,)`` or 2-D ``(N, T)`` array of second coordinate values.
        suffix : str, optional
            Filename/metric suffix when multiple coordinate pairs are evaluated.
        """
        tag_suffix = f"_{suffix}" if suffix else ""
        x_raw = np.asarray(x_vals, dtype=np.float64)
        y_raw = np.asarray(y_vals, dtype=np.float64)
        x_flat = x_raw.reshape(-1)
        y_flat = y_raw.reshape(-1)
        finite_mask = np.isfinite(x_flat) & np.isfinite(y_flat)
        x_finite = x_flat[finite_mask]
        y_finite = y_flat[finite_mask]
        if x_finite.size == 0:
            self.log_warn(
                f"MSMPlotter: no finite samples available{tag_suffix}; skipping."
            )
            return

        self._save_data(x_finite, f"x{tag_suffix}")
        self._save_data(y_finite, f"y{tag_suffix}")

        kde = self._build_kde(x_finite, y_finite)
        fig, ax, fes = self._plot_kde(kde, x_finite, y_finite)
        self._save_data(fes, f"fes{tag_suffix}")

        bounds = (
            ((-np.pi, np.pi), (-np.pi, np.pi))
            if self.periodic
            else (
                (float(np.min(x_finite)), float(np.max(x_finite))),
                (float(np.min(y_finite)), float(np.max(y_finite))),
            )
        )
        min_points, _ = self._find_kde_minima(kde, bounds)
        self.log_info(f"Number of local minima found{tag_suffix}: {len(min_points)}")
        self.set_metric(f"n_minima_found{tag_suffix}", len(min_points))
        self._save_data(min_points, f"minima_positions{tag_suffix}")

        if len(min_points) > 0:
            ax.scatter(
                min_points[:, 0],
                min_points[:, 1],
                facecolors="w",
                edgecolors="r",
                s=200,
                label="Local Minima",
            )
            for idx, (mx, my) in enumerate(min_points):
                ax.text(
                    mx,
                    my,
                    str(idx + 1),
                    color="black",
                    fontsize=8,
                    ha="center",
                    va="center",
                )
            ax.legend(bbox_to_anchor=(1, 1.1))

        self.log_image(fig, f"kde_estimation{tag_suffix}")
        plt.close(fig)

        msm_centers = min_points
        if self.ref_minima_array is not None:
            n_ref_comp = min(int(self.n_minima_compare), len(self.ref_minima_array))
            if len(min_points) > 0 and n_ref_comp > 0:
                correct_minima, _, dists = self._match_reference_minima(
                    minima_model=min_points,
                    minima_ref=self.ref_minima_array[:n_ref_comp],
                )
                n_correct = len(correct_minima)
                recall = float(n_correct) / float(n_ref_comp)
                mean_dist = float(np.mean(dists)) if len(dists) > 0 else float("nan")
            else:
                correct_minima = np.empty((0, 2), dtype=np.float64)
                n_correct = 0
                recall = 0.0
                mean_dist = float("nan")

            self.set_metric(f"n_minima_matched{tag_suffix}", n_correct)
            self.set_metric(f"minima_recall{tag_suffix}", recall)
            self.set_metric(f"minima_mean_dist{tag_suffix}", mean_dist)
            self.log_info(
                f"MSM minima matching{tag_suffix}: {n_correct}/{n_ref_comp} within "
                f"{self.minima_tolerance} (mean dist={mean_dist:.4f})"
            )
            if len(correct_minima) > 1:
                msm_centers = correct_minima

        if len(msm_centers) > 1:
            if x_raw.ndim == 2 and y_raw.shape == x_raw.shape:
                traj_for_msm = np.stack([x_raw, y_raw], axis=-1)
            else:
                traj_for_msm = np.stack([x_flat, y_flat], axis=-1)
            transition_counts, transition_matrix, mfpt_matrix = (
                self._compute_msm_matrices(traj_for_msm, msm_centers, lag=int(self.lag))
            )
            self._save_data(transition_counts, f"transition_counts{tag_suffix}")
            self._save_data(transition_matrix, f"transition_matrix{tag_suffix}")
            self._save_data(mfpt_matrix, f"mfpt_matrix{tag_suffix}")

            for mat_name, mat_data, label, vmax_val in [
                ("transition_counts", transition_counts, "Transition Counts", None),
                ("transition_matrix", transition_matrix, "Transition Matrix", 1.0),
                ("mfpt_matrix", mfpt_matrix, "MFPT Matrix (frames)", None),
            ]:
                fig_m, _ = self._plot_matrix(
                    mat_data, label=label, tag="Source_Target", vmin=0.0, vmax=vmax_val
                )
                self.log_image(fig_m, f"{mat_name}{tag_suffix}")
                plt.close(fig_m)
        else:
            self.log_info(
                f"Fewer than 2 minima available for MSM{tag_suffix}; skipping MFPT computation."
            )

    def plot(
        self,
        data: Any,
        latent: Any,
        pred: Any,
        labels: Any,
        meta: Any,
    ) -> None:
        """
        Decode predictions, run standard selections/scatter plots via
        :class:`TimeseriesSimplePlotter`, and perform 2-D KDE FES + MSM analysis.

        Parameters
        ----------
        data : Any
            Accumulated inputs.
        latent : dict or numpy.ndarray
            Accumulated latent representations.
        pred : numpy.ndarray
            Accumulated latent predictions.
        labels : dict or numpy.ndarray
            Accumulated ground-truth labels.
        meta : dict
            Accumulated metadata.
        """
        super().plot(data, latent, pred, labels, meta)
        vals = getattr(self, "vals", {})
        if not vals:
            return

        specs = self._resolve_msm_plot_specs()
        for spec in specs:
            x_key, y_key = spec["x"], spec["y"]
            if x_key not in vals or y_key not in vals:
                self.log_warn(
                    f"MSMPlotter: keys '{x_key}' or '{y_key}' not found in selected "
                    f"values {list(vals.keys())}. Skipping."
                )
                continue
            suffix = spec.get("name", "") if len(specs) > 1 else ""
            x_arr = np.asarray(vals[x_key], dtype=np.float64)
            y_arr = np.asarray(vals[y_key], dtype=np.float64)
            if x_arr.ndim > 2:
                x_arr = x_arr.reshape(-1, x_arr.shape[-1])
            if y_arr.ndim > 2:
                y_arr = y_arr.reshape(-1, y_arr.shape[-1])
            self._run_msm_for_pair(x_arr, y_arr, suffix=suffix)
