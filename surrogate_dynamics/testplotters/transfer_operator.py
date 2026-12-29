from typing import Any, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from collective_encoder.testplotters.base import BaseTestPlotter


class TransferOperatorPlotter(BaseTestPlotter):
    r"""
    Test plotter that estimates the linear transfer (Koopman) operator
    $K(\tau) = C_0^{-1} C_\tau$ on predicted latent trajectories, computes its
    eigenvalue spectrum and eigenvectors, and evaluates implied relaxation
    timescales $t_i = -\tau / \ln |\lambda_i|$.

    Inherits from :class:`~collective_encoder.testplotters.base.BaseTestPlotter`
    and operates directly in latent space without requiring a decoder.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary supporting all :class:`BaseTestPlotter` keys plus:
        - ``lag`` (int, default 1): Lag time $\tau$ in trajectory frames for primary
          transfer operator estimation.
        - ``lags`` (list of int, optional): Optional sequence of lag times used to
          plot implied timescale convergence vs. lag time.
        - ``n_modes`` (int, default 5): Maximum number of slowest relaxation modes
          to display and record as scalar metrics.
        - ``center_data`` (bool, default False): Whether to mean-center trajectory
          features before computing $C_0$ and $C_\tau$.
        - ``skip_stationary_mode`` (bool, default True): Whether to exclude the
          stationary eigenvalue $\lambda_0 \approx 1$ when computing implied
          timescales. When ``center_data=True``, the constant stationary mode is
          already projected out by mean-centering, so $\lambda_0$ is only skipped
          if $|\lambda_0| \approx 1$.
        - ``regularization`` (float, default 0.0): Ridge regularization strength
          scaled to normalized covariance $C_0$ (i.e. ``n_pairs * reg`` in raw
          snapshot SVD form).
        - ``reversible`` (bool, default False): When ``True``, estimates the
          TICA-like symmetrized transfer operator using
          $C_0^{\mathrm{sym}} = \frac{1}{2}(X_t^T X_t + X_{t+\tau}^T X_{t+\tau}) / N$
          and $C_\tau^{\mathrm{sym}} = \frac{1}{2}(C_\tau + C_\tau^T)$, yielding
          strictly real eigenvalues.
    kwargs : dict
        Additional keyword arguments forwarded to :class:`BaseTestPlotter`.
    """

    _IDENTIFIER = "TRANSFER_OPERATOR"
    _PRESERVE_SEQUENCE_DIM: bool = True
    _OPTIONAL_ARGS = BaseTestPlotter._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "lag": 1,
        "lags": None,
        "n_modes": 5,
        "center_data": False,
        "skip_stationary_mode": True,
        "regularization": 0.0,
        "reversible": False,
    })

    def collection_list(self) -> List[str]:
        """
        Specify data components collected across test batches.

        Returns
        -------
        list of str
            Collects ``["pred", "latent"]``.
        """
        return ["pred", "latent"]

    def _prepare_trajectory(self, arr: Any) -> Optional[np.ndarray]:
        """
        Convert a collected trajectory tensor or array into a 2-D ``(T, D)`` or
        3-D ``(N, T, D)`` NumPy array while preserving sequence boundaries.

        Parameters
        ----------
        arr : Any
            Accumulated trajectory array or dictionary.

        Returns
        -------
        numpy.ndarray or None
            2-D ``(T, D)`` or 3-D ``(N, T, D)`` NumPy array, or ``None``.
        """
        if arr is None:
            return None
        if isinstance(arr, dict):
            if len(arr) == 0:
                return None
            arr = np.column_stack(
                [self._convert_to_numpy(v).reshape(-1) for v in arr.values()]
            )
        else:
            arr = self._convert_to_numpy(arr)
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        elif arr.ndim > 3:
            arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])

        if arr.ndim == 2:
            valid_rows = np.all(np.isfinite(arr), axis=1)
            if not np.any(valid_rows):
                return None
            if self.center_data:
                mean_vec = np.mean(arr[valid_rows], axis=0, keepdims=True)
                arr = arr - mean_vec
        else:
            flat = arr.reshape(-1, arr.shape[-1])
            finite_mask = np.all(np.isfinite(flat), axis=1)
            if not np.any(finite_mask):
                return None
            if self.center_data:
                mean_vec = np.mean(flat[finite_mask], axis=0, keepdims=True)
                arr = arr - mean_vec[np.newaxis, :, :]
        return arr

    @staticmethod
    def _extract_lagged_pairs(
        trajectory: np.ndarray, lag: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract finite lagged snapshot pairs ``(X_t, X_{t+lag})`` while preserving
        exact lag spacing across NaN entries and 3-D sequence boundaries.
        """
        arr = np.asarray(trajectory, dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape[0] <= lag:
                raise ValueError(
                    f"Trajectory length ({arr.shape[0]}) must exceed lag ({lag})."
                )
            x_t = arr[:-lag]
            x_t1 = arr[lag:]
        elif arr.ndim == 3:
            if arr.shape[1] <= lag:
                raise ValueError(
                    f"Sequence length ({arr.shape[1]}) must exceed lag ({lag})."
                )
            x_t = arr[:, :-lag, :].reshape(-1, arr.shape[-1])
            x_t1 = arr[:, lag:, :].reshape(-1, arr.shape[-1])
        else:
            raise ValueError(
                f"Expected 2-D (T, D) or 3-D (N, T, D) trajectory, got shape {arr.shape}."
            )

        valid = np.all(np.isfinite(x_t), axis=1) & np.all(np.isfinite(x_t1), axis=1)
        x_t = x_t[valid]
        x_t1 = x_t1[valid]
        if x_t.shape[0] == 0:
            raise ValueError(
                "No finite lagged snapshot pairs available to estimate transfer matrix."
            )
        return x_t, x_t1

    @staticmethod
    def _symmetric_whitening(c0_sym: np.ndarray, reg: float) -> np.ndarray:
        """
        Compute the whitening factor ``W`` such that ``W @ W.T = (c0_sym + reg * I)^+``.

        Parameters
        ----------
        c0_sym : numpy.ndarray
            Symmetric positive semi-definite instantaneous covariance matrix.
        reg : float
            Non-negative ridge regularization parameter.

        Returns
        -------
        numpy.ndarray
            Whitening matrix ``W`` of shape ``(D, rank)``.
        """
        c0_s = 0.5 * (c0_sym + c0_sym.T)
        eigvals, eigvecs = np.linalg.eigh(c0_s)
        eigvals_reg = eigvals + max(0.0, float(reg))
        scale = float(np.max(eigvals_reg)) if eigvals_reg.size > 0 else 0.0
        tol = max(1e-12 * max(scale, 1.0), 1e-15)
        keep = eigvals_reg > tol
        if not np.any(keep):
            return np.zeros((c0_s.shape[0], 0), dtype=np.float64)
        return eigvecs[:, keep] / np.sqrt(eigvals_reg[keep])[np.newaxis, :]

    @staticmethod
    def _deduplicate_conjugate_pairs(eigenvalues: np.ndarray) -> np.ndarray:
        """
        Collapse complex conjugate eigenvalue pairs ``(a + bi, a - bi)`` into a
        single representative mode while preserving descending magnitude order.

        Parameters
        ----------
        eigenvalues : numpy.ndarray
            1-D array of complex or real eigenvalues sorted descending by ``|lambda|``.

        Returns
        -------
        numpy.ndarray
            1-D array of unique eigenvalues with duplicate conjugates removed.
        """
        evals = np.asarray(eigenvalues)
        n = len(evals)
        if n <= 1:
            return evals
        consumed = np.zeros(n, dtype=bool)
        kept: List[Any] = []
        for i in range(n):
            if consumed[i]:
                continue
            lam = evals[i]
            kept.append(lam)
            if abs(float(np.imag(lam))) > 1e-9:
                conj_lam = np.conj(lam)
                for j in range(i + 1, n):
                    if not consumed[j] and np.isclose(
                        evals[j], conj_lam, atol=1e-7, rtol=1e-6
                    ):
                        consumed[j] = True
                        break
        return np.asarray(kept)

    def _compute_transfer_matrix(
        self, trajectory: np.ndarray, lag: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate the transfer matrix ``K(lag)`` directly via SVD / ridge-regularized
        least squares on lagged pairs ``(X_t, X_{t+lag})`` without squaring the
        condition number via normal equations ``X_t^T X_t``.

        Ridge regularization is scaled by ``n_pairs`` so ``regularization`` acts
        consistently on the normalized covariance ``C_0 = (X_t^T X_t) / n_pairs``.
        When ``self.reversible=True``, returns the symmetrized TICA-like operator
        ``(C_0^sym + reg I)^+ C_tau^sym``.

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray)
            ``(transfer_matrix, X_t)`` where ``X_t`` holds the finite snapshot
            matrix used to verify stationary-mode eigenvectors.
        """
        x_t, x_t1 = self._extract_lagged_pairs(trajectory, lag)
        n_pairs = int(x_t.shape[0])
        reg = float(getattr(self, "regularization", 0.0) or 0.0)
        if bool(getattr(self, "reversible", False)):
            inv_n = 1.0 / float(n_pairs)
            c0_sym = 0.5 * inv_n * (x_t.T @ x_t + x_t1.T @ x_t1)
            c_tau_sym = 0.5 * inv_n * (x_t.T @ x_t1 + x_t1.T @ x_t)
            w_mat = self._symmetric_whitening(c0_sym, reg)
            k_mat = (w_mat @ w_mat.T) @ c_tau_sym
            return k_mat, x_t

        if reg > 0.0:
            u, s, vt = np.linalg.svd(x_t, full_matrices=False)
            filt = s / (s**2 + float(n_pairs) * reg)
            k_mat = (vt.T * filt[np.newaxis, :]) @ (u.T @ x_t1)
        else:
            k_mat, _, _, _ = np.linalg.lstsq(x_t, x_t1, rcond=None)
        return k_mat, x_t

    @staticmethod
    def _is_trivial_stationary_mode(
        eigenvalue: complex, eigenvector: np.ndarray, x_t: np.ndarray
    ) -> bool:
        """
        Determine whether ``(eigenvalue, eigenvector)`` corresponds to the
        trivial constant stationary mode ``lambda ~= 1`` of an uncentered
        observable basis.
        """
        if not np.isclose(eigenvalue, 1.0 + 0.0j, atol=1e-3):
            return False
        proj = x_t @ eigenvector
        proj_mag = np.real(proj) if np.allclose(np.imag(proj), 0.0, atol=1e-6) else np.abs(proj)
        mean_abs = float(np.abs(np.mean(proj_mag)))
        std_val = float(np.std(proj_mag))
        if std_val < 1e-6:
            return True
        if mean_abs > 1e-12 and (std_val / mean_abs) < 0.1:
            return True
        return False

    def _estimate_spectrum(
        self, trajectory: np.ndarray, lag: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Estimate the transfer matrix at ``lag``, compute sorted eigenvalues and
        eigenvectors, and calculate implied timescales.

        Complex conjugate eigenvalue pairs are deduplicated when computing
        implied timescales, and negative real eigenvalues (``lambda < 0``,
        period-2 alternating oscillations) as well as unstable modes
        (``|lambda| > 1``) are flagged as ``np.nan`` with a warning.

        Parameters
        ----------
        trajectory : numpy.ndarray
            2-D ``(T, D)`` or 3-D ``(N, T, D)`` trajectory array.
        lag : int
            Positive lag time in frames.

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
            - ``eigenvalues``: Eigenvalues sorted descending by magnitude
              (strictly real when ``reversible=True``).
            - ``eigenvectors``: Corresponding column eigenvectors.
            - ``its``: Implied timescales in units of trajectory frames
              (``np.inf`` for unit eigenvalues, ``np.nan`` for unstable modes
              with ``|lambda| > 1`` or negative real eigenvalues ``lambda < 0``,
              ``0.0`` for zero eigenvalues).

        Raises
        ------
        ValueError
            If ``lag <= 0``.
        """
        lag_int = int(lag)
        if lag_int <= 0:
            self.raise_error(f"'lag' must be a positive integer, got {lag}.")

        if bool(getattr(self, "reversible", False)):
            x_t, x_t1 = self._extract_lagged_pairs(trajectory, lag_int)
            n_pairs = int(x_t.shape[0])
            dim = int(x_t.shape[1])
            reg = float(getattr(self, "regularization", 0.0) or 0.0)
            inv_n = 1.0 / float(n_pairs)
            c0_sym = 0.5 * inv_n * (x_t.T @ x_t + x_t1.T @ x_t1)
            c_tau_sym = 0.5 * inv_n * (x_t.T @ x_t1 + x_t1.T @ x_t)
            w_mat = self._symmetric_whitening(c0_sym, reg)
            rank = w_mat.shape[1]
            if rank > 0:
                m_sym = w_mat.T @ c_tau_sym @ w_mat
                m_sym = 0.5 * (m_sym + m_sym.T)
                evals_sub, evecs_sub = np.linalg.eigh(m_sym)
                evecs_full = w_mat @ evecs_sub
                norms = np.linalg.norm(evecs_full, axis=0, keepdims=True)
                evecs_full = np.where(norms > 1e-15, evecs_full / np.maximum(norms, 1e-15), 0.0)
            else:
                evals_sub = np.empty((0,), dtype=np.float64)
                evecs_full = np.empty((dim, 0), dtype=np.float64)
            if rank < dim:
                pad_n = dim - rank
                eigenvalues = np.concatenate(
                    [evals_sub, np.zeros(pad_n, dtype=np.float64)]
                )
                eigenvectors = np.concatenate(
                    [evecs_full, np.zeros((dim, pad_n), dtype=np.float64)], axis=1
                )
            else:
                eigenvalues = evals_sub
                eigenvectors = evecs_full
        else:
            transfer_matrix, x_t = self._compute_transfer_matrix(
                trajectory, lag=lag_int
            )
            eigenvalues, eigenvectors = np.linalg.eig(transfer_matrix)

        order = np.argsort(np.abs(eigenvalues))[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        # When data is mean-centered, the constant stationary mode (lambda=1)
        # is already projected out, so genuine slow MD modes (|lambda| > 0.99)
        # must NEVER be dropped. When uncentered, only drop eigenvalues[0] if
        # it genuinely corresponds to the trivial constant stationary mode.
        drop_leading = False
        if (
            self.skip_stationary_mode
            and not self.center_data
            and len(eigenvalues) > 1
        ):
            drop_leading = self._is_trivial_stationary_mode(
                eigenvalues[0], eigenvectors[:, 0], x_t
            )

        evals_for_its = eigenvalues[1:] if drop_leading else eigenvalues
        if not bool(getattr(self, "reversible", False)):
            evals_for_its = self._deduplicate_conjugate_pairs(evals_for_its)

        its = np.full(len(evals_for_its), np.nan, dtype=np.float64)
        n_unstable = 0
        n_negative_real = 0
        for idx, lam in enumerate(evals_for_its):
            mag = float(np.abs(lam))
            is_real = abs(float(np.imag(lam))) <= 1e-9
            if mag > 1.0 + 1e-9:
                its[idx] = np.nan
                n_unstable += 1
            elif mag <= 1e-12:
                its[idx] = 0.0
            elif is_real and float(np.real(lam)) < -1e-12:
                its[idx] = np.nan
                n_negative_real += 1
            elif mag >= 1.0 - 1e-12:
                its[idx] = np.inf
            else:
                its[idx] = -float(lag_int) / float(np.log(mag))

        if n_unstable > 0:
            self.log_warn(
                f"TransferOperatorPlotter detected {n_unstable} unstable mode(s) "
                f"with |lambda| > 1 at lag={lag_int}; marked implied timescale as NaN."
            )
        if n_negative_real > 0:
            self.log_warn(
                f"TransferOperatorPlotter detected {n_negative_real} negative real "
                f"eigenvalue(s) (lambda < 0, alternating period-2 oscillation) at "
                f"lag={lag_int}; marked implied timescale as NaN."
            )
        return eigenvalues, eigenvectors, its

    def _plot_eigenvalue_spectrum(self, eigenvalues: np.ndarray) -> None:
        """
        Plot the transfer operator eigenvalues in the complex plane with the unit circle.

        Parameters
        ----------
        eigenvalues : numpy.ndarray
            1-D array of complex eigenvalues.
        """
        fig, ax = plt.subplots(figsize=(6, 6))
        theta = np.linspace(0.0, 2.0 * np.pi, 300)
        ax.plot(
            np.cos(theta),
            np.sin(theta),
            linestyle="--",
            color="gray",
            label="Unit Circle",
        )
        ax.scatter(
            np.real(eigenvalues),
            np.imag(eigenvalues),
            c=np.arange(len(eigenvalues)),
            cmap="viridis",
            s=60,
            zorder=3,
            label="Eigenvalues",
        )
        ax.axhline(0.0, color="lightgray", linewidth=0.8)
        ax.axvline(0.0, color="lightgray", linewidth=0.8)
        ax.set_xlabel(r"$\mathrm{Re}(\lambda)$")
        ax.set_ylabel(r"$\mathrm{Im}(\lambda)$")
        ax.set_title(f"Transfer Operator Spectrum (lag={self.lag})")
        ax.set_aspect("equal", adjustable="box")
        ax.legend()
        plt.tight_layout()
        self.log_image(fig, "eigenvalue_spectrum")
        plt.close(fig)

    def _plot_implied_timescales(self, its: np.ndarray) -> None:
        """
        Plot a bar chart of the leading finite implied relaxation timescales.

        Parameters
        ----------
        its : numpy.ndarray
            1-D array of implied timescales.
        """
        n_show = min(int(self.n_modes), len(its))
        if n_show == 0:
            return
        vals = np.asarray(its[:n_show], dtype=np.float64)
        finite_mask = np.isfinite(vals)
        if not np.any(finite_mask):
            return
        fig, ax = plt.subplots(figsize=(7, 5))
        modes = np.arange(1, n_show + 1)[finite_mask]
        ax.bar(modes, vals[finite_mask], color="steelblue", edgecolor="black")
        ax.set_xticks(modes)
        ax.set_xlabel("Relaxation Mode Index")
        ax.set_ylabel("Implied Timescale (frames)")
        ax.set_title(f"Implied Timescales (lag={self.lag})")
        plt.tight_layout()
        self.log_image(fig, "implied_timescales")
        plt.close(fig)

    def _plot_its_vs_lags(self, trajectory: np.ndarray, lags: List[int]) -> None:
        r"""
        Plot implied relaxation timescales as a function of lag time $\tau$.

        Parameters
        ----------
        trajectory : numpy.ndarray
            2-D ``(T, D)`` or 3-D ``(N, T, D)`` trajectory array.
        lags : list of int
            Sequence of lag times to evaluate.
        """
        traj_len = trajectory.shape[1] if trajectory.ndim == 3 else trajectory.shape[0]
        valid_lags = [int(lag_v) for lag_v in lags if 0 < int(lag_v) < traj_len]
        if not valid_lags:
            return
        its_per_lag = []
        for l_val in valid_lags:
            try:
                _, _, its_l = self._estimate_spectrum(trajectory, lag=l_val)
            except ValueError:
                its_l = np.empty((0,), dtype=np.float64)
            its_per_lag.append(np.asarray(its_l, dtype=np.float64).ravel())

        max_modes = max((len(arr) for arr in its_per_lag), default=0)
        if max_modes == 0:
            return
        its_mat = np.full((len(valid_lags), max_modes), np.nan, dtype=np.float64)
        for row_idx, arr in enumerate(its_per_lag):
            if arr.size > 0:
                its_mat[row_idx, : arr.size] = arr

        n_show = min(int(self.n_modes), its_mat.shape[1])
        fig, ax = plt.subplots(figsize=(7, 5))
        for m_idx in range(n_show):
            ax.plot(
                valid_lags,
                its_mat[:, m_idx],
                marker="o",
                label=f"Mode {m_idx + 1}",
            )
        ax.set_xlabel(r"Lag Time $\tau$ (frames)")
        ax.set_ylabel("Implied Timescale (frames)")
        ax.set_title("Implied Timescales vs. Lag Time")
        ax.legend()
        plt.tight_layout()
        self.log_image(fig, "implied_timescales_vs_lag")
        plt.close(fig)

    def plot(
        self,
        data: Any,
        latent: Any,
        pred: Any,
        labels: Any,
        meta: Any,
    ) -> None:
        """
        Estimate the transfer operator on the accumulated prediction trajectory
        (falling back to ``latent`` if ``pred`` is ``None``), save eigenvalues,
        eigenvectors, and implied timescales, and generate spectrum plots.

        Parameters
        ----------
        data : Any
            Accumulated inputs (unused).
        latent : Any
            Accumulated latent representations.
        pred : Any
            Accumulated latent predictions.
        labels : Any
            Accumulated ground-truth labels (unused).
        meta : Any
            Accumulated metadata (unused).
        """
        lag_int = int(self.lag)
        if lag_int <= 0:
            self.raise_error(f"'lag' must be a positive integer, got {self.lag}.")

        trajectory = self._prepare_trajectory(pred if pred is not None else latent)
        traj_len = (
            trajectory.shape[1]
            if (trajectory is not None and trajectory.ndim == 3)
            else (trajectory.shape[0] if trajectory is not None else 0)
        )
        if trajectory is None or traj_len <= lag_int:
            self.log_warn(
                "TransferOperatorPlotter: insufficient trajectory frames to estimate "
                "transfer matrix."
            )
            return

        eigenvalues, eigenvectors, its = self._estimate_spectrum(
            trajectory, lag=lag_int
        )

        self._save_data(eigenvalues, "eigenvalues")
        self._save_data(eigenvectors, "eigenvectors")
        self._save_data(its, "implied_timescales")

        for idx, val in enumerate(its[: int(self.n_modes)]):
            if np.isfinite(val):
                self.set_metric(f"its_mode_{idx + 1}", float(val))
        unique_evals = (
            eigenvalues
            if bool(getattr(self, "reversible", False))
            else self._deduplicate_conjugate_pairs(eigenvalues)
        )
        if len(unique_evals) >= 2:
            gap = float(np.abs(unique_evals[0]) - np.abs(unique_evals[1]))
            self.set_metric("spectral_gap", gap)

        self._plot_eigenvalue_spectrum(eigenvalues)
        self._plot_implied_timescales(its)
        if self.lags:
            self._plot_its_vs_lags(trajectory, list(self.lags))
