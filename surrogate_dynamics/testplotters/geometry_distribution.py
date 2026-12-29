"""Long-rollout molecular geometry distribution comparison plotter and metrics."""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from surrogate_dynamics.testplotters.simple import TimeseriesSimplePlotter
from surrogate_dynamics.topology_utils import (
    deduplicate_symmetric_columns,
    get_species_coord_permutations,
    js_similarity_from_jsd,
    resolve_species_atomic_numbers,
    resolve_species_topology_indices,
)


def circular_wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Compute the exact 1-D circular Wasserstein-1 distance on $S^1 = [-\\pi, \\pi)$.

    Minimizes $\\int_{-\\pi}^{\\pi} |F_u(\\theta) - F_v(\\theta) - c|\\,d\\theta$ over
    $c \\in \\mathbb{R}$ via the weighted median of empirical CDF differences, making
    the distance invariant to the $-\\pi / +\\pi$ periodic branch cut.

    Parameters
    ----------
    u : numpy.ndarray
        First sample of angles in radians.
    v : numpy.ndarray
        Second sample of angles in radians.

    Returns
    -------
    float
        Exact circular Wasserstein-1 distance in radians (in ``[0, pi]``), or
        ``nan`` if either array has no finite entries.
    """
    u_arr = np.asarray(u, dtype=np.float64).ravel()
    v_arr = np.asarray(v, dtype=np.float64).ravel()
    u_arr = u_arr[np.isfinite(u_arr)]
    v_arr = v_arr[np.isfinite(v_arr)]
    if u_arr.size == 0 or v_arr.size == 0:
        return float("nan")

    two_pi = 2.0 * np.pi
    u_wrapped = np.mod(u_arr + np.pi, two_pi) - np.pi
    v_wrapped = np.mod(v_arr + np.pi, two_pi) - np.pi
    u_sorted = np.sort(u_wrapped)
    v_sorted = np.sort(v_wrapped)

    pts = np.sort(np.concatenate([u_sorted, v_sorted]))
    # Interval widths covering the full circle of length 2*pi
    widths = np.empty_like(pts)
    if pts.size > 1:
        widths[:-1] = pts[1:] - pts[:-1]
    widths[-1] = (pts[0] + two_pi) - pts[-1]

    cdf_u = np.searchsorted(u_sorted, pts, side="right") / float(u_sorted.size)
    cdf_v = np.searchsorted(v_sorted, pts, side="right") / float(v_sorted.size)
    diff = cdf_u - cdf_v

    order = np.argsort(diff)
    diff_s = diff[order]
    w_s = widths[order]
    cum_w = np.cumsum(w_s)
    med_idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
    med_idx = min(med_idx, diff_s.size - 1)
    c_opt = float(diff_s[med_idx])

    return float(np.sum(widths * np.abs(diff - c_opt)))


def circular_kuiper_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Compute the branch-cut-invariant two-sample Kuiper statistic on $S^1 = [-\\pi, \\pi)$.

    Defined as $V = \\max_\\theta(F_u(\\theta) - F_v(\\theta)) - \\min_\\theta(F_u(\\theta) - F_v(\\theta)) \\in [0, 1]$,
    which is strictly invariant to any circular shift / choice of branch cut.

    Parameters
    ----------
    u : numpy.ndarray
        First sample of angles in radians.
    v : numpy.ndarray
        Second sample of angles in radians.

    Returns
    -------
    float
        Circular Kuiper statistic in ``[0, 1]``, or ``nan`` if either array has
        no finite entries.
    """
    u_arr = np.asarray(u, dtype=np.float64).ravel()
    v_arr = np.asarray(v, dtype=np.float64).ravel()
    u_arr = u_arr[np.isfinite(u_arr)]
    v_arr = v_arr[np.isfinite(v_arr)]
    if u_arr.size == 0 or v_arr.size == 0:
        return float("nan")

    two_pi = 2.0 * np.pi
    u_sorted = np.sort(np.mod(u_arr + np.pi, two_pi) - np.pi)
    v_sorted = np.sort(np.mod(v_arr + np.pi, two_pi) - np.pi)
    pts = np.sort(np.concatenate([u_sorted, v_sorted]))
    cdf_u = np.searchsorted(u_sorted, pts, side="right") / float(u_sorted.size)
    cdf_v = np.searchsorted(v_sorted, pts, side="right") / float(v_sorted.size)
    diff = cdf_u - cdf_v
    d_plus = max(0.0, float(np.max(diff)))
    d_minus = max(0.0, float(np.max(-diff)))
    return float(min(1.0, d_plus + d_minus))


def histogram_jsd(
    u: np.ndarray,
    v: np.ndarray,
    n_bins: int = 60,
    value_range: Optional[Tuple[float, float]] = None,
    eps: float = 1e-12,
) -> float:
    """Compute the symmetric Jensen-Shannon divergence (nats) from shared-bin histograms.

    Parameters
    ----------
    u : numpy.ndarray
        Reference sample values.
    v : numpy.ndarray
        Predicted sample values.
    n_bins : int, default 60
        Number of uniform histogram bins.
    value_range : tuple of (float, float), optional
        Explicit ``(min, max)`` bin range. When ``None``, derived from the
        combined finite support of ``u`` and ``v``.
    eps : float, default 1e-12
        Small smoothing floor to prevent ``log(0)``.

    Returns
    -------
    float
        Jensen-Shannon divergence in ``[0, ln(2)]``, or ``nan`` if either array
        has no finite values.
    """
    u_arr = np.asarray(u, dtype=np.float64).ravel()
    v_arr = np.asarray(v, dtype=np.float64).ravel()
    u_arr = u_arr[np.isfinite(u_arr)]
    v_arr = v_arr[np.isfinite(v_arr)]
    if u_arr.size == 0 or v_arr.size == 0:
        return float("nan")

    if value_range is None:
        lo = float(min(np.min(u_arr), np.min(v_arr)))
        hi = float(max(np.max(u_arr), np.max(v_arr)))
        if hi <= lo:
            return 0.0
        pad = 1e-6 * (hi - lo)
        value_range = (lo - pad, hi + pad)

    h_u, _ = np.histogram(u_arr, bins=n_bins, range=value_range)
    h_v, _ = np.histogram(v_arr, bins=n_bins, range=value_range)
    p = h_u.astype(np.float64) + eps
    q = h_v.astype(np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    jsd = 0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))
    return float(max(0.0, jsd))


class GeometryDistributionPlotter(TimeseriesSimplePlotter):
    """Evaluate long-trajectory molecular rollouts via internal-coordinate distributions.

    Decodes the generated latent trajectory through the datamodule's (or
    configured) ``embedding_model`` (e.g., ``BondGraphEncoderDecoder``) into
    bond lengths, bond angles, and dihedral angles, compares their marginal
    distributions against reference MD frames from ``datamodule``, computes
    quantitative divergence metrics (Wasserstein-1, circular Wasserstein-1 for
    dihedrals, Jensen-Shannon divergence, KS statistic, and temporal drift),
    and saves overlay and drift figures plus a JSON summary.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary supporting :class:`TimeseriesSimplePlotter`
        keys plus:
        - ``reference_split`` (str, default ``"auto"``): Split on ``datamodule``
          supplying reference frames (``"auto"`` picks the first non-empty of
          ``predict`` -> ``test`` -> ``val`` -> ``train``).
        - ``reference_mode`` (str, default ``"raw_topology"``): How reference
          internal coordinates are obtained:
          - ``"raw_topology"``: Read raw MD ``bonds``, ``angles``,
            ``cos_torsions``, ``sin_torsions`` from ``TOPOLOGY`` labels stored
            via ``dict_label_slices`` (falls back to ``"decoded_latent"`` when
            unavailable).
          - ``"decoded_latent"``: Decode real reference latent frames through
            ``embedding_model`` to isolate pure forecaster error.
          - ``"both"``: Evaluate and plot against both raw MD topology and
            decoded real latent baselines.
        - ``n_bins`` (int, default 60): Number of histogram bins for JSD and plots.
        - ``n_drift_windows`` (int, default 3): Number of contiguous temporal
          segments for rollout-drift evaluation (Early / Mid / Late).
        - ``max_reference_frames`` (int, default 15000): Maximum number of
          reference frames decoded in ``"decoded_latent"`` mode.
        - ``save_metrics_json`` (bool, default True): Whether to write
          ``geometry_distribution_metrics.json`` in ``self.outpath``.
    **kwargs : Any
        Additional runtime keyword arguments forwarded to
        :class:`TimeseriesSimplePlotter`.
    """

    _IDENTIFIER = "GEOMETRY_DISTRIBUTION"
    _OPTIONAL_ARGS = TimeseriesSimplePlotter._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "reference_split": "auto",
        "reference_mode": "raw_topology",
        "n_bins": 60,
        "n_drift_windows": 3,
        "max_reference_frames": 15000,
        "save_metrics_json": True,
        "plot_per_element": True,
        "per_element_layout": "grid",
        "per_element_ncols": 4,
        "deduplicate_pairs": True,
        "align_automorphisms": True,
    })

    _COORD_SPECS: List[Tuple[str, str, str, bool]] = [
        ("bonds", "Bond Length (Å)", "Bond Length Distribution", False),
        ("angles", "Bond Angle (rad)", "Bond Angle Distribution", False),
        ("dihedrals", "Dihedral Angle (rad)", "Dihedral Angle Distribution", True),
    ]
    _COORD_PREFIX: Dict[str, str] = {
        "bonds": "Bond",
        "angles": "Angle",
        "dihedrals": "Dihedral",
    }

    # ------------------------------------------------------------------
    # Reference & Prediction Geometry Extraction
    # ------------------------------------------------------------------

    def _resolve_reference_dataset(self) -> Tuple[Optional[Any], str]:
        """Locate the reference dataset split on ``self.datamodule``."""
        dm = self.datamodule
        if dm is None:
            return None, ""

        split_req = str(self.reference_split or "auto").strip().lower()
        if split_req == "auto":
            candidates = ("predict", "test", "val", "train")
        else:
            candidates = (split_req,)

        def _find_split() -> Tuple[Optional[Any], str]:
            for split_name in candidates:
                ds = getattr(dm, f"{split_name}_data", None)
                if ds is not None and len(ds) > 0:
                    return ds, split_name
            return None, ""

        ds_found, split_found = _find_split()
        if ds_found is not None:
            return ds_found, split_found

        if hasattr(dm, "setup"):
            for stage in ("predict", "test", "fit"):
                try:
                    dm.setup(stage=stage)
                except Exception:
                    continue
            return _find_split()
        return None, ""

    @staticmethod
    def _extract_geometry_from_decoded(
        decoded: Any,
    ) -> Dict[str, np.ndarray]:
        """Extract per-frame ``bonds``, ``angles``, and ``dihedrals`` arrays from a decoded dict."""
        if not isinstance(decoded, dict):
            return {}
        out: Dict[str, np.ndarray] = {}
        if "bond_dist" in decoded:
            out["bonds"] = np.asarray(decoded["bond_dist"], dtype=np.float64)
        elif "bonds" in decoded:
            out["bonds"] = np.asarray(decoded["bonds"], dtype=np.float64)

        if "angle" in decoded:
            out["angles"] = np.asarray(decoded["angle"], dtype=np.float64)
        elif "angles" in decoded:
            out["angles"] = np.asarray(decoded["angles"], dtype=np.float64)

        cos_k = "dihedral_cos" if "dihedral_cos" in decoded else "cos_torsions"
        sin_k = "dihedral_sin" if "dihedral_sin" in decoded else "sin_torsions"
        if cos_k in decoded and sin_k in decoded:
            cos_v = np.asarray(decoded[cos_k], dtype=np.float64)
            sin_v = np.asarray(decoded[sin_k], dtype=np.float64)
            dih = np.arctan2(sin_v, cos_v)
            invalid = ~(np.isfinite(cos_v) & np.isfinite(sin_v))
            dih = np.where(invalid, np.nan, dih)
            out["dihedrals"] = dih
        return out

    def _extract_raw_topology_reference(
        self, ref_ds: Any, target_species_id: Optional[int] = None
    ) -> Optional[Dict[str, np.ndarray]]:
        """Extract raw MD ``bonds``, ``angles``, and ``dihedrals`` from ``dict_label_slices``."""
        slices = getattr(ref_ds, "dict_label_slices", None)
        total_w = int(getattr(ref_ds, "dict_label_total_width", 0) or 0)
        if not isinstance(slices, dict) or not slices or total_w <= 0:
            return None

        _, raw_labels = ref_ds.get_data()
        lbl_arr = np.asarray(raw_labels, dtype=np.float64)
        if lbl_arr.size == 0 or lbl_arr.size % total_w != 0:
            return None

        lbl_2d = lbl_arr.reshape(-1, total_w)

        if target_species_id is not None:
            frame_sids: Optional[np.ndarray] = None
            if "species_id" in slices:
                ss, se = slices["species_id"]
                if se > ss:
                    frame_sids = lbl_2d[:, ss]
            else:
                samples = getattr(ref_ds, "samples", None)
                if (
                    isinstance(samples, list)
                    and len(samples) > 0
                    and isinstance(samples[0], dict)
                    and "species_id" in samples[0]
                ):
                    sids_seq = np.array(
                        [
                            int(s["species_id"].item())
                            if hasattr(s["species_id"], "item")
                            else int(s["species_id"])
                            for s in samples
                        ],
                        dtype=np.int64,
                    )
                    frame_sids = self._align_species_length(sids_seq, lbl_2d.shape[0])

            if frame_sids is not None and len(frame_sids) == lbl_2d.shape[0]:
                sid_mask = np.isfinite(frame_sids) & (
                    np.rint(frame_sids).astype(np.int64) == int(target_species_id)
                )
                if not np.any(sid_mask):
                    self.log_warn(
                        f"GeometryDistributionPlotter: no raw_topology reference frames "
                        f"matched target species_id={target_species_id}."
                    )
                    return None
                lbl_2d = lbl_2d[sid_mask]

        out: Dict[str, np.ndarray] = {}
        if "bonds" in slices:
            s, e = slices["bonds"]
            out["bonds"] = lbl_2d[:, s:e]
        if "angles" in slices:
            s, e = slices["angles"]
            out["angles"] = lbl_2d[:, s:e]
        if "cos_torsions" in slices and "sin_torsions" in slices:
            cs, ce = slices["cos_torsions"]
            ss, se = slices["sin_torsions"]
            cos_v = lbl_2d[:, cs:ce]
            sin_v = lbl_2d[:, ss:se]
            dih = np.arctan2(sin_v, cos_v)
            invalid = ~(np.isfinite(cos_v) & np.isfinite(sin_v))
            out["dihedrals"] = np.where(invalid, np.nan, dih)
        return out if out else None

    def _extract_decoded_latent_reference(
        self,
        ref_ds: Any,
        fallback_species_ids: Optional[np.ndarray],
        target_species_id: Optional[int] = None,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Decode real reference latent frames from ``ref_ds`` via ``self.embedding_model``."""
        if self.embedding_model is None:
            return None
        ref_data, _ = ref_ds.get_data()
        arr = np.asarray(ref_data, dtype=np.float64)
        if arr.size == 0:
            return None
        if arr.ndim == 3:
            n_seq, seq_len, d_lat = arr.shape
            flat = arr.reshape(n_seq * seq_len, d_lat)
        elif arr.ndim == 2:
            flat = arr
        else:
            return None

        ref_sids: Optional[np.ndarray] = None
        samples = getattr(ref_ds, "samples", None)
        if isinstance(samples, list) and len(samples) > 0 and isinstance(samples[0], dict):
            if "species_id" in samples[0]:
                sids_seq = np.array(
                    [
                        int(s["species_id"].item())
                        if hasattr(s["species_id"], "item")
                        else int(s["species_id"])
                        for s in samples
                    ],
                    dtype=np.int64,
                )
                ref_sids = self._align_species_length(sids_seq, flat.shape[0])

        if target_species_id is not None and ref_sids is not None:
            sid_mask = ref_sids == int(target_species_id)
            if not np.any(sid_mask):
                self.log_warn(
                    f"GeometryDistributionPlotter: no decoded_latent reference frames "
                    f"matched target species_id={target_species_id}."
                )
                return None
            flat = flat[sid_mask]
            ref_sids = ref_sids[sid_mask]

        if ref_sids is None and fallback_species_ids is not None and len(fallback_species_ids) > 0:
            ref_sids = np.full(flat.shape[0], int(fallback_species_ids[0]), dtype=np.int64)

        max_ref = int(self.max_reference_frames or 0)
        if max_ref > 0 and flat.shape[0] > max_ref:
            pick = np.linspace(0, flat.shape[0] - 1, num=max_ref, dtype=int)
            flat = flat[pick]
            if ref_sids is not None:
                ref_sids = ref_sids[pick]

        decoded_ref = self._decode_predictions(flat, species_ids=ref_sids)
        geom = self._extract_geometry_from_decoded(decoded_ref)
        return geom if geom else None

    def _get_references(
        self,
        fallback_species_ids: Optional[np.ndarray],
        target_species_id: Optional[int] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Build dictionary mapping reference mode name to extracted coordinate arrays."""
        ref_ds, split_name = self._resolve_reference_dataset()
        if ref_ds is None:
            self.log_warn(
                "GeometryDistributionPlotter: no non-empty reference split found on "
                "datamodule; skipping reference comparison."
            )
            return {}

        mode = str(self.reference_mode or "raw_topology").strip().lower()
        refs: Dict[str, Dict[str, np.ndarray]] = {}

        if mode in ("raw_topology", "both"):
            raw_ref = self._extract_raw_topology_reference(
                ref_ds, target_species_id=target_species_id
            )
            if raw_ref is not None:
                refs["raw_topology"] = raw_ref
            elif mode == "raw_topology":
                self.log_warn(
                    f"GeometryDistributionPlotter: reference_mode='raw_topology' requested "
                    f"on split '{split_name}', but TOPOLOGY dict_label_slices were not found. "
                    "Falling back to 'decoded_latent'."
                )
                dec_ref = self._extract_decoded_latent_reference(
                    ref_ds,
                    fallback_species_ids,
                    target_species_id=target_species_id,
                )
                if dec_ref is not None:
                    refs["decoded_latent"] = dec_ref

        if mode in ("decoded_latent", "both"):
            dec_ref = self._extract_decoded_latent_reference(
                ref_ds,
                fallback_species_ids,
                target_species_id=target_species_id,
            )
            if dec_ref is not None:
                refs["decoded_latent"] = dec_ref

        return refs

    # ------------------------------------------------------------------
    # Metric Computation & Plotting
    # ------------------------------------------------------------------

    def _compute_coord_metrics(
        self,
        ref_vals: np.ndarray,
        pred_vals: np.ndarray,
        is_circular: bool,
    ) -> Dict[str, float]:
        """Compute W1 (or circular W1), JSD, KS, and moment statistics for one coordinate."""
        r = np.asarray(ref_vals, dtype=np.float64).ravel()
        p = np.asarray(pred_vals, dtype=np.float64).ravel()
        r = r[np.isfinite(r)]
        p = p[np.isfinite(p)]
        if r.size == 0 or p.size == 0:
            return {
                "w1": float("nan"),
                "jsd": float("nan"),
                "js_sim": float("nan"),
                "ks": float("nan"),
                "ks_sim": float("nan"),
                "ref_mean": float("nan"),
                "ref_std": float("nan"),
                "pred_mean": float("nan"),
                "pred_std": float("nan"),
                "mean_diff": float("nan"),
                "std_ratio": float("nan"),
            }

        n_bins = int(self.n_bins or 60)
        if is_circular:
            r_wrap = np.mod(r + np.pi, 2.0 * np.pi) - np.pi
            p_wrap = np.mod(p + np.pi, 2.0 * np.pi) - np.pi
            w1 = circular_wasserstein_1d(r_wrap, p_wrap)
            jsd = histogram_jsd(
                r_wrap, p_wrap, n_bins=n_bins, value_range=(-np.pi, np.pi)
            )
            ks = circular_kuiper_1d(r_wrap, p_wrap)
            ref_mean = float(np.arctan2(np.mean(np.sin(r_wrap)), np.mean(np.cos(r_wrap))))
            pred_mean = float(np.arctan2(np.mean(np.sin(p_wrap)), np.mean(np.cos(p_wrap))))
            # Circular std: sqrt(-2 ln R)
            r_bar = max(1e-12, float(np.hypot(np.mean(np.cos(r_wrap)), np.mean(np.sin(r_wrap)))))
            p_bar = max(1e-12, float(np.hypot(np.mean(np.cos(p_wrap)), np.mean(np.sin(p_wrap)))))
            ref_std = float(np.sqrt(max(0.0, -2.0 * np.log(min(1.0, r_bar)))))
            pred_std = float(np.sqrt(max(0.0, -2.0 * np.log(min(1.0, p_bar)))))
            mean_diff = float(np.arctan2(np.sin(pred_mean - ref_mean), np.cos(pred_mean - ref_mean)))
        else:
            w1 = float(wasserstein_distance(r, p))
            jsd = histogram_jsd(r, p, n_bins=n_bins)
            ks = float(ks_2samp(r, p).statistic)
            ref_mean = float(np.mean(r))
            ref_std = float(np.std(r))
            pred_mean = float(np.mean(p))
            pred_std = float(np.std(p))
            mean_diff = pred_mean - ref_mean

        std_ratio = pred_std / ref_std if ref_std > 1e-12 else float("nan")
        js_sim = js_similarity_from_jsd(jsd)
        ks_sim = float(max(0.0, min(1.0, 1.0 - ks))) if np.isfinite(ks) else float("nan")
        return {
            "w1": w1,
            "jsd": jsd,
            "js_sim": js_sim,
            "ks": ks,
            "ks_sim": ks_sim,
            "ref_mean": ref_mean,
            "ref_std": ref_std,
            "pred_mean": pred_mean,
            "pred_std": pred_std,
            "mean_diff": mean_diff,
            "std_ratio": std_ratio,
        }

    # ------------------------------------------------------------------
    # Per-Element Evaluation, Automorphism Alignment & One-View Summary
    # ------------------------------------------------------------------

    def _align_pred_by_automorphism(
        self,
        pred_geom: Dict[str, np.ndarray],
        ref_geom: Dict[str, np.ndarray],
        species_id: Optional[int],
    ) -> Tuple[Dict[str, np.ndarray], int]:
        """Align predicted internal coordinates to ``ref_geom`` via the best global ``pi in Aut(G)``.

        Parameters
        ----------
        pred_geom : dict of str to numpy.ndarray
            Predicted per-frame coordinate arrays ``(N_pred, K)``.
        ref_geom : dict of str to numpy.ndarray
            Reference per-frame coordinate arrays ``(N_ref, K)``.
        species_id : int, optional
            Species identifier used to look up molecular automorphisms.

        Returns
        -------
        tuple of (dict, int)
            Aligned ``pred_geom`` dictionary and chosen automorphism index ``k_best``.
        """
        perms = get_species_coord_permutations(self.embedding_model, species_id)
        if not perms:
            return pred_geom, 0

        # Ensure column counts match permutation tables before scoring
        usable_keys: List[Tuple[str, bool]] = []
        n_auto: Optional[int] = None
        for coord_key, _, _, is_circ in self._COORD_SPECS:
            if coord_key not in pred_geom or coord_key not in ref_geom or coord_key not in perms:
                continue
            p_arr = np.asarray(pred_geom[coord_key], dtype=np.float64)
            r_arr = np.asarray(ref_geom[coord_key], dtype=np.float64)
            perm_tbl = perms[coord_key]
            width = perm_tbl.shape[1]
            if p_arr.ndim == 2 and r_arr.ndim == 2 and p_arr.shape[1] >= width and r_arr.shape[1] >= width:
                usable_keys.append((coord_key, is_circ))
                n_auto = perm_tbl.shape[0] if n_auto is None else min(n_auto, perm_tbl.shape[0])

        if not usable_keys or n_auto is None or n_auto <= 1:
            return pred_geom, 0

        topo_indices = resolve_species_topology_indices(self.embedding_model, species_id)
        dedup = bool(self.deduplicate_pairs)
        unique_cols_by_coord: Dict[str, List[int]] = {}
        for coord_key, _ in usable_keys:
            width = perms[coord_key].shape[1]
            r_sub = np.asarray(ref_geom[coord_key], dtype=np.float64)[:, :width]
            _, kept_cols, _ = deduplicate_symmetric_columns(
                r_sub,
                atom_tuples=topo_indices.get(coord_key),
                coord_prefix=self._COORD_PREFIX.get(coord_key, coord_key),
                deduplicate=dedup,
            )
            unique_cols_by_coord[coord_key] = kept_cols or list(range(width))

        best_k = 0
        best_cost = float("inf")
        for k in range(n_auto):
            cost = 0.0
            for coord_key, is_circ in usable_keys:
                perm_idx = perms[coord_key][k]
                width = len(perm_idx)
                p_sub = np.asarray(pred_geom[coord_key], dtype=np.float64)[:, :width][:, perm_idx]
                r_sub = np.asarray(ref_geom[coord_key], dtype=np.float64)[:, :width]
                col_w1s: List[float] = []
                for c in unique_cols_by_coord[coord_key]:
                    rv = r_sub[:, c]
                    pv = p_sub[:, c]
                    rv = rv[np.isfinite(rv)]
                    pv = pv[np.isfinite(pv)]
                    if rv.size == 0 or pv.size == 0:
                        continue
                    w1 = (
                        circular_wasserstein_1d(rv, pv)
                        if is_circ
                        else float(wasserstein_distance(rv, pv))
                    )
                    col_w1s.append(w1)
                if col_w1s:
                    cost += float(np.mean(col_w1s))
            if cost < best_cost:
                best_cost = cost
                best_k = k

        if best_k == 0:
            return pred_geom, 0

        aligned = dict(pred_geom)
        for coord_key, _ in usable_keys:
            perm_idx = perms[coord_key][best_k]
            width = len(perm_idx)
            p_arr = np.asarray(pred_geom[coord_key], dtype=np.float64).copy()
            p_arr[:, :width] = p_arr[:, :width][:, perm_idx]
            aligned[coord_key] = p_arr
        self.log_info(
            f"GeometryDistributionPlotter: aligned predicted rollout via global automorphism pi={best_k} "
            f"(aggregate W1 cost={best_cost:.4f})."
        )
        return aligned, best_k

    def _compute_per_element_evaluation(
        self,
        pred_geom: Dict[str, np.ndarray],
        ref_geom: Dict[str, np.ndarray],
        species_id: Optional[int],
        skip_topology_labels: bool = False,
        metric_prefix: str = "geom_",
    ) -> Tuple[
        Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]],
        Dict[str, List[Dict[str, Any]]],
        Dict[str, Dict[str, float]],
    ]:
        """Deduplicate elements, compute per-element similarity metrics, and aggregate per family."""
        if skip_topology_labels:
            topo_indices: Dict[str, List[List[int]]] = {}
            z_list: Optional[List[int]] = None
        else:
            topo_indices = resolve_species_topology_indices(
                self.embedding_model, species_id
            )
            z_list = resolve_species_atomic_numbers(self.embedding_model, species_id)
        dedup = bool(self.deduplicate_pairs)

        aligned_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
        per_element_metrics: Dict[str, List[Dict[str, Any]]] = {}
        aggregated: Dict[str, Dict[str, float]] = {}

        all_js_sims: List[float] = []
        all_ks_sims: List[float] = []

        for coord_key, _, _, is_circ in self._COORD_SPECS:
            if coord_key not in pred_geom or coord_key not in ref_geom:
                continue
            atom_tuples = topo_indices.get(coord_key)
            prefix = self._COORD_PREFIX.get(coord_key, coord_key)

            ref_clean, kept_ref, labels_ref = deduplicate_symmetric_columns(
                ref_geom[coord_key],
                atom_tuples=atom_tuples,
                coord_prefix=prefix,
                atomic_numbers=z_list,
                deduplicate=dedup,
            )
            pred_2d = np.asarray(pred_geom[coord_key], dtype=np.float64)
            if pred_2d.ndim == 1:
                pred_2d = pred_2d[:, np.newaxis]
            valid_kept = [c for c in kept_ref if c < pred_2d.shape[1]]
            if not valid_kept:
                continue

            # Keep exact same column indices on both ref and pred
            ref_cols = [kept_ref.index(c) for c in valid_kept]
            ref_arr = ref_clean[:, ref_cols]
            pred_arr = pred_2d[:, valid_kept]
            elem_labels = [labels_ref[i] for i in ref_cols]

            aligned_arrays[coord_key] = (ref_arr, pred_arr, elem_labels)
            elem_list: List[Dict[str, Any]] = []
            for idx, lbl in enumerate(elem_labels):
                m = self._compute_coord_metrics(
                    ref_arr[:, idx], pred_arr[:, idx], is_circular=is_circ
                )
                entry: Dict[str, Any] = {
                    "element_index": idx,
                    "label": lbl,
                    **m,
                }
                elem_list.append(entry)
            per_element_metrics[coord_key] = elem_list

            w1s = [e["w1"] for e in elem_list if np.isfinite(e["w1"])]
            js_sims = [e["js_sim"] for e in elem_list if np.isfinite(e["js_sim"])]
            ks_sims = [e["ks_sim"] for e in elem_list if np.isfinite(e["ks_sim"])]
            jsds = [e["jsd"] for e in elem_list if np.isfinite(e["jsd"])]
            all_js_sims.extend(js_sims)
            all_ks_sims.extend(ks_sims)

            agg: Dict[str, float] = {
                "n_elements": float(len(elem_list)),
                "mean_js_sim": float(np.mean(js_sims)) if js_sims else float("nan"),
                "median_js_sim": float(np.median(js_sims)) if js_sims else float("nan"),
                "min_js_sim": float(np.min(js_sims)) if js_sims else float("nan"),
                "std_js_sim": float(np.std(js_sims)) if js_sims else float("nan"),
                "mean_ks_sim": float(np.mean(ks_sims)) if ks_sims else float("nan"),
                "min_ks_sim": float(np.min(ks_sims)) if ks_sims else float("nan"),
                "mean_w1": float(np.mean(w1s)) if w1s else float("nan"),
                "median_w1": float(np.median(w1s)) if w1s else float("nan"),
                "max_w1": float(np.max(w1s)) if w1s else float("nan"),
                "mean_jsd": float(np.mean(jsds)) if jsds else float("nan"),
            }
            aggregated[coord_key] = agg
            for k_stat, v_stat in agg.items():
                if k_stat != "n_elements":
                    self.set_metric(f"{metric_prefix}elem_{coord_key}_{k_stat}", v_stat)

        overall: Dict[str, float] = {
            "n_elements_total": float(len(all_js_sims)),
            "overall_js_sim": float(np.mean(all_js_sims)) if all_js_sims else float("nan"),
            "overall_median_js_sim": float(np.median(all_js_sims)) if all_js_sims else float("nan"),
            "overall_min_js_sim": float(np.min(all_js_sims)) if all_js_sims else float("nan"),
            "overall_ks_sim": float(np.mean(all_ks_sims)) if all_ks_sims else float("nan"),
        }
        aggregated["overall"] = overall
        for k_stat, v_stat in overall.items():
            if k_stat != "n_elements_total":
                self.set_metric(f"{metric_prefix}{k_stat}", v_stat)

        return aligned_arrays, per_element_metrics, aggregated

    @staticmethod
    def _draw_per_element_pair(
        ax: plt.Axes,
        idx: int,
        ref_arr: np.ndarray,
        pred_arr: np.ndarray,
        elem_labels: List[str],
        elem_metrics: List[Dict[str, Any]],
        is_circ: bool,
        unit: str,
        xlabel: str,
        n_bins: int,
    ) -> None:
        """Render one Reference vs. Rollout histogram pair on ``ax``."""
        r = ref_arr[:, idx]
        p = pred_arr[:, idx]
        r = r[np.isfinite(r)]
        p = p[np.isfinite(p)]
        if r.size == 0 or p.size == 0:
            ax.set_title(f"{elem_labels[idx]} (empty)", fontsize=8.5)
            return
        if is_circ:
            r = np.mod(r + np.pi, 2.0 * np.pi) - np.pi
            p = np.mod(p + np.pi, 2.0 * np.pi) - np.pi
            val_range: Tuple[float, float] = (-np.pi, np.pi)
        else:
            both = np.concatenate([r, p])
            lo, hi = float(np.percentile(both, 0.2)), float(np.percentile(both, 99.8))
            if hi <= lo:
                lo, hi = float(np.min(both)) - 0.05, float(np.max(both)) + 0.05
            pad = 0.05 * (hi - lo)
            val_range = (lo - pad, hi + pad)

        ax.hist(
            r,
            bins=n_bins,
            range=val_range,
            density=True,
            color="steelblue",
            alpha=0.35,
            label="Ref MD",
        )
        ax.hist(
            r,
            bins=n_bins,
            range=val_range,
            density=True,
            histtype="step",
            color="steelblue",
            linewidth=1.2,
        )
        ax.hist(
            p,
            bins=n_bins,
            range=val_range,
            density=True,
            histtype="step",
            color="crimson",
            linewidth=1.5,
            label="Pred",
        )
        if idx < len(elem_metrics):
            m = elem_metrics[idx]
            ax.text(
                0.97,
                0.95,
                f"JS={m['js_sim']:.3f}\nW1={m['w1']:.4f}{unit}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85),
            )
        if is_circ:
            ax.set_xlim(-np.pi, np.pi)
            ax.set_xticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
            ax.set_xticklabels(
                [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"], fontsize=7.5
            )
        ax.set_title(elem_labels[idx], fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.5)

    def _plot_per_element_overlays(
        self,
        aligned_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]],
        per_element_metrics: Dict[str, List[Dict[str, Any]]],
        species_label: str,
    ) -> None:
        """Plot per-element Reference vs. Rollout distribution overlays for bonds, angles, and dihedrals."""
        layout = str(self.per_element_layout or "grid").strip().lower()
        n_bins = int(self.n_bins or 60)
        ncols_req = max(1, int(self.per_element_ncols or 4))

        for coord_key, xlabel, title, is_circ in self._COORD_SPECS:
            if coord_key not in aligned_arrays:
                continue
            ref_arr, pred_arr, elem_labels = aligned_arrays[coord_key]
            elem_metrics = per_element_metrics.get(coord_key, [])
            n_elems = len(elem_labels)
            if n_elems == 0:
                continue
            unit = " rad" if ("rad" in xlabel) else " Å"

            if layout in ("grid", "both"):
                ncols = min(ncols_req, n_elems)
                nrows = int(math.ceil(n_elems / ncols))
                fig, axes = plt.subplots(
                    nrows,
                    ncols,
                    figsize=(4.2 * ncols, max(3.2, 3.0 * nrows)),
                    squeeze=False,
                )
                axes_flat = axes.ravel()
                for idx in range(n_elems):
                    self._draw_per_element_pair(
                        ax=axes_flat[idx],
                        idx=idx,
                        ref_arr=ref_arr,
                        pred_arr=pred_arr,
                        elem_labels=elem_labels,
                        elem_metrics=elem_metrics,
                        is_circ=is_circ,
                        unit=unit,
                        xlabel=xlabel,
                        n_bins=n_bins,
                    )
                for idx in range(n_elems, len(axes_flat)):
                    axes_flat[idx].axis("off")

                fig.suptitle(
                    f"{title} — Per Element ({species_label}, n={n_elems})",
                    fontsize=12,
                )
                fig.tight_layout()
                self.log_image(fig, f"per_element_{coord_key}_overlay")
                plt.close(fig)

            if layout in ("files", "both"):
                subpath = os.path.join("per_element", coord_key)
                os.makedirs(os.path.join(self.outpath, subpath), exist_ok=True)
                for idx in range(n_elems):
                    fig, ax = plt.subplots(figsize=(6.0, 4.2))
                    self._draw_per_element_pair(
                        ax=ax,
                        idx=idx,
                        ref_arr=ref_arr,
                        pred_arr=pred_arr,
                        elem_labels=elem_labels,
                        elem_metrics=elem_metrics,
                        is_circ=is_circ,
                        unit=unit,
                        xlabel=xlabel,
                        n_bins=n_bins,
                    )
                    ax.legend(loc="upper left", fontsize=8)
                    fig.tight_layout()
                    safe_lbl = (
                        elem_labels[idx]
                        .lower()
                        .replace(" ", "_")
                        .replace("(", "")
                        .replace(")", "")
                    )
                    self.log_image(fig, f"{idx:02d}_{safe_lbl}", subpath=subpath)
                    plt.close(fig)

    def _plot_one_view_summary(
        self,
        per_element_metrics: Dict[str, List[Dict[str, Any]]],
        aggregated: Dict[str, Dict[str, float]],
        species_label: str,
        n_rollout_frames: int,
    ) -> None:
        """Render single one-view evaluation dashboard aggregating all individual topology elements."""
        fig = plt.figure(figsize=(18, 9.5))
        gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0], hspace=0.45, wspace=0.45)

        top_axes = [
            fig.add_subplot(gs[0, 0:2]),
            fig.add_subplot(gs[0, 2:4]),
            fig.add_subplot(gs[0, 4:6]),
        ]
        ax_sim = fig.add_subplot(gs[1, 0:3])
        ax_w1 = fig.add_subplot(gs[1, 3:6])

        # --- Top row: per-element JS similarity bar charts ---
        family_js_lists: List[Tuple[str, List[float]]] = []
        family_ks_lists: List[Tuple[str, List[float]]] = []
        for ax, (coord_key, _, _, _) in zip(top_axes, self._COORD_SPECS):
            elems = per_element_metrics.get(coord_key, [])
            if not elems:
                ax.set_title(f"{coord_key.capitalize()} (no data)")
                ax.axis("off")
                continue

            scores = [float(e["js_sim"]) for e in elems]
            ks_scores = [float(e["ks_sim"]) for e in elems]
            plot_scores = [s if np.isfinite(s) else 0.0 for s in scores]
            short_labels = [
                e["label"].replace("Bond ", "B").replace("Angle ", "A").replace("Dihedral ", "D")
                for e in elems
            ]
            family_js_lists.append((coord_key.capitalize(), [s for s in scores if np.isfinite(s)]))
            family_ks_lists.append((coord_key.capitalize(), [s for s in ks_scores if np.isfinite(s)]))

            bar_colors = [
                "lightgray"
                if not np.isfinite(s)
                else ("seagreen" if s >= 0.85 else ("darkorange" if s >= 0.65 else "crimson"))
                for s in scores
            ]
            x_pos = np.arange(len(elems))
            ax.bar(x_pos, plot_scores, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.85)
            mean_s = aggregated.get(coord_key, {}).get("mean_js_sim", float("nan"))
            if np.isfinite(mean_s):
                ax.axhline(
                    mean_s,
                    color="navy",
                    linestyle="--",
                    linewidth=1.3,
                    label=f"mean = {mean_s:.3f}",
                )
            ax.set_ylim(0.0, 1.08)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(
                short_labels,
                rotation=45 if len(elems) > 6 else 25,
                ha="right",
                fontsize=7 if len(elems) > 12 else 8,
            )
            ax.set_ylabel(r"JS Similarity $1 - \sqrt{\mathrm{JSD}/\ln 2}$")
            ax.set_title(f"Per-Element {coord_key.capitalize()} Similarity (n={len(elems)})", fontsize=10.5)
            ax.grid(True, axis="y", linestyle="--", alpha=0.3)
            ax.legend(loc="lower right", fontsize=8)

        # --- Bottom-left: Unified [0, 1] similarity distribution across families ---
        all_js = [v for _, lst in family_js_lists for v in lst]
        all_ks = [v for _, lst in family_ks_lists for v in lst]
        if family_js_lists:
            box_labels = [name for name, _ in family_js_lists] + ["Overall"]
            js_groups = [lst for _, lst in family_js_lists] + [all_js]
            ks_groups = [lst for _, lst in family_ks_lists] + [all_ks]
            x_base = np.arange(1, len(box_labels) + 1)

            bp_js = ax_sim.boxplot(
                js_groups,
                positions=x_base - 0.16,
                widths=0.28,
                patch_artist=True,
                showfliers=True,
                flierprops=dict(marker="o", markersize=3.5, alpha=0.6),
            )
            for patch in bp_js["boxes"]:
                patch.set_facecolor("steelblue")
                patch.set_alpha(0.65)

            bp_ks = ax_sim.boxplot(
                ks_groups,
                positions=x_base + 0.16,
                widths=0.28,
                patch_artist=True,
                showfliers=True,
                flierprops=dict(marker="s", markersize=3.5, alpha=0.6),
            )
            for patch in bp_ks["boxes"]:
                patch.set_facecolor("mediumpurple")
                patch.set_alpha(0.65)

            # Plot mean markers & legend proxies
            js_means = [float(np.mean(g)) if g else float("nan") for g in js_groups]
            ks_means = [float(np.mean(g)) if g else float("nan") for g in ks_groups]
            ax_sim.scatter(
                x_base - 0.16, js_means, color="navy", marker="D", s=32, zorder=5,
                label=r"JS Similarity $1 - \sqrt{\mathrm{JSD}/\ln 2}$ (mean)",
            )
            ax_sim.scatter(
                x_base + 0.16, ks_means, color="indigo", marker="^", s=36, zorder=5,
                label=r"KS Similarity $1 - \mathrm{KS}$ (mean)",
            )
            ax_sim.set_xticks(x_base)
            ax_sim.set_xticklabels(box_labels, fontsize=9.5)
            ax_sim.set_ylim(0.0, 1.08)
            ax_sim.set_ylabel("Similarity Score (1.0 = identical)")
            ax_sim.set_title("Aggregated Topological Similarity by Family", fontsize=11)
            ax_sim.grid(True, axis="y", linestyle="--", alpha=0.3)
            ax_sim.legend(loc="lower left", fontsize=8.5)

        # --- Bottom-right: Physical W1 error summary + one-view scorecard ---
        w1_names: List[str] = []
        w1_means: List[float] = []
        w1_maxes: List[float] = []
        scorecard_lines = [
            f"Species: {species_label} | Rollout: {n_rollout_frames} steps",
            f"Overall JS-Sim = {aggregated.get('overall', {}).get('overall_js_sim', float('nan')):.4f} "
            f"(min = {aggregated.get('overall', {}).get('overall_min_js_sim', float('nan')):.4f})",
            f"Overall KS-Sim = {aggregated.get('overall', {}).get('overall_ks_sim', float('nan')):.4f}",
            "-" * 42,
        ]
        for coord_key, xlabel, _, is_circ in self._COORD_SPECS:
            if coord_key not in aggregated:
                continue
            agg = aggregated[coord_key]
            unit = "rad" if ("rad" in xlabel) else "Å"
            tag = f"{coord_key.capitalize()}\n({unit})"
            w1_names.append(tag)
            w1_means.append(agg["mean_w1"])
            w1_maxes.append(agg["max_w1"])
            w1_lbl = "Circ-W1" if is_circ else "W1"
            scorecard_lines.append(
                f"{coord_key.capitalize():10s}: JS={agg['mean_js_sim']:.3f} | "
                f"{w1_lbl} mean={agg['mean_w1']:.4f}, max={agg['max_w1']:.4f} {unit}"
            )

        if w1_names:
            x_w = np.arange(len(w1_names))
            bar_w = 0.34
            ax_w1.bar(
                x_w - bar_w / 2,
                w1_means,
                width=bar_w,
                color="teal",
                edgecolor="black",
                alpha=0.8,
                label="Mean W1 across elements",
            )
            ax_w1.bar(
                x_w + bar_w / 2,
                w1_maxes,
                width=bar_w,
                color="salmon",
                edgecolor="black",
                alpha=0.8,
                label="Worst-element W1 (max)",
            )
            ax_w1.set_xticks(x_w)
            ax_w1.set_xticklabels(w1_names, fontsize=9.5)
            ax_w1.set_ylabel("Wasserstein-1 Distance (native units)")
            ax_w1.set_title("Per-Family Physical W1 Error & Summary Scorecard", fontsize=11)
            ax_w1.grid(True, axis="y", linestyle="--", alpha=0.3)
            ax_w1.legend(loc="upper left", fontsize=8.5)
            ax_w1.text(
                0.98,
                0.97,
                "\n".join(scorecard_lines),
                transform=ax_w1.transAxes,
                ha="right",
                va="top",
                fontsize=7.8,
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.90),
            )

        fig.suptitle(
            f"One-View Long-Rollout Topological Evaluation Summary ({species_label})",
            fontsize=13.5,
            fontweight="bold",
        )
        self.log_image(fig, "geometry_evaluation_summary")
        plt.close(fig)

    def _plot_distribution_overlay(
        self,
        pred_geom: Dict[str, np.ndarray],
        refs: Dict[str, Dict[str, np.ndarray]],
        metrics_by_ref: Dict[str, Dict[str, Dict[str, float]]],
        primary_ref_key: str,
        species_label: str,
    ) -> None:
        """Render 1x3 overlay histograms of Reference MD vs. Predicted Rollout."""
        n_bins = int(self.n_bins or 60)
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))

        for ax, (coord_key, xlabel, title, is_circ) in zip(axes, self._COORD_SPECS):
            pred_arr = pred_geom.get(coord_key)
            if pred_arr is None:
                ax.set_title(f"{title} (unavailable)")
                continue
            p_flat = pred_arr.ravel()
            p_flat = p_flat[np.isfinite(p_flat)]
            if is_circ:
                p_flat = np.mod(p_flat + np.pi, 2.0 * np.pi) - np.pi

            ref_series: List[Tuple[str, np.ndarray]] = []
            for r_key, r_dict in refs.items():
                if coord_key in r_dict:
                    r_flat = r_dict[coord_key].ravel()
                    r_flat = r_flat[np.isfinite(r_flat)]
                    if is_circ:
                        r_flat = np.mod(r_flat + np.pi, 2.0 * np.pi) - np.pi
                    if r_flat.size > 0:
                        ref_series.append((r_key, r_flat))

            if p_flat.size == 0 or not ref_series:
                ax.set_title(f"{title} (no finite values)")
                continue

            if is_circ:
                val_range = (-np.pi, np.pi)
            else:
                all_v = np.concatenate([p_flat] + [rv for _, rv in ref_series])
                lo, hi = float(np.percentile(all_v, 0.2)), float(np.percentile(all_v, 99.8))
                if hi <= lo:
                    lo, hi = float(np.min(all_v)), float(np.max(all_v))
                if hi <= lo:
                    lo, hi = lo - 0.1, hi + 0.1
                pad = 0.05 * (hi - lo)
                val_range = (lo - pad, hi + pad)

            for r_key, r_flat in ref_series:
                if r_key == "raw_topology":
                    ax.hist(
                        r_flat,
                        bins=n_bins,
                        range=val_range,
                        density=True,
                        color="steelblue",
                        alpha=0.35,
                        label="Reference MD (raw)",
                    )
                    ax.hist(
                        r_flat,
                        bins=n_bins,
                        range=val_range,
                        density=True,
                        histtype="step",
                        color="steelblue",
                        linewidth=1.5,
                    )
                else:
                    is_primary_only = len(ref_series) == 1
                    ax.hist(
                        r_flat,
                        bins=n_bins,
                        range=val_range,
                        density=True,
                        color="seagreen",
                        alpha=0.30 if is_primary_only else 0.0,
                        histtype="stepfilled" if is_primary_only else "step",
                        linestyle="-" if is_primary_only else "--",
                        linewidth=1.5,
                        label="Reference MD (decoded)",
                    )

            ax.hist(
                p_flat,
                bins=n_bins,
                range=val_range,
                density=True,
                histtype="step",
                color="crimson",
                linewidth=1.8,
                label=f"Rollout pred (n={pred_arr.shape[0]})",
            )

            m = metrics_by_ref.get(primary_ref_key, {}).get(coord_key)
            if m is not None:
                w1_name = "Circ W1" if is_circ else "W1"
                unit = " rad" if ("rad" in xlabel) else " Å"
                box_txt = (
                    f"{w1_name} = {m['w1']:.4f}{unit}\n"
                    f"JSD = {m['jsd']:.4f}\n"
                    f"KS = {m['ks']:.4f}\n"
                    f"std ratio = {m['std_ratio']:.2f}"
                )
                ax.text(
                    0.97,
                    0.95,
                    box_txt,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88),
                )

            if is_circ:
                ax.set_xlim(-np.pi, np.pi)
                ax.set_xticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
                ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Density")
            ax.set_title(title)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)

        fig.suptitle(
            f"Long-Rollout vs. Reference MD Geometry Distributions ({species_label})",
            fontsize=12,
        )
        fig.tight_layout()
        self.log_image(fig, "geometry_distributions_overlay")
        plt.close(fig)

    def _plot_rollout_drift(
        self,
        pred_geom: Dict[str, np.ndarray],
        ref_geom: Dict[str, np.ndarray],
        species_label: str,
    ) -> Dict[str, List[float]]:
        """Split the rollout into contiguous temporal windows and plot distribution drift."""
        n_win = max(1, int(self.n_drift_windows or 3))
        n_bins = int(self.n_bins or 60)
        window_colors = ["tab:orange", "tab:green", "crimson", "tab:purple", "tab:brown"]
        drift_w1: Dict[str, List[float]] = {}

        fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
        for ax, (coord_key, xlabel, title, is_circ) in zip(axes, self._COORD_SPECS):
            pred_arr = pred_geom.get(coord_key)
            ref_arr = ref_geom.get(coord_key)
            if pred_arr is None or ref_arr is None or pred_arr.shape[0] < n_win:
                ax.set_title(f"{title} Drift (unavailable)")
                continue

            r_flat = ref_arr.ravel()
            r_flat = r_flat[np.isfinite(r_flat)]
            if is_circ:
                r_flat = np.mod(r_flat + np.pi, 2.0 * np.pi) - np.pi
            if r_flat.size == 0:
                continue

            p_all = pred_arr.ravel()
            p_all = p_all[np.isfinite(p_all)]
            if is_circ:
                val_range = (-np.pi, np.pi)
            else:
                both = np.concatenate([r_flat, p_all]) if p_all.size > 0 else r_flat
                lo, hi = float(np.percentile(both, 0.2)), float(np.percentile(both, 99.8))
                if hi <= lo:
                    lo, hi = lo - 0.1, hi + 0.1
                pad = 0.05 * (hi - lo)
                val_range = (lo - pad, hi + pad)

            ax.hist(
                r_flat,
                bins=n_bins,
                range=val_range,
                density=True,
                color="steelblue",
                alpha=0.30,
                label="Reference MD",
            )

            edges = np.linspace(0, pred_arr.shape[0], num=n_win + 1, dtype=int)
            win_w1s: List[float] = []
            for w_i in range(n_win):
                s_i, e_i = int(edges[w_i]), int(edges[w_i + 1])
                w_vals = pred_arr[s_i:e_i].ravel()
                w_vals = w_vals[np.isfinite(w_vals)]
                if is_circ:
                    w_vals = np.mod(w_vals + np.pi, 2.0 * np.pi) - np.pi
                if w_vals.size == 0:
                    win_w1s.append(float("nan"))
                    continue
                w1_val = (
                    circular_wasserstein_1d(r_flat, w_vals)
                    if is_circ
                    else float(wasserstein_distance(r_flat, w_vals))
                )
                win_w1s.append(w1_val)
                self.set_metric(f"geom_{coord_key}_drift_w1_win{w_i}", w1_val)
                ax.hist(
                    w_vals,
                    bins=n_bins,
                    range=val_range,
                    density=True,
                    histtype="step",
                    color=window_colors[w_i % len(window_colors)],
                    linewidth=1.5,
                    label=f"steps {s_i}-{e_i} (W1={w1_val:.3f})",
                )
            drift_w1[coord_key] = win_w1s

            if is_circ:
                ax.set_xlim(-np.pi, np.pi)
                ax.set_xticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
                ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Density")
            ax.set_title(f"{title} — Temporal Drift")
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)

        fig.suptitle(
            f"Rollout Geometry Stability Across Time Windows ({species_label})",
            fontsize=12,
        )
        fig.tight_layout()
        self.log_image(fig, "geometry_rollout_drift")
        plt.close(fig)
        return drift_w1

    # ------------------------------------------------------------------
    # Main Plot Entry Point
    # ------------------------------------------------------------------

    def plot(
        self,
        data: Any,
        latent: Any,
        pred: Any,
        labels: Any,
        meta: Any,
    ) -> None:
        """Decode rollout predictions, compare against reference MD geometry, and log metrics."""
        # Execute any base TimeseriesSimplePlotter selections/callbacks if configured
        super().plot(data=data, latent=latent, pred=pred, labels=labels, meta=meta)

        if pred is None or self.embedding_model is None:
            self.log_warn(
                "GeometryDistributionPlotter requires both predictions and an embedding_model."
            )
            return

        raw_sids = self._extract_species_ids(data=data, labels=labels, meta=meta)
        if raw_sids is None and self.datamodule is not None and hasattr(self.datamodule, "get_species_ids"):
            dm_sids = self.datamodule.get_species_ids()
            if len(dm_sids) == 1:
                raw_sids = np.array([int(dm_sids[0])], dtype=np.int64)

        species_label = "all"
        uniq_sids = np.array([], dtype=np.int64)
        name_map: Dict[int, str] = {}
        if raw_sids is not None and len(raw_sids) > 0:
            uniq_sids = np.unique(raw_sids)
            name_map = self._resolve_species_name_map(uniq_sids)
            species_label = ", ".join(name_map[int(s)] for s in uniq_sids)

        primary_sid: Optional[int] = None
        is_pooled_multispecies = False
        if len(uniq_sids) == 1:
            primary_sid = int(uniq_sids[0])
        elif len(uniq_sids) > 1:
            is_pooled_multispecies = True

        expected_cache_key = self._pred_decode_cache_key(pred, raw_sids)
        cached_decoded = getattr(self, "_last_decoded_pred", None)
        if (
            cached_decoded is not None
            and getattr(self, "_last_decoded_pred_key", None) == expected_cache_key
        ):
            decoded_pred = cached_decoded
        else:
            decoded_pred = self._decode_predictions(pred, species_ids=raw_sids)
        pred_geom = self._extract_geometry_from_decoded(decoded_pred)
        if not pred_geom:
            self.log_warn(
                "GeometryDistributionPlotter: decoded predictions did not contain "
                "bond_dist / angle / dihedral keys."
            )
            return

        refs = self._get_references(
            fallback_species_ids=raw_sids, target_species_id=primary_sid
        )
        if not refs:
            return

        primary_ref_key = (
            "raw_topology" if "raw_topology" in refs else next(iter(refs.keys()))
        )

        aligned_pred_geom = pred_geom
        selected_auto_idx = 0
        if (
            self.align_automorphisms
            and primary_ref_key == "raw_topology"
            and not is_pooled_multispecies
        ):
            aligned_pred_geom, selected_auto_idx = self._align_pred_by_automorphism(
                pred_geom=pred_geom,
                ref_geom=refs[primary_ref_key],
                species_id=primary_sid,
            )
        elif is_pooled_multispecies and self.align_automorphisms:
            self.log_info(
                "GeometryDistributionPlotter: multiple species present in predictions "
                f"({species_label}); skipping pooled automorphism alignment and "
                "evaluating each species with its own topology and automorphisms."
            )

        metrics_by_ref: Dict[str, Dict[str, Dict[str, float]]] = {}
        for r_key, r_geom in refs.items():
            metrics_by_ref[r_key] = {}
            prefix = "" if r_key == primary_ref_key else f"{r_key}_"
            p_eval = aligned_pred_geom if r_key == "raw_topology" else pred_geom
            for coord_key, _, _, is_circ in self._COORD_SPECS:
                if coord_key not in p_eval or coord_key not in r_geom:
                    continue
                m = self._compute_coord_metrics(
                    r_geom[coord_key], p_eval[coord_key], is_circular=is_circ
                )
                metrics_by_ref[r_key][coord_key] = m
                for stat_name, val in m.items():
                    self.set_metric(f"geom_{prefix}{coord_key}_{stat_name}", val)

        self._plot_distribution_overlay(
            pred_geom=aligned_pred_geom,
            refs=refs,
            metrics_by_ref=metrics_by_ref,
            primary_ref_key=primary_ref_key,
            species_label=species_label,
        )
        drift_w1 = self._plot_rollout_drift(
            pred_geom=aligned_pred_geom,
            ref_geom=refs[primary_ref_key],
            species_label=species_label,
        )

        n_rollout_frames = int(next(iter(aligned_pred_geom.values())).shape[0])
        aligned_arrays, per_element_metrics, aggregated_metrics = (
            self._compute_per_element_evaluation(
                pred_geom=aligned_pred_geom,
                ref_geom=refs[primary_ref_key],
                species_id=primary_sid,
                skip_topology_labels=is_pooled_multispecies,
            )
        )
        if self.plot_per_element and aligned_arrays:
            self._plot_per_element_overlays(
                aligned_arrays=aligned_arrays,
                per_element_metrics=per_element_metrics,
                species_label=species_label,
            )
        if per_element_metrics:
            self._plot_one_view_summary(
                per_element_metrics=per_element_metrics,
                aggregated=aggregated_metrics,
                species_label=species_label,
                n_rollout_frames=n_rollout_frames,
            )

        per_species_summary: Dict[str, Any] = {}
        if is_pooled_multispecies and raw_sids is not None:
            aligned_sids = self._align_species_length(raw_sids, n_rollout_frames)
            for sid_val in uniq_sids:
                sid_int = int(sid_val)
                sp_mask = aligned_sids == sid_int
                n_sp_frames = int(np.sum(sp_mask))
                if n_sp_frames == 0:
                    continue
                sp_name = name_map.get(sid_int, f"species_{sid_int}")
                sp_pred_geom = {k: v[sp_mask] for k, v in pred_geom.items()}
                sp_refs = self._get_references(
                    fallback_species_ids=np.full(n_sp_frames, sid_int, dtype=np.int64),
                    target_species_id=sid_int,
                )
                if not sp_refs:
                    continue
                sp_primary_ref = (
                    "raw_topology"
                    if "raw_topology" in sp_refs
                    else next(iter(sp_refs.keys()))
                )
                sp_aligned_pred = sp_pred_geom
                sp_auto_idx = 0
                if self.align_automorphisms and sp_primary_ref == "raw_topology":
                    sp_aligned_pred, sp_auto_idx = self._align_pred_by_automorphism(
                        pred_geom=sp_pred_geom,
                        ref_geom=sp_refs[sp_primary_ref],
                        species_id=sid_int,
                    )
                sp_metrics_by_ref: Dict[str, Dict[str, Dict[str, float]]] = {}
                for r_key, r_geom in sp_refs.items():
                    sp_metrics_by_ref[r_key] = {}
                    r_pref = "" if r_key == sp_primary_ref else f"{r_key}_"
                    p_eval = sp_aligned_pred if r_key == "raw_topology" else sp_pred_geom
                    for coord_key, _, _, is_circ in self._COORD_SPECS:
                        if coord_key not in p_eval or coord_key not in r_geom:
                            continue
                        m = self._compute_coord_metrics(
                            r_geom[coord_key], p_eval[coord_key], is_circular=is_circ
                        )
                        sp_metrics_by_ref[r_key][coord_key] = m
                        for stat_name, val in m.items():
                            self.set_metric(
                                f"geom_{sp_name}_{r_pref}{coord_key}_{stat_name}", val
                            )
                _, sp_per_elem, sp_agg = self._compute_per_element_evaluation(
                    pred_geom=sp_aligned_pred,
                    ref_geom=sp_refs[sp_primary_ref],
                    species_id=sid_int,
                    skip_topology_labels=False,
                    metric_prefix=f"geom_{sp_name}_",
                )
                per_species_summary[sp_name] = {
                    "species_id": sid_int,
                    "n_rollout_frames": n_sp_frames,
                    "primary_reference": sp_primary_ref,
                    "selected_automorphism_index": sp_auto_idx,
                    "aggregated": sp_agg,
                    "per_element": sp_per_elem,
                    "metrics": sp_metrics_by_ref,
                }

        if self.save_metrics_json:
            def _sanitize_json(obj: Any) -> Any:
                if isinstance(obj, dict):
                    return {str(k): _sanitize_json(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return [_sanitize_json(v) for v in obj]
                if isinstance(obj, (float, np.floating)):
                    val = float(obj)
                    return val if math.isfinite(val) else None
                if isinstance(obj, np.integer):
                    return int(obj)
                return obj

            summary_payload: Dict[str, Any] = {
                "species": species_label,
                "primary_reference": primary_ref_key,
                "selected_automorphism_index": selected_auto_idx,
                "n_rollout_frames": n_rollout_frames,
                "aggregated": aggregated_metrics,
                "per_element": per_element_metrics,
                "pooled_metrics": metrics_by_ref,
                "metrics": metrics_by_ref,
                "drift_w1": drift_w1,
            }
            if per_species_summary:
                summary_payload["per_species"] = per_species_summary
            summary = _sanitize_json(summary_payload)
            out_json = os.path.join(self.outpath, "geometry_distribution_metrics.json")
            with open(out_json, "w") as f:
                json.dump(summary, f, indent=2, allow_nan=False)
            self.log_info(f"Saved geometry distribution metrics to {out_json}")
