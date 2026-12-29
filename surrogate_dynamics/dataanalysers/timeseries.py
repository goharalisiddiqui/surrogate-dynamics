import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from collective_encoder.dataanalysers.simple import SimpleDataAnalyser
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

from surrogate_dynamics.topology_utils import (
    deduplicate_symmetric_columns,
    resolve_species_atomic_numbers,
    resolve_species_topology_indices,
)


class TimeseriesDataAnalyser(SimpleDataAnalyser):
    """
    Data analyser for visualizing 3-D time-series datasets of shape
    ``(n_datapoints, sequence_length, n_features)`` (as well as 2-D ``COLVAR`` datasets).

    Inherits from :class:`~collective_encoder.dataanalysers.simple.SimpleDataAnalyser`
    (which subclasses :class:`~collective_encoder.dataanalysers.base.BaseDataAnalyser`
    and :class:`~collective_encoder.common.plotter.BasePlotter`).

    In addition to standard :class:`BasePlotter` 2-D scatter plots
    (``plots_2dscatter_cb``), correlation matrices (``correlations``), and
    ``transformed_values``, this analyser generates time-series visualizations
    via :meth:`_log_image`:
    1. **Sample Trajectory Line Plots** (``trajectories_<label>.png``):
       Plots ``n_samples`` time-series sequences of length ``sequence_length`` for
       each selected feature, marking ``input_chunk_length`` and
       ``output_chunk_length`` boundaries when present in ``datamodule_args``.
    2. **Flattened Time-Series Overview** (``timeseries_<label>.png``):
       Plots concatenated values across datapoints with alternating colors per
       sequence of length ``sequence_length``.
    3. **Feature / Label Distribution Histograms** (``histograms_<label>.png``):
       Plots distribution histograms annotated with mean, std, min, and max.
    """

    _IDENTIFIER = "TIMESERIES"
    _COMPATIBLE_DATASET_TYPES = ["TIMESERIES", "DARTS_TIMESERIES", "COLVAR", "ATOMISTIC_DARTS"]
    _OPTIONAL_ARGS = SimpleDataAnalyser._OPTIONAL_ARGS | {
        "n_samples": 5,
        "max_features": 10,
        "plot_trajectories": True,
        "plot_timeseries": True,
        "plot_histograms": True,
        "plot_temporal_diagnostics": False,
        "plot_latent_embedding": False,
        "plot_species_pc_trajectories": False,
        "plot_variance_spectrum": False,
        "plot_scale_audit": False,
        "species_names": None,
        "n_pcs": 3,
        "n_embedding_trajectories": 3,
        "max_embedding_points": 6000,
        "embedding_method": "pca",
    }

    plot_correlation = SimpleDataAnalyser._plot_correlation

    def after_correlation_matrix(
        self,
        corr: Dict[str, Any],
        corr_matrix: np.ndarray,
        fig: plt.Figure,
        axes: np.ndarray,
    ) -> None:
        prev = corr.get("name", f"correlation_{corr['x']}_{corr['y']}")
        if getattr(self, "label", ""):
            corr["name"] = f"{prev}_{self.label}"

    def parse_data(
        self, data: Any
    ) -> Tuple[Union[np.ndarray, Dict[str, np.ndarray]], Union[np.ndarray, Dict[str, np.ndarray]]]:
        """
        Extract and reshape ``(datapoints, labelpoints)`` from a ``TIMESERIES``
        (or ``COLVAR``) dataset so that:
        - ``self._traj_array`` retains the 3-D ``(n_datapoints, sequence_length, n_features)``
          structure for sample trajectory plotting.
        - Returned ``datapoints`` is a 2-D array of shape
          ``(n_datapoints * sequence_length, n_features)`` compatible with
          :meth:`BasePlotter._parse_selection`.
        - Returned ``labelpoints`` is a 2-D array repeated across ``sequence_length``
          when labels are per-sequence ``(n_datapoints, n_labels)``, so selected
          labels and features share the same 1-D length in ``self.vals``.
        """
        self._traj_array = None
        datapoints, labelpoints = data.get_data()
        arr = np.asarray(datapoints)
        if arr.ndim == 2:
            seq_len = self._resolve_sequence_length(default=1)
            if seq_len > 1 and len(arr) >= seq_len and len(arr) % seq_len == 0:
                self._traj_array = arr.reshape(-1, seq_len, arr.shape[-1])
            else:
                self._traj_array = arr[:, np.newaxis, :]
            datapoints_2d = arr
        elif arr.ndim == 3:
            self._traj_array = arr
            n_dp, seq_len, n_feat = arr.shape
            datapoints_2d = arr.reshape(n_dp * seq_len, n_feat)
        else:
            self.raise_error(
                f"Expected 2-D or 3-D datapoints array from dataset.get_data(), got shape {arr.shape}."
            )

        lbl_arr = np.asarray(labelpoints)
        if lbl_arr.ndim == 1:
            lbl_arr = lbl_arr[:, np.newaxis]
        elif lbl_arr.ndim == 3:
            lbl_arr = lbl_arr.reshape(-1, lbl_arr.shape[-1])

        dict_slices = getattr(data, "dict_label_slices", None)
        dict_total_w = int(getattr(data, "dict_label_total_width", 0) or 0)
        has_dict_slices = (
            isinstance(dict_slices, dict) and bool(dict_slices) and dict_total_w > 0
        )

        # Distinguish per-frame flattened labels from true per-sequence labels:
        # - dict_label_slices flattened across seq_len -> unpacked below
        # - non-dict per-frame flattened labels (width == seq_len * n_lbl_names) -> reshape
        # - true per-sequence labels -> repeat across seq_len
        if (
            self._traj_array.ndim == 3
            and self._traj_array.shape[1] > 1
            and len(lbl_arr) == self._traj_array.shape[0]
            and len(datapoints_2d) == self._traj_array.shape[0] * self._traj_array.shape[1]
        ):
            n_seq_dim = int(self._traj_array.shape[0])
            seq_len_dim = int(self._traj_array.shape[1])
            dm_lbl_names = getattr(self, "datamodule_labels_list", None)
            n_lbl_names = (
                len(dm_lbl_names)
                if isinstance(dm_lbl_names, (list, tuple))
                else 0
            )
            is_flat_dict = (
                has_dict_slices
                and lbl_arr.ndim == 2
                and lbl_arr.shape[1] == seq_len_dim * dict_total_w
            )
            is_flat_per_frame = (
                not has_dict_slices
                and lbl_arr.ndim == 2
                and n_lbl_names > 0
                and lbl_arr.shape[1] == seq_len_dim * n_lbl_names
            )
            if is_flat_per_frame:
                lbl_arr = lbl_arr.reshape(n_seq_dim * seq_len_dim, n_lbl_names)
            elif not is_flat_dict:
                lbl_arr = np.repeat(lbl_arr, seq_len_dim, axis=0)

        self._species_ids = self._extract_species_ids(
            data, n_sequences=int(self._traj_array.shape[0])
        )
        self._species_names_map = self._resolve_species_names(self._species_ids)
        self._embedding_model = getattr(data, "embedding_model", None)

        if (
            has_dict_slices
            and lbl_arr.size > 0
            and (
                (lbl_arr.ndim == 2 and lbl_arr.shape[1] == dict_total_w)
                or lbl_arr.size % dict_total_w == 0
            )
        ):
            lbl_2d = (
                lbl_arr
                if (lbl_arr.ndim == 2 and lbl_arr.shape[1] == dict_total_w)
                else lbl_arr.reshape(-1, dict_total_w)
            )
            labelpoints_out: Union[np.ndarray, Dict[str, np.ndarray]] = {
                k: lbl_2d[:, s:e] for k, (s, e) in dict_slices.items()
            }
            return datapoints_2d, labelpoints_out

        return datapoints_2d, lbl_arr

    def _extract_species_ids(
        self, data: Any, n_sequences: int
    ) -> Optional[np.ndarray]:
        """Extract per-sequence integer species IDs from ``data`` when available.

        Parameters
        ----------
        data : Any
            Dataset split passed to :meth:`write_data`.
        n_sequences : int
            Number of sequences in ``self._traj_array``.

        Returns
        -------
        numpy.ndarray or None
            1-D integer array of shape ``(n_sequences,)`` when species metadata
            is available, otherwise ``None``.
        """
        samples = getattr(data, "samples", None)
        if isinstance(samples, list) and len(samples) == n_sequences:
            if len(samples) > 0 and isinstance(samples[0], dict) and "species_id" in samples[0]:
                sids = []
                for s in samples:
                    raw = s.get("species_id")
                    if raw is None:
                        sids.append(0)
                    elif hasattr(raw, "item"):
                        sids.append(int(raw.item()))
                    else:
                        sids.append(int(raw))
                return np.asarray(sids, dtype=np.int64)

        dm_args = self.datamodule_args or {}
        has_multi_readers = isinstance(dm_args.get("datareaders"), list) and len(
            dm_args["datareaders"]
        ) > 1
        static_cov = getattr(data, "static_covariates", None)
        if has_multi_readers and static_cov is not None:
            sc_arr = np.asarray(static_cov, dtype=np.float64)
            if sc_arr.ndim == 2 and len(sc_arr) == n_sequences and sc_arr.shape[1] >= 1:
                ds_args = dm_args.get("dataset_args") or {}
                encoding = str(
                    getattr(data, "species_covariate_encoding", None)
                    or ds_args.get("species_covariate_encoding", "")
                ).strip().lower()
                n_sp_cfg = getattr(data, "num_species", None) or ds_args.get("num_species")
                is_onehot_enc = encoding in ("onehot", "one_hot", "one-hot")
                if not is_onehot_enc and sc_arr.shape[1] > 1:
                    is_binary = np.all((sc_arr == 0.0) | (sc_arr == 1.0))
                    row_sums_one = np.allclose(sc_arr.sum(axis=1), 1.0)
                    is_onehot_enc = bool(is_binary and row_sums_one)
                if is_onehot_enc:
                    if n_sp_cfg is not None and 1 <= int(n_sp_cfg) <= sc_arr.shape[1]:
                        oh_block = sc_arr[:, -int(n_sp_cfg) :]
                    else:
                        oh_block = sc_arr
                    return np.argmax(oh_block, axis=-1).astype(np.int64)
                return np.rint(sc_arr[:, -1]).astype(np.int64)

        return None

    def _resolve_species_names(
        self, species_ids: Optional[np.ndarray]
    ) -> Dict[int, str]:
        """Build a mapping from integer ``species_id`` to display name.

        Auto-discovers names from ``datamodule_args['datareaders']`` and applies
        any explicit overrides provided in ``self.species_names``.

        Parameters
        ----------
        species_ids : numpy.ndarray or None
            Per-sequence integer species IDs, or ``None`` for single-species data.

        Returns
        -------
        dict of int to str
            Mapping from each species ID to a human-readable label.
        """
        names: Dict[int, str] = {}
        dm_args = self.datamodule_args or {}
        datareaders = dm_args.get("datareaders")
        if isinstance(datareaders, list):
            for idx, entry in enumerate(datareaders):
                if isinstance(entry, dict):
                    sid = int(entry.get("species_id", idx))
                    name = entry.get("name") or f"species_{sid}"
                    names[sid] = str(name)

        if isinstance(self.species_names, dict):
            for k, v in self.species_names.items():
                names[int(k)] = str(v)

        if species_ids is not None:
            for sid in np.unique(species_ids):
                sid_int = int(sid)
                names.setdefault(sid_int, f"species_{sid_int}")
        elif not names:
            names[0] = "all"

        return names

    def _resolve_chunk_lengths(self) -> Tuple[Optional[int], Optional[int], int]:
        """Resolve ``(context_length, prediction_length, n_seq_per_sample)`` from config.

        Checks both top-level ``datamodule_args`` keys (``input_chunk_length`` /
        ``context_length``) and nested ``dataset_args`` so ``ATOMISTIC_DARTS``
        datasets render context/prediction split markers accurately.

        Returns
        -------
        tuple of (int or None, int or None, int)
            ``(input_chunk_length, output_chunk_length, n_seq_per_sample)``.
        """
        dm_args = self.datamodule_args or {}
        ds_args = dm_args.get("dataset_args") or {}

        input_chunk = (
            dm_args.get("input_chunk_length")
            or dm_args.get("context_length")
            or ds_args.get("context_length")
        )
        output_chunk = (
            dm_args.get("output_chunk_length")
            or dm_args.get("prediction_length")
            or ds_args.get("prediction_length")
        )
        n_seq = int(dm_args.get("n_seq_per_sample") or 1)
        return (
            int(input_chunk) if input_chunk is not None else None,
            int(output_chunk) if output_chunk is not None else None,
            n_seq,
        )

    def _get_species_groups(
        self, n_sequences: int
    ) -> Tuple[np.ndarray, List[int], Dict[int, str]]:
        """Return ``(species_ids, unique_species_list, species_names_map)`` with single-species fallback.

        Parameters
        ----------
        n_sequences : int
            Total number of sequences in the current split.

        Returns
        -------
        tuple of (numpy.ndarray, list of int, dict of int to str)
            Species ID array of shape ``(n_sequences,)``, sorted unique species
            IDs, and species label mapping.
        """
        sids = getattr(self, "_species_ids", None)
        names = getattr(self, "_species_names_map", None) or {}
        if sids is None or len(sids) != n_sequences:
            sids = np.zeros(n_sequences, dtype=np.int64)
            names = {0: names.get(0, "all")}
        uniq = [int(s) for s in np.unique(sids)]
        for s in uniq:
            names.setdefault(s, f"species_{s}")
        return sids, uniq, names

    @staticmethod
    def _species_palette(n_species: int) -> List[Any]:
        """Return a distinct matplotlib color palette for ``n_species`` groups."""
        cmap = plt.get_cmap("tab10" if n_species <= 10 else "tab20")
        return [cmap(i % cmap.N) for i in range(max(1, n_species))]

    def _resolve_sequence_length(self, default: int = 1) -> int:
        """
        Determine sequence length from ``self._traj_array`` or ``datamodule_args``.
        """
        if hasattr(self, "_traj_array") and self._traj_array is not None and self._traj_array.ndim == 3:
            if self._traj_array.shape[1] > 1:
                return int(self._traj_array.shape[1])

        dm_args = self.datamodule_args or {}
        if dm_args.get("sequence_length") is not None:
            return int(dm_args["sequence_length"])
        in_chunk = dm_args.get("input_chunk_length")
        out_chunk = dm_args.get("output_chunk_length")
        if in_chunk is not None and out_chunk is not None:
            n_seq = dm_args.get("n_seq_per_sample", 1)
            return int(in_chunk) + int(out_chunk) * int(n_seq)
        return default

    def write_data(self, data: Any, label: str = "") -> None:
        """
        Parse selections (defaulting to the first ``max_features`` data channels
        when neither ``data_selection`` nor ``labels_selection`` is specified)
        and generate all configured plots.
        """
        if data is None or len(data) == 0:
            self.log_warn(f"No data available to analyse for split '{label}'.")
            return

        self.label = label
        datapoints, labelpoints = self.parse_data(data)

        orig_data_sel = self.data_selection
        if self.data_selection is None and self.labels_selection is None:
            n_features = datapoints.shape[1] if datapoints.ndim >= 2 else 1
            n_to_plot = (
                min(n_features, int(self.max_features))
                if self.max_features
                else n_features
            )
            self.data_selection = {f"feature_{i}": i for i in range(n_to_plot)}

        self._selected_data_map: Dict[str, int] = (
            {k: v for k, v in self.data_selection.items() if isinstance(v, int)}
            if isinstance(self.data_selection, dict)
            else {}
        )

        try:
            parsed_data = self._parse_selection(
                self.data_selection, datapoints, "data"
            )
            parsed_labels = self._parse_selection(
                self.labels_selection, labelpoints, "labels"
            )
        except Exception as e:
            self.log_exception(f"Error occurred while parsing selections: {e}")
            self.data_selection = orig_data_sel
            return

        try:
            all_names = list(parsed_labels.keys()) + list(parsed_data.keys())
            if len(all_names) == 0:
                self.log_exception(
                    "No labels, data found after parsing selections. Nothing to plot."
                )
                return

            if len(all_names) != len(set(all_names)):
                raise ValueError(
                    f"Duplicate names found in labels and data keys. "
                    f"All names must be unique. Found names: {all_names}"
                )
            self.vals = {**parsed_labels, **parsed_data}
            self.plot_vals()
            self._plot_configured_histograms(self.vals)
        finally:
            self.data_selection = orig_data_sel

    def plot_vals(self) -> None:
        """
        Execute standard :class:`BasePlotter` 2-D scatter & correlation plots
        followed by time-series trajectory, flattened series, and histogram plots.
        """
        super().plot_vals()

        if not hasattr(self, "vals") or not self.vals:
            return

        suffix = f"_{self.label}" if getattr(self, "label", "") else ""

        if (
            self.plot_trajectories
            and hasattr(self, "_traj_array")
            and self._traj_array is not None
            and self._traj_array.shape[1] > 1
            and getattr(self, "_selected_data_map", None)
        ):
            self._plot_sample_trajectories(
                self._traj_array, self._selected_data_map, suffix=suffix
            )

        if self.plot_timeseries:
            seq_len = self._resolve_sequence_length(default=1)
            self._plot_flattened_timeseries(self.vals, seq_len=seq_len, suffix=suffix)

        if self.plot_histograms:
            self._plot_histograms(self.vals, suffix=suffix)

        traj = getattr(self, "_traj_array", None)
        if traj is not None and traj.ndim == 3 and len(traj) > 0:
            if self.plot_temporal_diagnostics and traj.shape[1] > 1:
                self._plot_temporal_diagnostics(traj, suffix=suffix)
            if self.plot_latent_embedding and traj.shape[2] >= 2:
                self._plot_latent_embedding(traj, suffix=suffix)
            if self.plot_species_pc_trajectories and traj.shape[1] > 1:
                self._plot_species_pc_trajectories(traj, suffix=suffix)
            if self.plot_variance_spectrum and traj.shape[2] >= 1:
                self._plot_variance_spectrum(traj, suffix=suffix)
            if self.plot_scale_audit:
                self._plot_scale_audit(traj, suffix=suffix)

    def _plot_sample_trajectories(
        self,
        traj_array: np.ndarray,
        feature_map: Dict[str, int],
        suffix: str = "",
    ) -> None:
        """
        Plot ``n_samples`` time-series trajectories of length ``sequence_length``
        for each selected data feature.
        """
        n_total, seq_len, _ = traj_array.shape
        n_samples = min(int(self.n_samples), n_total)
        sample_indices = np.linspace(0, n_total - 1, num=n_samples, dtype=int)

        input_chunk, output_chunk, n_seq = self._resolve_chunk_lengths()

        n_feats = len(feature_map)
        fig, axes = plt.subplots(
            n_feats,
            1,
            figsize=(8, max(3, 2.5 * n_feats)),
            sharex=True,
            squeeze=False,
        )
        axes_flat = axes[:, 0]
        timesteps = np.arange(seq_len)

        for ax_idx, (feat_name, feat_idx) in enumerate(feature_map.items()):
            ax = axes_flat[ax_idx]
            for s_idx in sample_indices:
                ax.plot(
                    timesteps,
                    traj_array[s_idx, :, feat_idx],
                    alpha=0.8,
                    linewidth=1.2,
                    label=f"sample {s_idx}",
                )

            if input_chunk is not None and 0 < input_chunk < seq_len:
                ax.axvline(
                    input_chunk - 0.5,
                    color="black",
                    linestyle="--",
                    linewidth=1.0,
                    label="input/output split" if ax_idx == 0 else None,
                )
                ax.axvspan(0, input_chunk - 0.5, color="tab:blue", alpha=0.06)
                ax.axvspan(
                    input_chunk - 0.5, seq_len - 1, color="tab:orange", alpha=0.06
                )

                if output_chunk is not None and n_seq and n_seq > 1:
                    for step in range(1, n_seq):
                        boundary = input_chunk + step * output_chunk - 0.5
                        if boundary < seq_len - 1:
                            ax.axvline(
                                boundary,
                                color="gray",
                                linestyle=":",
                                linewidth=0.8,
                            )

            ax.set_ylabel(feat_name)
            ax.grid(True, linestyle="--", alpha=0.3)
            if ax_idx == 0:
                ax.legend(
                    loc="upper right", fontsize="small", ncol=min(n_samples + 1, 3)
                )

        axes_flat[-1].set_xlabel("Time step")
        title_label = getattr(self, "label", "")
        fig.suptitle(
            f"Sample Time-Series Trajectories ({title_label})"
            if title_label
            else "Sample Time-Series Trajectories",
            fontsize=11,
        )
        fig.tight_layout()
        self.log_image(fig, f"trajectories{suffix}")
        plt.close(fig)

    def _plot_flattened_timeseries(
        self,
        vals: Dict[str, np.ndarray],
        seq_len: int,
        suffix: str = "",
    ) -> None:
        """
        Plot concatenated 1-D values across datapoints with alternating colors per
        sequence of length ``seq_len``.
        """
        first_series = next(iter(vals.values()))
        total_points = len(first_series)

        if seq_len > 1:
            colors = ["red"] * seq_len + ["blue"] * seq_len
            colors = colors * (total_points // (2 * seq_len) + 1)
            colors = colors[:total_points]
        else:
            colors = "blue"

        n_vars = len(vals)
        fig, axes = plt.subplots(
            n_vars,
            1,
            figsize=(8, max(3, 2.2 * n_vars)),
            sharex=True,
            squeeze=False,
        )
        axes_flat = axes[:, 0]

        for i, (var_name, values) in enumerate(vals.items()):
            ax = axes_flat[i]
            arr_v = np.asarray(values, dtype=np.float64)
            if arr_v.ndim >= 2:
                arr_2d = arr_v.reshape(arr_v.shape[0], -1)
                if arr_2d.shape[1] == 1:
                    y_vals = arr_2d[:, 0]
                    y_label = var_name
                else:
                    has_finite = np.any(np.isfinite(arr_2d), axis=1)
                    y_vals = np.full(arr_2d.shape[0], np.nan, dtype=np.float64)
                    if np.any(has_finite):
                        y_vals[has_finite] = np.nanmean(arr_2d[has_finite], axis=1)
                    y_label = f"{var_name} (mean of {arr_2d.shape[1]})"
            else:
                y_vals = arr_v.reshape(-1)
                y_label = var_name
            c = colors[: len(y_vals)] if isinstance(colors, list) else colors
            ax.scatter(range(len(y_vals)), y_vals, marker="+", s=5, c=c)
            ax.set_ylabel(y_label)
            ax.grid(True, linestyle="--", alpha=0.3)

        axes_flat[-1].set_xlabel("Flattened time index")
        fig.tight_layout()
        self.log_image(fig, f"timeseries{suffix}")
        plt.close(fig)

    def _plot_histograms(
        self,
        vals: Dict[str, np.ndarray],
        suffix: str = "",
    ) -> None:
        """
        Plot distribution histograms with mean/std/min/max summary annotations.
        """
        n_vars = len(vals)
        fig, axes = plt.subplots(
            n_vars,
            1,
            figsize=(6, max(3, 2.2 * n_vars)),
            squeeze=False,
        )
        axes_flat = axes[:, 0]

        for i, (var_name, values) in enumerate(vals.items()):
            ax = axes_flat[i]
            finite_vals = values[np.isfinite(values)]
            if len(finite_vals) == 0:
                continue
            mean_val = float(np.mean(finite_vals))
            std_val = float(np.std(finite_vals))
            min_val = float(np.min(finite_vals))
            max_val = float(np.max(finite_vals))

            ax.hist(
                finite_vals,
                bins=50,
                color="steelblue",
                edgecolor="black",
                alpha=0.75,
                density=True,
            )
            ax.axvline(
                mean_val,
                color="crimson",
                linestyle="--",
                linewidth=1.2,
                label=f"mean={mean_val:.3g}",
            )
            stats_label = (
                f"mean={mean_val:.3g}, std={std_val:.3g}\n"
                f"min={min_val:.3g}, max={max_val:.3g}"
            )
            ax.text(
                0.98,
                0.92,
                stats_label,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
            )
            ax.set_xlabel(var_name)
            ax.set_ylabel("Density")
            ax.grid(True, linestyle="--", alpha=0.3)

        title_label = getattr(self, "label", "")
        fig.suptitle(
            f"Feature Distributions ({title_label})"
            if title_label
            else "Feature Distributions",
            fontsize=11,
        )
        fig.tight_layout()
        self.log_image(fig, f"histograms{suffix}")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Extended Multi-Species & Latent Trajectory Diagnostics (Plots 1-5)
    # ------------------------------------------------------------------

    def _plot_temporal_diagnostics(
        self,
        traj_array: np.ndarray,
        suffix: str = "",
    ) -> None:
        """Plot per-species lag-tau autocorrelation and 1-step jump norms (Plot 1).

        Verifies temporal contiguity and whether the forecast horizon matches
        the intrinsic autocorrelation timescale of each species.

        Parameters
        ----------
        traj_array : numpy.ndarray
            3-D trajectory array of shape ``(N, T, D)``.
        suffix : str, default=""
            Split suffix appended to saved image filename.
        """
        n_total, seq_len, _ = traj_array.shape
        sids, uniq_species, names = self._get_species_groups(n_total)
        colors = self._species_palette(len(uniq_species))
        _, output_chunk, _ = self._resolve_chunk_lengths()

        lags = np.arange(1, seq_len)
        fig, (ax_acf, ax_step) = plt.subplots(1, 2, figsize=(14, 5.2))

        step_distributions: List[np.ndarray] = []
        step_labels: List[str] = []
        step_colors: List[Any] = []

        for color, sid in zip(colors, uniq_species):
            sub = traj_array[sids == sid]  # (N_s, T, D)
            flat = sub.reshape(-1, sub.shape[-1])
            finite_rows = np.all(np.isfinite(flat), axis=1)
            if not finite_rows.any():
                continue
            flat_f = flat[finite_rows]
            mu = flat_f.mean(axis=0)
            var = flat_f.var(axis=0)
            active = var > 1e-12
            if not active.any():
                acf_vals = np.zeros(len(lags), dtype=np.float64)
            else:
                centered = sub[:, :, active] - mu[None, None, active]
                denom = var[active]
                acf_vals = np.empty(len(lags), dtype=np.float64)
                for idx, lag in enumerate(lags):
                    prod = centered[:, :-lag, :] * centered[:, lag:, :]
                    cov = np.nanmean(prod, axis=(0, 1))
                    acf_vals[idx] = float(np.nanmean(cov / denom))

            sp_name = names[sid]
            acf_1 = acf_vals[0] if len(acf_vals) > 0 else float("nan")
            ax_acf.plot(
                lags,
                acf_vals,
                marker="o",
                markersize=3,
                linewidth=1.5,
                color=color,
                label=f"{sp_name} (lag1={acf_1:.2f})",
            )

            diffs = np.diff(sub, axis=1)  # (N_s, T-1, D)
            step_norms = np.linalg.norm(diffs, axis=-1).ravel()
            step_norms = step_norms[np.isfinite(step_norms)]
            # Compare 1-step jump norm to species RMS distance from centroid
            spread = float(np.sqrt(np.mean(np.sum((flat_f - mu) ** 2, axis=-1))))
            med_step = float(np.median(step_norms)) if len(step_norms) > 0 else 0.0
            ratio = med_step / spread if spread > 1e-12 else 0.0
            step_distributions.append(step_norms if len(step_norms) > 0 else np.array([0.0]))
            step_labels.append(f"{sp_name}\n(r={ratio:.2f})")
            step_colors.append(color)

        ax_acf.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        if output_chunk is not None and 1 <= output_chunk < seq_len:
            ax_acf.axvline(
                output_chunk,
                color="black",
                linestyle="--",
                linewidth=1.1,
                label=f"horizon (lag={output_chunk})",
            )
        ax_acf.set_xlabel("Lag (time steps)")
        ax_acf.set_ylabel("Mean Autocorrelation ACF(lag)")
        ax_acf.set_title("Per-Species Latent Autocorrelation")
        ax_acf.set_ylim(-0.2, 1.05)
        ax_acf.grid(True, linestyle="--", alpha=0.3)
        ax_acf.legend(loc="lower left", fontsize=7.5, ncol=2 if len(uniq_species) > 5 else 1)

        if step_distributions:
            bp = ax_step.boxplot(
                step_distributions,
                patch_artist=True,
                showfliers=False,
            )
            for patch, color in zip(bp["boxes"], step_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.65)
            ax_step.set_xticks(np.arange(1, len(step_labels) + 1))
            ax_step.set_xticklabels(step_labels, rotation=30, ha="right", fontsize=8)
        ax_step.set_ylabel(r"1-Step Jump Norm $\|z_{t+1} - z_t\|_2$")
        ax_step.set_title("Step-Size Distribution (r = median_step / species_spread)")
        ax_step.grid(True, axis="y", linestyle="--", alpha=0.3)

        title_label = getattr(self, "label", "")
        fig.suptitle(
            f"Temporal Smoothness & Contiguity Diagnostics ({title_label})"
            if title_label
            else "Temporal Smoothness & Contiguity Diagnostics",
            fontsize=12,
        )
        fig.tight_layout()
        self.log_image(fig, f"temporal_diagnostics{suffix}")
        plt.close(fig)

    def _fit_or_transform_shared_pca(self, flat_finite: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit a 2-D PCA basis on the first split (typically ``train``) and reuse across splits.

        Parameters
        ----------
        flat_finite : numpy.ndarray
            Finite 2-D feature matrix of shape ``(M, D)``.

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray)
            2-D projected coordinates ``(M, 2)`` and explained variance ratio ``(2,)``.
        """
        pca = getattr(self, "_shared_pca_2d", None)
        if pca is None or getattr(self, "label", "") == "train":
            n_comp = min(2, flat_finite.shape[0], flat_finite.shape[1])
            pca = PCA(n_components=n_comp)
            proj = pca.fit_transform(flat_finite)
            self._shared_pca_2d = pca
        else:
            proj = pca.transform(flat_finite)
        if proj.shape[1] < 2:
            proj = np.pad(proj, ((0, 0), (0, 2 - proj.shape[1])), mode="constant")
        var_ratio = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
        if len(var_ratio) < 2:
            var_ratio = np.pad(var_ratio, (0, 2 - len(var_ratio)), mode="constant")
        return proj, var_ratio

    def _plot_latent_embedding(
        self,
        traj_array: np.ndarray,
        suffix: str = "",
    ) -> None:
        """Plot 2-D PCA (and optional UMAP) latent space colored by species with trajectory arrows (Plot 2).

        Parameters
        ----------
        traj_array : numpy.ndarray
            3-D trajectory array of shape ``(N, T, D)``.
        suffix : str, default=""
            Split suffix appended to saved image filename.
        """
        n_total, seq_len, n_feat = traj_array.shape
        sids, uniq_species, names = self._get_species_groups(n_total)
        colors = self._species_palette(len(uniq_species))

        flat = traj_array.reshape(n_total * seq_len, n_feat)
        flat_sids = np.repeat(sids, seq_len)
        finite_mask = np.all(np.isfinite(flat), axis=1)
        if finite_mask.sum() < 2:
            return

        proj_finite, var_ratio = self._fit_or_transform_shared_pca(flat[finite_mask])
        proj_all = np.full((len(flat), 2), np.nan, dtype=np.float64)
        proj_all[finite_mask] = proj_finite
        proj_3d = proj_all.reshape(n_total, seq_len, 2)

        def _render_2d_map(
            coords_2d: np.ndarray,
            traj_2d: np.ndarray,
            xlabel: str,
            ylabel: str,
            title_prefix: str,
            img_name: str,
        ) -> None:
            fig, ax = plt.subplots(figsize=(9, 7))
            rng = np.random.default_rng(0)
            max_pts = int(self.max_embedding_points or 6000)
            valid_idx = np.flatnonzero(finite_mask)
            if len(valid_idx) > max_pts:
                valid_idx = rng.choice(valid_idx, size=max_pts, replace=False)

            n_traj_overlay = max(0, int(self.n_embedding_trajectories or 0))
            for color, sid in zip(colors, uniq_species):
                sp_pts = valid_idx[flat_sids[valid_idx] == sid]
                if len(sp_pts) > 0:
                    ax.scatter(
                        coords_2d[sp_pts, 0],
                        coords_2d[sp_pts, 1],
                        s=8,
                        alpha=0.35,
                        color=color,
                        label=names[sid],
                        rasterized=True,
                    )
                    cx = float(np.median(coords_2d[sp_pts, 0]))
                    cy = float(np.median(coords_2d[sp_pts, 1]))
                    ax.text(
                        cx,
                        cy,
                        names[sid],
                        fontsize=8,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, edgecolor="none"),
                    )

                if n_traj_overlay > 0 and seq_len > 1:
                    sp_seq_idx = np.flatnonzero(sids == sid)
                    if len(sp_seq_idx) > 0:
                        pick = sp_seq_idx[
                            np.linspace(
                                0,
                                len(sp_seq_idx) - 1,
                                num=min(n_traj_overlay, len(sp_seq_idx)),
                                dtype=int,
                            )
                        ]
                        for seq_i in pick:
                            path = traj_2d[seq_i]
                            if not np.all(np.isfinite(path)):
                                continue
                            ax.plot(
                                path[:, 0],
                                path[:, 1],
                                color="black",
                                linewidth=0.9,
                                alpha=0.75,
                            )
                            ax.scatter(
                                path[0, 0],
                                path[0, 1],
                                color=color,
                                edgecolor="black",
                                s=24,
                                zorder=5,
                            )
                            ax.annotate(
                                "",
                                xy=(path[-1, 0], path[-1, 1]),
                                xytext=(path[-2, 0], path[-2, 1]),
                                arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
                            )

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            title_label = getattr(self, "label", "")
            ax.set_title(f"{title_prefix} ({title_label})" if title_label else title_prefix)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(
                loc="best",
                fontsize=8,
                markerscale=2.0,
                ncol=2 if len(uniq_species) > 5 else 1,
            )
            fig.tight_layout()
            self.log_image(fig, img_name)
            plt.close(fig)

        _render_2d_map(
            coords_2d=proj_all,
            traj_2d=proj_3d,
            xlabel=f"PC1 ({100.0 * var_ratio[0]:.1f}% var)",
            ylabel=f"PC2 ({100.0 * var_ratio[1]:.1f}% var)",
            title_prefix="Latent Space PCA Embedding by Species",
            img_name=f"latent_embedding_pca{suffix}",
        )

        if str(self.embedding_method).strip().lower() == "both":
            try:
                import umap  # type: ignore

                finite_indices = np.flatnonzero(finite_mask)
                max_u = min(int(self.max_embedding_points or 6000), len(finite_indices))
                rng = np.random.default_rng(0)

                # Always retain every finite frame belonging to the trajectory
                # overlays selected by _render_2d_map so subsampling never drops overlays.
                overlay_frames_set: List[int] = []
                n_traj_overlay = max(0, int(self.n_embedding_trajectories or 0))
                if n_traj_overlay > 0 and seq_len > 1:
                    for sid in uniq_species:
                        sp_seq_idx = np.flatnonzero(sids == sid)
                        if len(sp_seq_idx) == 0:
                            continue
                        pick = sp_seq_idx[
                            np.linspace(
                                0,
                                len(sp_seq_idx) - 1,
                                num=min(n_traj_overlay, len(sp_seq_idx)),
                                dtype=int,
                            )
                        ]
                        for seq_i in pick:
                            start_f = int(seq_i) * seq_len
                            end_f = start_f + seq_len
                            if np.all(finite_mask[start_f:end_f]):
                                overlay_frames_set.extend(range(start_f, end_f))

                overlay_idx = np.unique(np.asarray(overlay_frames_set, dtype=np.int64))
                if len(finite_indices) > max_u:
                    if len(overlay_idx) >= max_u:
                        sub_idx = overlay_idx
                    else:
                        remaining = np.setdiff1d(
                            finite_indices, overlay_idx, assume_unique=True
                        )
                        extra_n = min(max_u - len(overlay_idx), len(remaining))
                        extra_idx = (
                            rng.choice(remaining, size=extra_n, replace=False)
                            if extra_n > 0
                            else np.empty((0,), dtype=np.int64)
                        )
                        sub_idx = np.sort(np.concatenate([overlay_idx, extra_idx]))
                else:
                    sub_idx = finite_indices

                reducer = umap.UMAP(n_components=2, random_state=0)
                u_coords = np.full((len(flat), 2), np.nan, dtype=np.float64)
                u_coords[sub_idx] = reducer.fit_transform(flat[sub_idx])
                _render_2d_map(
                    coords_2d=u_coords,
                    traj_2d=u_coords.reshape(n_total, seq_len, 2),
                    xlabel="UMAP-1",
                    ylabel="UMAP-2",
                    title_prefix="Latent Space UMAP Embedding by Species",
                    img_name=f"latent_embedding_umap{suffix}",
                )
            except ImportError:
                self.log_warn(
                    "embedding_method='both' requested UMAP, but 'umap-learn' is not installed; skipping UMAP.",
                    once=True,
                )

    def _plot_species_pc_trajectories(
        self,
        traj_array: np.ndarray,
        suffix: str = "",
    ) -> None:
        """Plot per-species representative trajectories in each species' top local PCs (Plot 3).

        Parameters
        ----------
        traj_array : numpy.ndarray
            3-D trajectory array of shape ``(N, T, D)``.
        suffix : str, default=""
            Split suffix appended to saved image filename.
        """
        n_total, seq_len, n_feat = traj_array.shape
        sids, uniq_species, names = self._get_species_groups(n_total)
        input_chunk, _, _ = self._resolve_chunk_lengths()

        n_species = len(uniq_species)
        ncols = 2 if n_species > 1 else 1
        nrows = int(math.ceil(n_species / ncols))
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(6.5 * ncols, max(3.2, 2.7 * nrows)),
            sharex=True,
            squeeze=False,
        )
        axes_flat = axes.ravel()
        timesteps = np.arange(seq_len)
        pc_colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
        n_pcs_req = max(1, int(self.n_pcs or 3))
        n_show_req = max(1, int(self.n_samples or 3))

        for ax_idx, sid in enumerate(uniq_species):
            ax = axes_flat[ax_idx]
            sub = traj_array[sids == sid]  # (N_s, T, D)
            n_s = len(sub)
            flat = np.where(np.isfinite(sub.reshape(-1, n_feat)), sub.reshape(-1, n_feat), 0.0)
            n_pcs = min(n_pcs_req, flat.shape[0], flat.shape[1])
            if n_pcs >= 1 and flat.shape[0] >= 2:
                pca = PCA(n_components=n_pcs)
                pcs = pca.fit_transform(flat).reshape(n_s, seq_len, n_pcs)
                var_r = pca.explained_variance_ratio_
            else:
                pcs = sub[:, :, :n_pcs]
                var_r = np.zeros(n_pcs)

            n_show = min(n_show_req, n_s)
            pick = np.linspace(0, n_s - 1, num=n_show, dtype=int)
            for pc_i in range(n_pcs):
                c = pc_colors[pc_i % len(pc_colors)]
                for j, seq_i in enumerate(pick):
                    lbl = f"PC{pc_i + 1} ({100.0 * var_r[pc_i]:.0f}%)" if j == 0 else None
                    ax.plot(
                        timesteps,
                        pcs[seq_i, :, pc_i],
                        color=c,
                        alpha=0.75 if j == 0 else 0.4,
                        linewidth=1.3 if j == 0 else 0.9,
                        label=lbl,
                    )

            if input_chunk is not None and 0 < input_chunk < seq_len:
                ax.axvline(input_chunk - 0.5, color="black", linestyle="--", linewidth=1.0)
                ax.axvspan(0, input_chunk - 0.5, color="tab:blue", alpha=0.05)
                ax.axvspan(input_chunk - 0.5, seq_len - 1, color="tab:orange", alpha=0.05)

            ax.set_title(f"{names[sid]} (n={n_s})", fontsize=10)
            ax.set_ylabel("Local PC value")
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(loc="upper right", fontsize=7.5, ncol=min(n_pcs, 3))

        for ax_idx in range(n_species, len(axes_flat)):
            axes_flat[ax_idx].axis("off")

        for col in range(ncols):
            axes[-1, col].set_xlabel("Time step")

        title_label = getattr(self, "label", "")
        fig.suptitle(
            f"Per-Species Top Local PC Trajectories ({title_label})"
            if title_label
            else "Per-Species Top Local PC Trajectories",
            fontsize=12,
        )
        fig.tight_layout()
        self.log_image(fig, f"species_pc_trajectories{suffix}")
        plt.close(fig)

    def _plot_variance_spectrum(
        self,
        traj_array: np.ndarray,
        suffix: str = "",
    ) -> None:
        """Plot cumulative PCA variance spectrum and per-species per-dimension std heatmap (Plot 4).

        Parameters
        ----------
        traj_array : numpy.ndarray
            3-D trajectory array of shape ``(N, T, D)``.
        suffix : str, default=""
            Split suffix appended to saved image filename.
        """
        n_total, _, n_feat = traj_array.shape
        sids, uniq_species, names = self._get_species_groups(n_total)
        colors = self._species_palette(len(uniq_species))

        fig, (ax_var, ax_hm) = plt.subplots(1, 2, figsize=(15, 5.2))

        flat_all = traj_array.reshape(-1, n_feat)
        flat_all = flat_all[np.all(np.isfinite(flat_all), axis=1)]
        if len(flat_all) >= 2:
            n_comp_all = min(n_feat, len(flat_all))
            pca_all = PCA(n_components=n_comp_all).fit(flat_all)
            cum_all = np.cumsum(pca_all.explained_variance_ratio_)
            d95 = int(np.searchsorted(cum_all, 0.95) + 1)
            d99 = int(np.searchsorted(cum_all, 0.99) + 1)
            ax_var.plot(
                np.arange(1, n_comp_all + 1),
                cum_all,
                color="black",
                linewidth=2.2,
                label=f"Global (d95={d95}, d99={d99})",
            )

        std_matrix = np.zeros((len(uniq_species), n_feat), dtype=np.float64)
        for row_i, (color, sid) in enumerate(zip(colors, uniq_species)):
            sub_flat = traj_array[sids == sid].reshape(-1, n_feat)
            sub_flat = sub_flat[np.all(np.isfinite(sub_flat), axis=1)]
            if len(sub_flat) >= 2:
                std_matrix[row_i] = sub_flat.std(axis=0)
                if len(uniq_species) > 1:
                    n_comp_s = min(n_feat, len(sub_flat))
                    cum_s = np.cumsum(PCA(n_components=n_comp_s).fit(sub_flat).explained_variance_ratio_)
                    ax_var.plot(
                        np.arange(1, n_comp_s + 1),
                        cum_s,
                        color=color,
                        linewidth=1.1,
                        alpha=0.8,
                        label=names[sid],
                    )

        for thresh, ls in ((0.90, ":"), (0.95, "--"), (0.99, "-.")):
            ax_var.axhline(thresh, color="gray", linestyle=ls, linewidth=0.9)
        ax_var.set_xlabel("Number of Principal Components")
        ax_var.set_ylabel("Cumulative Explained Variance")
        ax_var.set_title("Effective Latent Dimensionality (PCA Spectrum)")
        ax_var.set_ylim(0.0, 1.03)
        ax_var.grid(True, linestyle="--", alpha=0.3)
        ax_var.legend(loc="lower right", fontsize=7.5, ncol=2 if len(uniq_species) > 5 else 1)

        im = ax_hm.imshow(std_matrix, aspect="auto", cmap="viridis", interpolation="nearest")
        ax_hm.set_yticks(np.arange(len(uniq_species)))
        ax_hm.set_yticklabels([names[sid] for sid in uniq_species], fontsize=8)
        ax_hm.set_xlabel(f"Latent Dimension (0 .. {n_feat - 1})")
        ax_hm.set_title("Per-Species, Per-Dimension Std Activity Heatmap")
        cbar = fig.colorbar(im, ax=ax_hm)
        cbar.set_label("Std across frames")

        title_label = getattr(self, "label", "")
        fig.suptitle(
            f"Latent Variance Spectrum & Feature Activity ({title_label})"
            if title_label
            else "Latent Variance Spectrum & Feature Activity",
            fontsize=12,
        )
        fig.tight_layout()
        self.log_image(fig, f"variance_spectrum{suffix}")
        plt.close(fig)

    def _plot_scale_audit(
        self,
        traj_array: np.ndarray,
        suffix: str = "",
    ) -> None:
        """Plot per-species sequence counts and latent scale/norm distributions (Plot 5).

        Detects species imbalance, NaN/Inf contamination, or scale domination
        under global normalization.

        Parameters
        ----------
        traj_array : numpy.ndarray
            3-D trajectory array of shape ``(N, T, D)``.
        suffix : str, default=""
            Split suffix appended to saved image filename.
        """
        n_total, _, _ = traj_array.shape
        sids, uniq_species, names = self._get_species_groups(n_total)
        colors = self._species_palette(len(uniq_species))

        counts = [int(np.sum(sids == sid)) for sid in uniq_species]
        n_nonfinite = int(np.sum(~np.isfinite(traj_array)))
        labels = [names[sid] for sid in uniq_species]

        fig, (ax_cnt, ax_scale) = plt.subplots(1, 2, figsize=(14, 5.2))

        x_pos = np.arange(len(uniq_species))
        bars = ax_cnt.bar(x_pos, counts, color=colors[: len(uniq_species)], alpha=0.8, edgecolor="black")
        for bar, cnt in zip(bars, counts):
            ax_cnt.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                str(cnt),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax_cnt.set_xticks(x_pos)
        ax_cnt.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax_cnt.set_ylabel("Number of sequences")
        ax_cnt.set_title(f"Species Balance (total={n_total}, non-finite values={n_nonfinite})")
        ax_cnt.grid(True, axis="y", linestyle="--", alpha=0.3)

        norm_dists: List[np.ndarray] = []
        norm_labels: List[str] = []
        for sid in uniq_species:
            sub = traj_array[sids == sid]
            frame_norms = np.linalg.norm(sub, axis=-1).ravel()
            frame_norms = frame_norms[np.isfinite(frame_norms)]
            vals = sub[np.isfinite(sub)]
            vmin = float(np.min(vals)) if len(vals) > 0 else float("nan")
            vmax = float(np.max(vals)) if len(vals) > 0 else float("nan")
            norm_dists.append(frame_norms if len(frame_norms) > 0 else np.array([0.0]))
            norm_labels.append(f"{names[sid]}\n[{vmin:.1f}, {vmax:.1f}]")

        bp = ax_scale.boxplot(
            norm_dists,
            patch_artist=True,
            showfliers=True,
            flierprops=dict(marker=".", markersize=3, alpha=0.4),
        )
        for patch, color in zip(bp["boxes"], colors[: len(norm_dists)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        ax_scale.set_xticks(np.arange(1, len(norm_labels) + 1))
        ax_scale.set_xticklabels(norm_labels, rotation=30, ha="right", fontsize=8)
        ax_scale.set_ylabel(r"Frame Latent Norm $\|z_t\|_2$")
        ax_scale.set_title("Per-Species Scale & Range Audit ([min, max] per channel)")
        ax_scale.grid(True, axis="y", linestyle="--", alpha=0.3)

        title_label = getattr(self, "label", "")
        fig.suptitle(
            f"Multi-Species Balance & Scale Audit ({title_label})"
            if title_label
            else "Multi-Species Balance & Scale Audit",
            fontsize=12,
        )
        fig.tight_layout()
        self.log_image(fig, f"scale_audit{suffix}")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Per-Element Topological Histograms (plots_hist_cb with per_element=True)
    # ------------------------------------------------------------------

    def _resolve_hist_element_metadata(
        self,
        var_key: str,
        is_angle_dihedral: bool,
        species_id: Optional[int] = None,
    ) -> Tuple[Optional[List[List[int]]], Optional[List[int]], str]:
        """Resolve atom tuples, atomic numbers, and prefix for a topological variable."""
        key_l = str(var_key).lower()
        if "bond" in key_l:
            coord_key, prefix = "bonds", "Bond"
        elif "dihedral" in key_l or "torsion" in key_l or is_angle_dihedral:
            coord_key, prefix = "dihedrals", "Dihedral"
        elif "angle" in key_l:
            coord_key, prefix = "angles", "Angle"
        else:
            return None, None, str(var_key)

        emb = getattr(self, "_embedding_model", None)
        sids = getattr(self, "_species_ids", None)
        uniq = np.unique(sids) if (sids is not None and len(sids) > 0) else np.array([])

        if species_id is not None:
            sid: Optional[int] = int(species_id)
        elif len(uniq) == 1:
            sid = int(uniq[0])
        else:
            sid = None

        topo = resolve_species_topology_indices(emb, species_id=sid)
        z_list = resolve_species_atomic_numbers(emb, species_id=sid)

        # When pooling multiple species, preserve atom labels if every present
        # species shares identical topology tuples (or if only one species provides
        # topology metadata for this coordinate).
        if topo.get(coord_key) is None and len(uniq) > 1:
            per_sp_topos = [
                resolve_species_topology_indices(emb, species_id=int(s)).get(coord_key)
                for s in uniq
            ]
            per_sp_zs = [
                resolve_species_atomic_numbers(emb, species_id=int(s)) for s in uniq
            ]
            non_empty = [t for t in per_sp_topos if t]
            if non_empty:
                first_t = non_empty[0]
                if all(t == first_t for t in non_empty):
                    topo = {coord_key: first_t}
                    non_empty_z = [z for z in per_sp_zs if z is not None]
                    if non_empty_z and all(z == non_empty_z[0] for z in non_empty_z):
                        z_list = non_empty_z[0]

        return topo.get(coord_key), z_list, prefix

    def _render_per_element_histograms(
        self,
        spec: Dict[str, Any],
        raw_arr: np.ndarray,
        suffix: str = "",
    ) -> None:
        """Render per-element histograms as a multi-subplot grid and/or individual files."""
        var_key = str(spec.get("x") or spec.get("label") or spec.get("variable") or "value")
        is_dih = bool(spec.get("angles", False))
        dedup = bool(spec.get("deduplicate_pairs", True))
        bins = int(spec.get("bins", 60))
        xlabel = str(spec.get("xlabel", var_key))
        base_name = str(spec.get("name", f"hist_{var_key}"))
        base_title = str(spec.get("title", f"Per-Element Distribution of {xlabel}"))
        layout = str(spec.get("per_element_layout", "grid")).strip().lower()
        ncols_req = max(1, int(spec.get("ncols", 4)))

        spec_sid = spec.get("species_id")
        if spec_sid is not None and getattr(self, "_species_ids", None) is not None:
            sids = np.asarray(self._species_ids, dtype=np.int64).reshape(-1)
            n_rows = raw_arr.shape[0]
            if len(sids) == n_rows:
                row_sids = sids
            elif len(sids) > 0 and n_rows % len(sids) == 0:
                row_sids = np.repeat(sids, n_rows // len(sids))
            else:
                row_sids = None
            if row_sids is not None:
                mask = row_sids == int(spec_sid)
                if not np.any(mask):
                    self.log_warn(
                        f"No rows matched species_id={spec_sid} for per-element "
                        f"histogram '{base_name}'."
                    )
                    return
                raw_arr = raw_arr[mask]

        atom_tuples, z_list, prefix = self._resolve_hist_element_metadata(
            var_key, is_dih, species_id=spec_sid
        )
        clean_2d, _, elem_labels = deduplicate_symmetric_columns(
            raw_arr,
            atom_tuples=atom_tuples,
            coord_prefix=prefix,
            atomic_numbers=z_list,
            deduplicate=dedup,
        )
        n_elems = clean_2d.shape[1]
        if n_elems == 0:
            self.log_warn(f"No finite elements available for per-element histogram '{base_name}'.")
            return

        def _draw_one(ax: plt.Axes, col_vals: np.ndarray, elem_title: str) -> None:
            fv = col_vals[np.isfinite(col_vals)]
            if fv.size == 0:
                ax.set_title(f"{elem_title} (empty)", fontsize=9)
                return
            if is_dih:
                fv = np.mod(fv + np.pi, 2.0 * np.pi) - np.pi
                h_range: Optional[Tuple[float, float]] = (-np.pi, np.pi)
            else:
                h_range = None

            ax.hist(
                fv,
                bins=bins,
                range=h_range,
                color="steelblue",
                edgecolor="black",
                linewidth=0.4,
                alpha=0.75,
                density=True,
            )
            if is_dih:
                mean_val = float(np.arctan2(np.mean(np.sin(fv)), np.mean(np.cos(fv))))
                r_bar = max(1e-12, float(np.hypot(np.mean(np.cos(fv)), np.mean(np.sin(fv)))))
                std_val = float(np.sqrt(max(0.0, -2.0 * np.log(min(1.0, r_bar)))))
                ax.set_xlim(-np.pi, np.pi)
                ax.set_xticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
                ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"], fontsize=7.5)
            else:
                mean_val = float(np.mean(fv))
                std_val = float(np.std(fv))

            ax.axvline(mean_val, color="crimson", linestyle="--", linewidth=1.1)
            ax.text(
                0.97,
                0.94,
                f"μ={mean_val:.3g}\nσ={std_val:.3g}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.82),
            )
            ax.set_title(elem_title, fontsize=9)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel("Density", fontsize=8)
            ax.grid(True, linestyle="--", alpha=0.3)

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
                _draw_one(axes_flat[idx], clean_2d[:, idx], elem_labels[idx])
            for idx in range(n_elems, len(axes_flat)):
                axes_flat[idx].axis("off")

            title_label = getattr(self, "label", "")
            full_title = (
                f"{base_title} — Per Element (n={n_elems}, {title_label})"
                if title_label
                else f"{base_title} — Per Element (n={n_elems})"
            )
            fig.suptitle(full_title, fontsize=12)
            fig.tight_layout()
            self.log_image(fig, f"{base_name}_per_element{suffix}")
            plt.close(fig)

        if layout in ("files", "both"):
            subpath = f"{base_name}_elements"
            os.makedirs(os.path.join(self.outpath, subpath), exist_ok=True)
            for idx in range(n_elems):
                fig, ax = plt.subplots(figsize=(6.0, 4.2))
                _draw_one(ax, clean_2d[:, idx], elem_labels[idx])
                fig.tight_layout()
                safe_lbl = (
                    elem_labels[idx]
                    .lower()
                    .replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                )
                self.log_image(fig, f"{idx:02d}_{safe_lbl}{suffix}", subpath=subpath)
                plt.close(fig)

    def _plot_configured_histograms(self, vals: Dict[str, np.ndarray]) -> None:
        """Render configured ``plots_hist_cb`` entries, supporting ``per_element=True``."""
        all_specs = list(self.plots_hist_cb or [])
        per_elem_specs = [s for s in all_specs if isinstance(s, dict) and s.get("per_element", False)]
        pooled_specs = [
            s
            for s in all_specs
            if not (isinstance(s, dict) and s.get("per_element", False))
            or bool(s.get("plot_pooled", False))
        ]

        if pooled_specs:
            orig = self.plots_hist_cb
            try:
                self.plots_hist_cb = pooled_specs
                super()._plot_configured_histograms(vals)
            finally:
                self.plots_hist_cb = orig

        suffix = f"_{self.label}" if getattr(self, "label", "") else ""
        for spec in per_elem_specs:
            var_key = spec.get("x") or spec.get("label") or spec.get("variable")
            if not var_key or var_key not in vals:
                self.log_warn(
                    f"Per-element histogram variable '{var_key}' not found in selected values "
                    f"{list(vals.keys())}. Skipping."
                )
                continue
            self._render_per_element_histograms(spec, np.asarray(vals[var_key]), suffix=suffix)
