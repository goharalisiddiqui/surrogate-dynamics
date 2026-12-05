from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch

from collective_encoder.models.neural_nets.base import CENetBase
from surrogate_dynamics.datamodules.timeseries.base import BaseTimeseriesDataModule
from surrogate_dynamics.likelihoods.resolver import likelihood_resolver


class AutoregressivePropagatorBase(CENetBase, ABC):
    """
    Abstract base class for autoregressive time series propagators.

    Provides a unified autoregressive rollout engine supporting arbitrary rollout
    lengths (``predict_steps``), custom likelihood models with noise injection
    from :mod:`surrogate_dynamics.likelihoods`, and streaming chunks into test
    plotters.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary.
    **kwargs
        Additional runtime keyword arguments forwarded to :class:`CENetBase`.
    """

    _AUTOREGRESSIVE_TYPES = ("autoregressive", "autoregressive_rollout", "rollout")
    _TEACHER_FORCED_TYPES = ("teacher_forced", "teacher-forced", "teacher")

    _OPTIONAL_ARGS = CENetBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update(
        {
            "likelihood": None,
            "likelihood_args": None,
            "prediction_type": "autoregressive",
            "predict_steps": None,
            "inference_settings": None,
        }
    )

    def __init__(self, args: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        super().__init__(args=args, **kwargs)
        self._inference_settings = dict(self.inference_settings or {})
        self._rollout_context: Optional[torch.Tensor] = None

    @abstractmethod
    def get_context_length(self) -> int:
        """
        Return the required input context window length (number of past time steps).

        Returns
        -------
        int
            Input context length.
        """
        pass

    @abstractmethod
    def get_prediction_length(self) -> int:
        """
        Return the forecast horizon length produced per model evaluation step.

        Returns
        -------
        int
            Prediction horizon length.
        """
        pass

    @abstractmethod
    def _rollout_step(self, context: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Execute one autoregressive forecasting step on the context window.

        Parameters
        ----------
        context : torch.Tensor
            Normalized input context window tensor of shape
            ``(batch_size, context_length, target_dim)``.
        **kwargs
            Optional covariate or condition tensors.

        Returns
        -------
        torch.Tensor
            Raw model output for the next prediction horizon.
        """
        pass

    @abstractmethod
    def _default_point_prediction(self, raw: torch.Tensor) -> torch.Tensor:
        """
        Extract the default point prediction from raw model output when no likelihood is active.

        Parameters
        ----------
        raw : torch.Tensor
            Raw model output returned by :meth:`_rollout_step`.

        Returns
        -------
        torch.Tensor
            Point prediction tensor of shape ``(batch_size, prediction_length, target_dim)``.
        """
        pass

    def _sample_next(self, raw: torch.Tensor) -> torch.Tensor:
        """
        Sample the next step from raw output using the active likelihood model,
        or fall back to :meth:`_default_point_prediction`.

        Parameters
        ----------
        raw : torch.Tensor
            Raw model output returned by :meth:`_rollout_step`.

        Returns
        -------
        torch.Tensor
            Sampled or point prediction tensor of shape
            ``(batch_size, prediction_length, target_dim)``.
        """
        if getattr(self, "likelihood", None) is not None:
            return self.likelihood.sample(raw)
        return self._default_point_prediction(raw)

    def set_likelihood(
        self,
        likelihood: Union[str, Dict[str, Any], Any],
        likelihood_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Override or initialize the active likelihood model.

        Parameters
        ----------
        likelihood : str, dict, or object
            Name, configuration dictionary, or instantiated likelihood object.
        likelihood_args : dict, optional
            Arguments forwarded to the likelihood constructor via
            :func:`~surrogate_dynamics.likelihoods.resolver.likelihood_resolver`.
        """
        if isinstance(likelihood, (str, dict)):
            self.likelihood = likelihood_resolver(likelihood, likelihood_args)
        else:
            self.likelihood = likelihood
        self.likelihood_args = likelihood_args

    def set_inference_settings(self, **kwargs) -> None:
        """
        Update runtime inference settings.

        Parameters
        ----------
        **kwargs
            Key-value pairs to merge into ``self.inference_settings``.
        """
        self._inference_settings.update(kwargs)
        self.inference_settings = self._inference_settings

    def _is_autoregressive(self) -> bool:
        """
        Check whether the model is configured for autoregressive evaluation rollout.

        Returns
        -------
        bool
            ``True`` when ``self.prediction_type`` is an autoregressive mode.
        """
        return str(self.prediction_type).strip().lower() in self._AUTOREGRESSIVE_TYPES

    def _resolve_datamodule(self, datamodule: Any = None) -> Any:
        """
        Resolve the active :class:`~collective_encoder.datamodules.base.BaseDataModule`.

        Parameters
        ----------
        datamodule : Any, optional
            Explicit datamodule instance if passed directly.

        Returns
        -------
        Any or None
            Resolved datamodule from ``datamodule``, ``self.trainer.datamodule``,
            or ``self.datamodule``, or ``None`` if unavailable.
        """
        if datamodule is not None:
            return datamodule
        if (
            getattr(self, "_trainer", None) is not None
            and getattr(self.trainer, "datamodule", None) is not None
        ):
            return self.trainer.datamodule
        if getattr(self, "datamodule", None) is not None:
            return self.datamodule
        return None

    def validate_datamodule_lengths(
        self, datamodule: Any = None, stage: str = "train"
    ) -> None:
        """
        Validate that the DataModule is a :class:`BaseTimeseriesDataModule` and
        that its ``context_length`` and ``prediction_length`` are compatible with
        the model for the given ``stage``.

        - For ``stage in ("train", "fit", "test")`` or teacher-forced prediction
          (``not self._is_autoregressive()``), both ``context_length`` and
          ``prediction_length`` must match between the DataModule and the model.
        - For autoregressive prediction (``stage == "predict"`` and
          ``self._is_autoregressive()``), ``prediction_length`` is not checked,
          and ``dm.get_context_length()`` must be at least ``self.get_context_length()``.

        Parameters
        ----------
        datamodule : Any, optional
            Explicit DataModule instance to validate. If ``None``, resolves via
            :meth:`_resolve_datamodule`.
        stage : str, default "train"
            Execution stage (``"train"``, ``"test"``, or ``"predict"``).

        Raises
        ------
        TypeError
            If the resolved DataModule is not an instance of
            :class:`~surrogate_dynamics.datamodules.timeseries.base.BaseTimeseriesDataModule`.
        ValueError
            If the DataModule and model context or prediction lengths are incompatible.
        """
        dm = self._resolve_datamodule(datamodule)
        if dm is None:
            return
        if not isinstance(dm, BaseTimeseriesDataModule):
            self.raise_error(
                f"Expected DataModule to be an instance of BaseTimeseriesDataModule, "
                f"got {type(dm).__name__}.",
                error_type=TypeError,
            )

        dm_context_len = dm.get_context_length()
        dm_pred_len = dm.get_prediction_length()
        model_context_len = int(self.get_context_length())
        model_pred_len = int(self.get_prediction_length())

        is_autoregressive_predict = (
            stage == "predict" and self._is_autoregressive()
        )

        if is_autoregressive_predict:
            if dm_context_len is None or int(dm_context_len) < model_context_len:
                self.raise_error(
                    f"DataModule context_length ({dm_context_len}) must be at least as "
                    f"long as model context_length ({model_context_len}) for "
                    f"autoregressive prediction warmup."
                )
        else:
            if dm_context_len is None or int(dm_context_len) != model_context_len:
                self.raise_error(
                    f"DataModule context_length ({dm_context_len}) does not match "
                    f"model context_length ({model_context_len}) during '{stage}'."
                )
            if dm_pred_len is None or int(dm_pred_len) != model_pred_len:
                self.raise_error(
                    f"DataModule prediction_length ({dm_pred_len}) does not match "
                    f"model prediction_length ({model_pred_len}) during '{stage}'."
                )

    def on_fit_start(self) -> None:
        """
        Validate DataModule context and prediction lengths at the start of fitting.
        """
        self.validate_datamodule_lengths(stage="train")
        super().on_fit_start()

    def on_test_start(self) -> None:
        """
        Validate DataModule context and prediction lengths at the start of testing.
        """
        self.validate_datamodule_lengths(stage="test")
        super().on_test_start()

    def test(self, datamodule: Any) -> None:
        """
        Validate DataModule lengths and evaluate model on the DataModule test set.

        Parameters
        ----------
        datamodule : BaseTimeseriesDataModule
            DataModule to evaluate on.
        """
        self.validate_datamodule_lengths(datamodule=datamodule, stage="test")
        super().test(datamodule)

    @torch.inference_mode()
    def rollout(
        self,
        warmup: torch.Tensor,
        n_steps: int,
        on_chunk: Optional[Callable[[torch.Tensor], None]] = None,
        include_warmup: bool = False,
        **step_kwargs,
    ) -> torch.Tensor:
        """
        Execute an autoregressive rollout of ``n_steps`` starting from ``warmup``.

        Parameters
        ----------
        warmup : torch.Tensor
            Initial context tensor in data space (unnormalized), of shape
            ``(context_length, target_dim)`` or ``(1, context_length, target_dim)``.
        n_steps : int
            Total number of steps to generate.
        on_chunk : callable, optional
            Callback invoked with each generated chunk tensor ``(1, chunk_len, target_dim)``
            in data space.
        include_warmup : bool, default False
            Whether to prepend the ``context_length`` warmup steps to the returned
            trajectory and pass them to ``on_chunk``.
        **step_kwargs
            Additional keyword arguments passed to :meth:`_rollout_step`.

        Returns
        -------
        torch.Tensor
            Complete generated trajectory tensor in data space of shape
            ``(n_steps, target_dim)`` when ``include_warmup=False``, or
            ``(context_length + n_steps, target_dim)`` when ``include_warmup=True``.

        Raises
        ------
        ValueError
            If ``warmup`` tensor dimensions or length do not match requirements.
        """
        if warmup.ndim == 2:
            warmup = warmup.unsqueeze(0)
        elif warmup.ndim != 3:
            raise ValueError(
                f"Expected warmup tensor with 2 or 3 dimensions, got shape {warmup.shape}"
            )

        context_len = self.get_context_length()
        if warmup.shape[1] < context_len:
            raise ValueError(
                f"Warmup length ({warmup.shape[1]}) is shorter than required context length ({context_len})"
            )

        device = (
            next(self.parameters()).device
            if list(self.parameters())
            else warmup.device
        )
        warmup = warmup[:, -context_len:, :].to(device=device)

        # Normalize context if normIn is enabled
        cur_context = self.normalize(warmup)

        collected_steps: List[torch.Tensor] = []
        if include_warmup:
            warmup_cpu = warmup.detach().cpu()
            collected_steps.append(warmup_cpu)
            if on_chunk is not None:
                on_chunk(warmup)

        total_generated = 0

        while total_generated < n_steps:
            input_window = cur_context[:, -context_len:, :]
            raw = self._rollout_step(input_window, **step_kwargs)
            step_sample = self._sample_next(raw)

            # Ensure 3D (batch, time, dim)
            if step_sample.ndim == 2:
                step_sample = step_sample.unsqueeze(1)

            # Slide normalized context window
            cur_context = torch.cat([cur_context, step_sample], dim=1)[
                :, -context_len:, :
            ]

            # Denormalize step for output
            step_denorm = self.denormalize(step_sample)

            steps_to_take = min(step_denorm.shape[1], n_steps - total_generated)
            step_chunk = step_denorm[:, :steps_to_take, :]
            collected_steps.append(step_chunk.detach().cpu())

            if on_chunk is not None:
                on_chunk(step_chunk)

            total_generated += steps_to_take

        trajectory = torch.cat(collected_steps, dim=1).squeeze(0)
        return trajectory
