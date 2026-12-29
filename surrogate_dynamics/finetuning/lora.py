import logging
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_log = logging.getLogger(__name__)

DEFAULT_LORA_TARGET_MODULES: List[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "query_proj",
    "key_proj",
    "value_proj",
    "qkv_proj",
    "out",
]


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) wrapper for a :class:`torch.nn.Linear` layer.

    Freezes the pretrained weight $W_0 \\in \\mathbb{R}^{d_{\\mathrm{out}} \\times d_{\\mathrm{in}}}$
    (and optional bias $b_0$) of ``base_layer`` and adds a trainable low-rank update:

    .. math::

        y = W_0 x + b_0 + \\frac{\\alpha}{r} B (A (\\mathrm{dropout}(x)))

    where $A \\in \\mathbb{R}^{r \\times d_{\\mathrm{in}}}$ is initialized with Kaiming
    uniform initialization and $B \\in \\mathbb{R}^{d_{\\mathrm{out}} \\times r}$ is
    initialized to zeros so that $\\Delta W = 0$ at the start of fine-tuning.

    Parameters
    ----------
    base_layer : torch.nn.Linear
        Pretrained linear layer to wrap.
    r : int, default 8
        LoRA rank $r > 0$.
    alpha : float, default 16.0
        LoRA scaling factor $\\alpha$.
    dropout : float, default 0.0
        Dropout probability applied to the input of the LoRA branch.
    """

    _merged: torch.Tensor

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        """
        Initialize ``LoRALinear`` around ``base_layer``.

        Parameters
        ----------
        base_layer : torch.nn.Linear
            Pretrained linear layer to wrap and freeze.
        r : int, default 8
            LoRA rank.
        alpha : float, default 16.0
            LoRA scaling factor.
        dropout : float, default 0.0
            Dropout probability on the LoRA branch.

        Raises
        ------
        ValueError
            If ``r <= 0`` or ``dropout < 0`` or ``dropout >= 1``.
        """
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(
                f"LoRALinear expects an nn.Linear instance, got {type(base_layer)}."
            )
        if int(r) <= 0:
            raise ValueError(f"LoRA rank 'r' must be a positive integer, got {r}.")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(
                f"LoRA 'dropout' must be in [0.0, 1.0), got {dropout}."
            )

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.register_buffer("_merged", torch.tensor(False, dtype=torch.bool))

        # Freeze pretrained base parameters
        for param in self.base_layer.parameters():
            param.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.lora_dropout: nn.Module = (
            nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        )
        self.lora_A = nn.Parameter(
            torch.empty((self.r, self.in_features), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.r), device=device, dtype=dtype)
        )
        self.reset_lora_parameters()

    @property
    def merged(self) -> bool:
        """
        Whether the LoRA update is currently folded into ``base_layer.weight``.

        Stored in a registered buffer (``_merged``) so checkpoint save/load
        preserves merge state and prevents double-applying adapters.
        """
        return bool(self._merged.item())

    @merged.setter
    def merged(self, value: bool) -> None:
        self._merged.fill_(bool(value))

    def reset_lora_parameters(self) -> None:
        """
        Initialize ``lora_A`` with Kaiming uniform and ``lora_B`` with zeros so the
        initial low-rank contribution is identically zero.
        """
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def merge(self) -> None:
        """
        Fold the low-rank adapter weight $\\frac{\\alpha}{r} B A$ into
        ``base_layer.weight`` in-place for zero-overhead inference.
        """
        if self.merged:
            return
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data.add_(
                delta_w.to(
                    device=self.base_layer.weight.device,
                    dtype=self.base_layer.weight.dtype,
                )
            )
        self.merged = True

    def unmerge(self) -> None:
        """
        Subtract the folded low-rank adapter weight $\\frac{\\alpha}{r} B A$ from
        ``base_layer.weight`` in-place.
        """
        if not self.merged:
            return
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data.sub_(
                delta_w.to(
                    device=self.base_layer.weight.device,
                    dtype=self.base_layer.weight.dtype,
                )
            )
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the sum of the frozen base linear projection and the LoRA update.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(..., in_features)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(..., out_features)``.
        """
        target_dtype = self.base_layer.weight.dtype
        try:
            autocast_active = torch.is_autocast_enabled(x.device.type)
        except TypeError:
            autocast_active = (
                (x.device.type == "cuda" and torch.is_autocast_enabled())
                or (x.device.type == "cpu" and torch.is_autocast_cpu_enabled())
            )
        if x.is_floating_point() and x.dtype != target_dtype:
            # Outside autocast, always align input dtype to base weights.
            # Under bf16/fp16 autocast, PyTorch does not downcast float64, so
            # float64 inputs must still be cast to target_dtype to avoid matmul crashes.
            if not autocast_active or x.dtype == torch.float64:
                x = x.to(dtype=target_dtype)

        base_out: torch.Tensor = self.base_layer(x)
        if self.merged:
            return base_out

        lora_x = self.lora_dropout(x)
        lora_hidden = F.linear(lora_x, self.lora_A)
        lora_out: torch.Tensor = F.linear(lora_hidden, self.lora_B) * self.scaling
        return base_out + lora_out

    def extra_repr(self) -> str:
        """
        Return string representation of LoRA hyperparameters.

        Returns
        -------
        str
            Formatted hyperparameter string.
        """
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, scaling={self.scaling:.4f}, "
            f"merged={self.merged}"
        )


def _matches_target(
    module_path: str, target_modules: Union[str, Sequence[str]]
) -> bool:
    """
    Check whether a dotted ``module_path`` matches ``target_modules``.

    Parameters
    ----------
    module_path : str
        Dotted module path from ``named_modules()`` (e.g.,
        ``"encoder.layers.0.self_attn.q_proj"``).
    target_modules : str or sequence of str
        Target module names/suffixes or ``"all_linear"``.

    Returns
    -------
    bool
        ``True`` if ``module_path`` matches any target specification.
    """
    if isinstance(target_modules, str):
        if target_modules.strip().lower() in ("all", "all_linear", "*"):
            return True
        target_list = [target_modules]
    else:
        target_list = list(target_modules)
        if any(
            str(t).strip().lower() in ("all", "all_linear", "*")
            for t in target_list
        ):
            return True

    leaf_name = module_path.split(".")[-1]
    for target in target_list:
        target_str = str(target).strip()
        if (
            leaf_name == target_str
            or module_path == target_str
            or module_path.endswith(f".{target_str}")
        ):
            return True
    return False


def apply_lora_to_module(
    module: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: Optional[Union[str, Sequence[str]]] = None,
    trainable_modules: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Freeze all pretrained weights in ``module`` and replace matching
    :class:`torch.nn.Linear` submodules with :class:`LoRALinear` adapters in-place.

    Parameters
    ----------
    module : torch.nn.Module
        Pretrained PyTorch module to adapt.
    r : int, default 8
        LoRA rank $r$.
    alpha : float, default 16.0
        LoRA scaling factor $\\alpha$.
    dropout : float, default 0.0
        Dropout probability on the LoRA branch.
    target_modules : str or sequence of str, optional
        Names or dotted suffixes of :class:`torch.nn.Linear` layers to wrap with
        :class:`LoRALinear`, or ``"all_linear"``. Defaults to
        ``DEFAULT_LORA_TARGET_MODULES`` (``["q_proj", "k_proj", "v_proj",
        "out_proj", "query_proj", "key_proj", "value_proj", "qkv_proj",
        "out"]``).
    trainable_modules : sequence of str, optional
        Optional list of submodule names/prefixes (e.g., ``["in_proj", "out_proj"]``)
        whose full parameters should be unfrozen alongside the LoRA adapters.

    Returns
    -------
    dict of str to Any
        Summary dictionary containing:
        - ``"replaced_layers"`` (list of str): Dotted names of wrapped layers.
        - ``"unfrozen_modules"`` (list of str): Dotted names of explicitly unfrozen
          modules.
        - ``"trainable_params"`` (int): Total number of trainable scalar parameters.
        - ``"total_params"`` (int): Total number of scalar parameters in ``module``.
        - ``"trainable_pct"`` (float): Percentage of parameters that are trainable.

    Raises
    ------
    ValueError
        If no :class:`torch.nn.Linear` layers match ``target_modules``.
    """
    if target_modules is None:
        target_modules = DEFAULT_LORA_TARGET_MODULES

    # Step 1: Freeze all parameters in the module
    for param in module.parameters():
        param.requires_grad = False

    # Step 2: Locate matching nn.Linear submodules and replace them with LoRALinear
    existing_lora_prefixes = {
        name
        for name, submodule in module.named_modules()
        if name and isinstance(submodule, LoRALinear)
    }
    linear_targets: List[str] = []
    for name, submodule in list(module.named_modules()):
        if not name or isinstance(submodule, LoRALinear):
            continue
        if any(
            name == prefix or name.startswith(f"{prefix}.")
            for prefix in existing_lora_prefixes
        ):
            continue
        if isinstance(submodule, nn.Linear) and _matches_target(
            name, target_modules
        ):
            linear_targets.append(name)

    if not linear_targets:
        raise ValueError(
            f"No nn.Linear layers in {type(module).__name__} matched "
            f"target_modules={target_modules}."
        )

    for full_name in linear_targets:
        parts = full_name.split(".")
        parent = module
        for part in parts[:-1]:
            parent = getattr(parent, part)
        leaf_attr = parts[-1]
        orig_linear = getattr(parent, leaf_attr)
        lora_layer = LoRALinear(
            base_layer=orig_linear,
            r=r,
            alpha=alpha,
            dropout=dropout,
        )
        setattr(parent, leaf_attr, lora_layer)

    # Step 3: Optionally unfreeze specified full submodules (e.g. in_proj, out_proj)
    unfrozen_modules: List[str] = []
    if trainable_modules:
        trainable_list = (
            [trainable_modules]
            if isinstance(trainable_modules, str)
            else list(trainable_modules)
        )
        replaced_set = set(linear_targets)
        matched_specs: set[str] = set()
        colliding_specs: set[str] = set()
        for name, submodule in module.named_modules():
            if not name:
                continue
            matching_for_name = [
                str(t).strip()
                for t in trainable_list
                if name == str(t).strip() or name.endswith(f".{str(t).strip()}")
            ]
            if not matching_for_name:
                continue
            if name in replaced_set or isinstance(submodule, LoRALinear):
                colliding_specs.update(matching_for_name)
                continue
            matched_specs.update(matching_for_name)
            # Unfreeze parameters that do not belong to a wrapped LoRALinear.base_layer
            lora_base_params = {
                id(p)
                for m in submodule.modules()
                if isinstance(m, LoRALinear)
                for p in m.base_layer.parameters()
            }
            for param in submodule.parameters():
                if id(param) not in lora_base_params:
                    param.requires_grad = True
            unfrozen_modules.append(name)

        for raw_spec in trainable_list:
            spec = str(raw_spec).strip()
            if spec in colliding_specs and spec not in matched_specs:
                msg = (
                    f"trainable_modules entry '{spec}' collided with LoRA-wrapped "
                    f"layer(s) in {type(module).__name__} and was skipped to keep "
                    "LoRA base weights frozen."
                )
                _log.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)
            elif spec not in matched_specs and spec not in colliding_specs:
                msg = (
                    f"trainable_modules entry '{spec}' matched no submodules in "
                    f"{type(module).__name__}."
                )
                _log.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)

    trainable_params = sum(
        p.numel() for p in module.parameters() if p.requires_grad
    )
    total_params = sum(p.numel() for p in module.parameters())
    trainable_pct = (
        100.0 * float(trainable_params) / float(total_params)
        if total_params > 0
        else 0.0
    )

    return {
        "replaced_layers": linear_targets,
        "unfrozen_modules": unfrozen_modules,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
    }
