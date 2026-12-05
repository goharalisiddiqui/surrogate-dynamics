"""Hugging Face revision catalog and resolution utilities for TinyTimeMixer (TTM)."""

from typing import Dict, List, Optional, Tuple

# Each entry maps a model_id -> list of (context_length, prediction_length, revision_name, is_ft, is_l1)
TTM_REVISION_CATALOG: Dict[str, List[Tuple[int, int, str, bool, bool]]] = {
    "ibm-granite/granite-timeseries-ttm-r1": [
        (512, 96, "main", False, False),
        (1024, 96, "1024_96_v1", False, False),
    ],
    "ibm-granite/granite-timeseries-ttm-r2": [
        # r2.1 fine-tuned / short-context branches
        (52, 16, "52-16-ft-r2.1", True, False),
        (52, 16, "52-16-ft-l1-r2.1", True, True),
        (90, 30, "90-30-ft-r2.1", True, False),
        (90, 30, "90-30-ft-l1-r2.1", True, True),
        (180, 60, "180-60-ft-l1-r2.1", True, True),
        (360, 60, "360-60-ft-l1-r2.1", True, True),
        (512, 48, "512-48-ft-r2.1", True, False),
        (512, 48, "512-48-ft-l1-r2.1", True, True),
        (512, 96, "512-96-ft-r2.1", True, False),
        (512, 96, "512-96-ft-l1-r2.1", True, True),
        # r2 standard branches
        (512, 96, "main", False, False),
        (512, 192, "512-192-r2", False, False),
        (512, 336, "512-336-r2", False, False),
        (512, 720, "512-720-r2", False, False),
        (1024, 96, "1024-96-r2", False, False),
        (1024, 192, "1024-192-r2", False, False),
        (1024, 336, "1024-336-r2", False, False),
        (1024, 720, "1024-720-r2", False, False),
        (1536, 96, "1536-96-r2", False, False),
        (1536, 192, "1536-192-r2", False, False),
        (1536, 336, "1536-336-r2", False, False),
        (1536, 720, "1536-720-r2", False, False),
    ],
    "ibm-research/ttm-research-r2": [
        (52, 16, "52-16-r2", False, False),
        (52, 16, "52-16-ft-r2.1", True, False),
        (90, 30, "90-30-r2", False, False),
        (90, 30, "90-30-ft-r2.1", True, False),
        (180, 60, "180-60-r2", False, False),
        (180, 60, "180-60-ft-r2.1", True, False),
        (360, 60, "360-60-r2", False, False),
        (360, 60, "360-60-ft-r2.1", True, False),
        (512, 48, "512-48-r2", False, False),
        (512, 48, "512-48-ft-r2.1", True, False),
        (512, 96, "main", False, False),
        (512, 192, "512-192-r2", False, False),
        (512, 336, "512-336-r2", False, False),
        (512, 720, "512-720-r2", False, False),
        (1024, 96, "1024-96-r2", False, False),
        (1024, 192, "1024-192-r2", False, False),
        (1024, 336, "1024-336-r2", False, False),
        (1024, 720, "1024-720-r2", False, False),
        (1536, 96, "1536-96-r2", False, False),
        (1536, 192, "1536-192-r2", False, False),
        (1536, 336, "1536-336-r2", False, False),
        (1536, 720, "1536-720-r2", False, False),
    ],
    "ibm-granite/granite-timeseries-ttm-r3": [
        (52, 16, "52-16-dec-52-r3", False, False),
        (90, 30, "90-30-dec-90-r3", False, False),
        (156, 16, "156-16-dec-52-r3", False, False),
        (180, 60, "180-60-dec-180-r3", False, False),
        (360, 60, "360-60-dec-360-r3", False, False),
        (512, 30, "512-30-dec-90-r3", False, False),
        (512, 48, "512-48-dec-512-r3", False, False),
        (512, 96, "512-96-dec-512-r3", False, False),
        (512, 336, "512-336-dec-512-r3", False, False),
        (768, 48, "768-48-dec-512-r3", False, False),
        (1024, 48, "1024-48-dec-512-r3", False, False),
        (1024, 96, "1024-96-r3", False, False),
        (1024, 720, "1024-720-r3", False, False),
        (1536, 96, "1536-96-r3", False, False),
        (1536, 720, "1536-720-r3", False, False),
        (2048, 96, "2048-96-r3", False, False),
        (2048, 720, "2048-720-r3", False, False),
        (2560, 96, "2560-96-r3", False, False),
        (2560, 720, "2560-720-r3", False, False),
        (3072, 96, "3072-96-r3", False, False),
        (3072, 720, "3072-720-r3", False, False),
    ],
}
TTM_REVISION_CATALOG["ibm-research/ttm-r3"] = list(
    TTM_REVISION_CATALOG["ibm-granite/granite-timeseries-ttm-r3"]
)


def resolve_ttm_revision(
    model_id: str,
    context_length: int,
    prediction_length: int,
    revision: Optional[str] = "auto",
    prefer_ft: bool = True,
    prefer_l1: bool = False,
) -> Optional[str]:
    """Resolve the best Hugging Face revision branch for a TTM model checkpoint.

    When ``revision`` is ``None`` or ``"auto"``, searches :data:`TTM_REVISION_CATALOG`
    for ``model_id`` and selects the checkpoint with the smallest
    ``pretrained_context_length >= context_length`` and smallest
    ``pretrained_prediction_length >= prediction_length``. If the requested
    ``(context_length, prediction_length)`` exceeds all catalog entries, falls
    back to the largest available checkpoint for that model repository.

    Parameters
    ----------
    model_id : str
        Hugging Face repository identifier or local directory path.
    context_length : int
        Requested input context window length.
    prediction_length : int
        Requested forecast horizon length.
    revision : str or None, optional
        Explicit revision name, or ``"auto"`` / ``None`` for automatic selection.
        Default is ``"auto"``.
    prefer_ft : bool, optional
        Whether to prefer ``ft`` (fine-tuned) r2.1 revisions when multiple branches
        share the same ``(context_length, prediction_length)``. Default is ``True``.
    prefer_l1 : bool, optional
        Whether to prefer L1-loss (``l1``) revisions when available. Default is ``False``.

    Returns
    -------
    str or None
        Resolved revision branch name, or ``None`` if ``model_id`` is not in the
        catalog and no explicit ``revision`` was provided.
    """
    if revision is not None and str(revision).strip().lower() not in ("auto", ""):
        return str(revision)

    entries = TTM_REVISION_CATALOG.get(model_id)
    if not entries:
        return None

    # Filter candidates where pretrained_context_length >= context_length and pretrained_prediction_length >= prediction_length
    valid = [
        e
        for e in entries
        if e[0] >= int(context_length) and e[1] >= int(prediction_length)
    ]

    if not valid:
        # Fall back to candidates with largest context_length and prediction_length
        valid = list(entries)
        valid.sort(
            key=lambda e: (
                -e[0],
                -e[1],
                0 if (e[3] == prefer_ft) else 1,
                0 if (e[4] == prefer_l1) else 1,
            )
        )
        return valid[0][2]

    valid.sort(
        key=lambda e: (
            e[0],
            e[1],
            0 if (e[3] == prefer_ft) else 1,
            0 if (e[4] == prefer_l1) else 1,
        )
    )
    return valid[0][2]
