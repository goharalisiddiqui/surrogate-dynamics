"""Shared molecular topology helpers for per-element distribution analysis and evaluation."""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_ELEMENT_SYMBOLS: Dict[int, str] = {
    1: "H",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    15: "P",
    16: "S",
    17: "Cl",
    35: "Br",
    53: "I",
}


def _is_multispecies_decoder(dec: Any) -> bool:
    """Return ``True`` if ``dec`` exposes multi-species topology metadata."""
    if dec is None:
        return False
    if bool(getattr(dec, "is_multispecies", False)):
        return True
    for attr in ("species_bond_index", "species_angle_index", "species_torsion_index"):
        table = getattr(dec, attr, None)
        if isinstance(table, dict) and len(table) > 1:
            return True
    return False


def _is_multispecies_aligner(aligner: Any) -> bool:
    """Return ``True`` if ``aligner`` holds multi-species permutation tables."""
    if aligner is None:
        return False
    if bool(getattr(aligner, "is_multispecies", False)):
        return True
    sp_counts = getattr(aligner, "species_num_automorphisms", None)
    if isinstance(sp_counts, dict) and len(sp_counts) > 1:
        return True
    return False


def resolve_species_topology_indices(
    embedding_model: Any,
    species_id: Optional[int] = None,
) -> Dict[str, List[List[int]]]:
    """Extract atom-index tuples for bonds, angles, and dihedrals from a BGE decoder.

    Parameters
    ----------
    embedding_model : Any
        Encoder-decoder model (e.g. ``BondGraphEncoderDecoder``) or ``None``.
    species_id : int, optional
        Species identifier for multi-species decoders. When ``None`` on a
        multi-species decoder, returns ``{}`` instead of falling back to
        Species 0 metadata.

    Returns
    -------
    dict of str to list of list of int
        Mapping with any available keys among ``"bonds"``, ``"angles"``, and
        ``"dihedrals"``.
    """
    if embedding_model is None:
        return {}
    dec = getattr(embedding_model, "decoder_net", None)
    if dec is None:
        return {}

    out: Dict[str, List[List[int]]] = {}
    if _is_multispecies_decoder(dec):
        if species_id is None:
            return {}
        sid = int(species_id)
        for key, attr in (
            ("bonds", "species_bond_index"),
            ("angles", "species_angle_index"),
            ("dihedrals", "species_torsion_index"),
        ):
            table = getattr(dec, attr, None)
            if isinstance(table, dict) and sid in table:
                out[key] = [list(map(int, row)) for row in table[sid]]
        return out

    for key, attr in (
        ("bonds", "bond_index"),
        ("angles", "angle_index"),
        ("dihedrals", "torsion_index"),
    ):
        arr = getattr(dec, attr, None)
        if arr is not None and len(arr) > 0:
            out[key] = [list(map(int, row)) for row in arr]
    return out


def resolve_species_atomic_numbers(
    embedding_model: Any,
    species_id: Optional[int] = None,
) -> Optional[List[int]]:
    """Attempt to extract integer atomic numbers for ``species_id`` from a BGE decoder.

    Parameters
    ----------
    embedding_model : Any
        Encoder-decoder model (e.g. ``BondGraphEncoderDecoder``) or ``None``.
    species_id : int, optional
        Species identifier for multi-species decoders. When ``None`` on a
        multi-species decoder, returns ``None`` instead of falling back to
        Species 0 metadata.

    Returns
    -------
    list of int or None
        List of atomic numbers per atom, or ``None`` if unavailable or non-integer.
    """
    if embedding_model is None:
        return None
    dec = getattr(embedding_model, "decoder_net", None)
    if dec is None:
        return None

    tmpl_x = None
    if _is_multispecies_decoder(dec):
        if species_id is None:
            return None
        tmpl_x = getattr(dec, f"template_x_sp_{int(species_id)}", None)
    else:
        if species_id is not None and hasattr(dec, f"template_x_sp_{int(species_id)}"):
            tmpl_x = getattr(dec, f"template_x_sp_{int(species_id)}")
        elif hasattr(dec, "template_x"):
            tmpl_x = getattr(dec, "template_x")
    if tmpl_x is None:
        return None

    arr = (
        tmpl_x.detach().cpu().numpy()
        if hasattr(tmpl_x, "detach")
        else np.asarray(tmpl_x)
    )
    if arr.ndim < 1 or arr.shape[0] == 0:
        return None
    col0 = arr[:, 0] if arr.ndim >= 2 else arr
    if not np.all(np.isfinite(col0)):
        return None
    rounded = np.rint(col0)
    if not np.allclose(col0, rounded, atol=1e-4):
        return None
    z_list = [int(z) for z in rounded.tolist()]
    if all(1 <= z <= 118 for z in z_list):
        return z_list
    return None


def _canonical_atom_tuple(atom_tuple: Sequence[int]) -> Tuple[int, ...]:
    """Return canonical undirected form of a bond, angle, or dihedral atom tuple."""
    t = tuple(int(a) for a in atom_tuple)
    rev = t[::-1]
    return t if t <= rev else rev


def format_atom_tuple(
    atom_tuple: Sequence[int],
    atomic_numbers: Optional[Sequence[int]] = None,
) -> str:
    """Format an atom-index tuple as e.g. ``'C0-O4'`` or ``'0-4'``.

    Parameters
    ----------
    atom_tuple : sequence of int
        Atom indices defining a bond, angle, or dihedral.
    atomic_numbers : sequence of int, optional
        Optional per-atom atomic numbers for element prefixes.

    Returns
    -------
    str
        Compact hyphen-separated atom label.
    """
    parts: List[str] = []
    for a in atom_tuple:
        idx = int(a)
        if atomic_numbers is not None and 0 <= idx < len(atomic_numbers):
            sym = _ELEMENT_SYMBOLS.get(int(atomic_numbers[idx]), "")
            parts.append(f"{sym}{idx}" if sym else str(idx))
        else:
            parts.append(str(idx))
    return "-".join(parts)


def deduplicate_symmetric_columns(
    arr: np.ndarray,
    atom_tuples: Optional[Sequence[Sequence[int]]] = None,
    coord_prefix: str = "Elem",
    atomic_numbers: Optional[Sequence[int]] = None,
    deduplicate: bool = True,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, List[int], List[str]]:
    """Trim all-NaN padding columns, optionally deduplicate bidirectional edge pairs, and label elements.

    In ``BondGraphDataset`` and ``TopologyLabeler``, angles and torsions are emitted
    as consecutive bidirectional edge pairs ``(2k, 2k+1)`` with identical scalar values.
    This helper removes padding columns and collapses duplicate pairs so each unique
    physical bond, angle, or dihedral is represented exactly once.

    Parameters
    ----------
    arr : numpy.ndarray
        2-D array of shape ``(n_frames, n_cols)`` (1-D arrays are promoted to ``(n_frames, 1)``).
    atom_tuples : sequence of sequence of int, optional
        Atom-index tuples corresponding to each column (length ``<= n_cols``).
    coord_prefix : str, default ``"Elem"``
        Short prefix used in display labels (e.g., ``"Bond"``, ``"Angle"``, ``"Dihedral"``).
    atomic_numbers : sequence of int, optional
        Optional per-atom atomic numbers for labeling (e.g., ``"C0-C1"``).
    deduplicate : bool, default True
        Whether to deduplicate identical bidirectional edge pairs.
    tol : float, default 1e-10
        Absolute tolerance when detecting identical consecutive column pairs without
        ``atom_tuples``.

    Returns
    -------
    tuple of (numpy.ndarray, list of int, list of str)
        - ``clean_arr``: 2-D array ``(n_frames, n_unique)``.
        - ``kept_indices``: Original column indices kept in ``clean_arr``.
        - ``labels``: Human-readable display label for each kept column.
    """
    arr_2d = np.asarray(arr, dtype=np.float64)
    if arr_2d.ndim == 1:
        arr_2d = arr_2d[:, np.newaxis]
    elif arr_2d.ndim > 2:
        arr_2d = arr_2d.reshape(-1, arr_2d.shape[-1])

    n_cols = arr_2d.shape[1]
    if n_cols == 0:
        return arr_2d, [], []

    # Step 1: Drop all-NaN padding columns (e.g., multi-species decoder padding)
    valid_cols = [c for c in range(n_cols) if np.any(np.isfinite(arr_2d[:, c]))]
    if not valid_cols:
        return arr_2d[:, :0], [], []

    has_tuples = atom_tuples is not None and len(atom_tuples) > max(valid_cols)

    # Step 2: Deduplicate bidirectional pairs
    kept: List[int] = []
    if deduplicate:
        if has_tuples and atom_tuples is not None:
            seen_canon = set()
            for c in valid_cols:
                canon = _canonical_atom_tuple(atom_tuples[c])
                if canon not in seen_canon:
                    seen_canon.add(canon)
                    kept.append(c)
        elif len(valid_cols) >= 2 and len(valid_cols) % 2 == 0:
            sub = arr_2d[:, valid_cols]
            if np.allclose(
                sub[:, 0::2], sub[:, 1::2], atol=tol, rtol=0.0, equal_nan=True
            ):
                kept = valid_cols[0::2]
            else:
                kept = valid_cols
        else:
            kept = valid_cols
    else:
        kept = valid_cols

    labels: List[str] = []
    for elem_i, orig_c in enumerate(kept):
        if has_tuples and atom_tuples is not None and orig_c < len(atom_tuples):
            atom_str = format_atom_tuple(atom_tuples[orig_c], atomic_numbers)
            labels.append(f"{coord_prefix} {elem_i} ({atom_str})")
        else:
            labels.append(f"{coord_prefix} {elem_i}")

    return arr_2d[:, kept], kept, labels


def js_similarity_from_jsd(jsd: float) -> float:
    """Convert Jensen-Shannon divergence (nats in ``[0, ln 2]``) to a ``[0, 1]`` similarity score.

    Uses the bounded Jensen-Shannon distance $\\sqrt{\\mathrm{JSD} / \\ln 2}$ so
    ``1.0`` denotes identical distributions and ``0.0`` denotes completely disjoint
    distributions.

    Parameters
    ----------
    jsd : float
        Jensen-Shannon divergence in nats.

    Returns
    -------
    float
        Similarity score in ``[0.0, 1.0]``, or ``nan`` if ``jsd`` is not finite.
    """
    if not np.isfinite(jsd):
        return float("nan")
    dist = math.sqrt(max(0.0, float(jsd)) / math.log(2.0))
    return float(max(0.0, min(1.0, 1.0 - dist)))


def get_species_coord_permutations(
    embedding_model: Any,
    species_id: Optional[int] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Retrieve internal-coordinate automorphism permutation tables for a species.

    Uses ``embedding_model.automorphism_aligner`` when already precomputed, or
    falls back to :func:`collective_encoder.datasets.utils.automorphisms.build_internal_coord_permutations`.

    Parameters
    ----------
    embedding_model : Any
        Encoder-decoder model (e.g. ``BondGraphEncoderDecoder``).
    species_id : int, optional
        Species identifier.

    Returns
    -------
    dict of str to numpy.ndarray or None
        Dictionary with keys ``"bonds"`` ``(K, N_bonds)``, ``"angles"``
        ``(K, N_angles)``, and ``"dihedrals"`` ``(K, N_torsions)`` of integer
        gather indices, or ``None`` if unavailable or trivial (``K <= 1``).
    """
    if embedding_model is None:
        return None

    dec = getattr(embedding_model, "decoder_net", None)
    aligner = getattr(embedding_model, "automorphism_aligner", None)
    is_ms = _is_multispecies_decoder(dec) or _is_multispecies_aligner(aligner)
    if is_ms and species_id is None:
        return None

    if aligner is not None:
        if species_id is not None and hasattr(aligner, "_get_species_perms"):
            perms = aligner._get_species_perms(int(species_id))
            if perms is not None:
                if perms["bond_perm"].shape[0] > 1:
                    return {
                        "bonds": perms["bond_perm"].detach().cpu().numpy(),
                        "angles": perms["angle_perm"].detach().cpu().numpy(),
                        "dihedrals": perms["torsion_perm"].detach().cpu().numpy(),
                    }
                return None
        if not is_ms:
            def_bond = getattr(aligner, "_default_bond_perm", None)
            def_angle = getattr(aligner, "_default_angle_perm", None)
            def_torsion = getattr(aligner, "_default_torsion_perm", None)
            if (
                def_bond is not None
                and def_angle is not None
                and def_torsion is not None
                and def_bond.shape[0] > 1
            ):
                return {
                    "bonds": def_bond.detach().cpu().numpy(),
                    "angles": def_angle.detach().cpu().numpy(),
                    "dihedrals": def_torsion.detach().cpu().numpy(),
                }

    topo = resolve_species_topology_indices(embedding_model, species_id)
    z_list = resolve_species_atomic_numbers(embedding_model, species_id)
    if (
        z_list is None
        or "bonds" not in topo
        or "angles" not in topo
        or "dihedrals" not in topo
    ):
        return None

    try:
        from collective_encoder.datasets.utils.automorphisms import (
            build_internal_coord_permutations,
        )

        perms_t, _ = build_internal_coord_permutations(
            atomic_numbers=z_list,
            label_indices=(topo["bonds"], topo["angles"], topo["dihedrals"]),
        )
        if perms_t["bond_perm"].shape[0] <= 1:
            return None
        return {
            "bonds": perms_t["bond_perm"].detach().cpu().numpy(),
            "angles": perms_t["angle_perm"].detach().cpu().numpy(),
            "dihedrals": perms_t["torsion_perm"].detach().cpu().numpy(),
        }
    except Exception:
        return None
