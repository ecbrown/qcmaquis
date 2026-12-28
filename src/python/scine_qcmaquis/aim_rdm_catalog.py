# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Build exact-state AIM RDM archive metadata for scalar QCMaquis exports."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np


_LIFECYCLE_FIELDS = (
    ("solved", "has_solved", "solved_status", "solved_reason", "solved", "not_solved"),
    ("converged", "has_converged", "convergence_status", "convergence_reason",
     "converged", "not_converged"),
    ("selected", "has_selected", "selection_status", "selection_reason",
     "selected", "not_selected"),
)


def _lifecycle_metadata(state_identity: Mapping[str, Any]) -> Dict[str, Any]:
    """Return lifecycle values without treating absent evidence as success."""
    result: Dict[str, Any] = {}
    for field, has_field, status_field, reason_field, true_status, false_status in _LIFECYCLE_FIELDS:
        present = field in state_identity
        value = bool(state_identity[field]) if present else False
        status = str(state_identity.get(
            status_field, true_status if value else false_status if present else "unknown"
        )).strip().lower()
        expected = true_status if value else false_status if present else "unknown"
        if status != expected:
            raise ValueError(f"{status_field} must be {expected!r} for the supplied {field} evidence")
        default_reason = (
            f"Explicit {field} flag supplied without a provenance reason."
            if present else f"The caller did not provide {field} lifecycle information."
        )
        reason = str(state_identity.get(reason_field, default_reason)).strip()
        if not reason:
            reason = default_reason
        result[has_field] = int(present)
        result[field] = int(value)
        result[status_field] = status
        result[reason_field] = reason
    return result


STATE_TEXT_CAP = 127  # bytes AIM keeps of a state text field (AIM_WFX_STATE_TEXT_CAP is 128 with the terminator)

COVERAGE_AVAILABLE = "AVAILABLE"
COVERAGE_ACTIVE_SPACE_ONLY = "ACTIVE_SPACE_ONLY"
COVERAGE_NOT_EXPORTED = "NOT_EXPORTED"
COVERAGE_NOT_APPLICABLE = "NOT_APPLICABLE"


def _check_text(name: str, value: str) -> str:
    if len(value.encode("utf-8")) > STATE_TEXT_CAP:
        raise ValueError(f"state field {name} exceeds {STATE_TEXT_CAP} bytes; put the detail in the coverage reason")
    return value


def _state_record(identity: Mapping[str, Any]) -> Dict[str, Any]:
    required = ("state_id", "native_root", "root_index_base", "symmetry", "spin_sector")
    missing = [key for key in required if key not in identity]
    if missing:
        raise ValueError(f"state identity is missing required fields: {', '.join(missing)}")
    state_id = int(identity["state_id"])
    native_root = int(identity["native_root"])
    root_index_base = int(identity["root_index_base"])
    symmetry = str(identity["symmetry"]).strip()
    spin_sector = str(identity["spin_sector"]).strip()
    if state_id < 0 or root_index_base not in (0, 1) or native_root < root_index_base:
        raise ValueError("state identity has an invalid id or native root convention")
    if not symmetry or not spin_sector:
        raise ValueError("resolved QCMaquis state identity requires symmetry and spin sector")
    has_weight = "ensemble_weight" in identity
    state = {
        "state_id": state_id,
        "producer": _check_text("producer", str(identity.get("producer", "QCMaquis"))),
        "method": _check_text("method", str(identity.get("method", "DMRG-SCF"))),
        "has_native_root": 1,
        "native_root": native_root,
        "root_index_base": root_index_base,
        "root_resolved": 1,
        "has_ensemble_id": int("ensemble_id" in identity),
        "ensemble_id": int(identity.get("ensemble_id", -1)),
        "ensemble_label": _check_text("ensemble_label", str(identity.get("ensemble_label", ""))),
        "has_ensemble_member": int("ensemble_member" in identity),
        "ensemble_member": int(bool(identity.get("ensemble_member", False))),
        "has_ensemble_weight": int(has_weight),
        "ensemble_weight": float(identity.get("ensemble_weight", 0.0)),
        "has_multiplicity": int("multiplicity" in identity),
        "multiplicity": int(identity.get("multiplicity", 0)),
        "has_spin_projection": int("spin_projection" in identity),
        "spin_projection": float(identity.get("spin_projection", 0.0)),
        "symmetry": _check_text("symmetry", symmetry),
        "spin_sector": _check_text("spin_sector", spin_sector),
        "label": _check_text("label", str(identity.get("label", "QCMaquis selected native root"))),
        "data_status": _check_text("data_status", str(identity.get("data_status", ""))),
        "has_energy": int("energy_hartree" in identity),
        "energy_hartree": float(identity.get("energy_hartree", 0.0)),
    }
    state.update(_lifecycle_metadata(identity))
    unresolved = [name for flag, name in (("has_solved", "solved"), ("has_converged", "convergence"))
                  if not state[flag]]
    if unresolved and not state["data_status"]:
        state["data_status"] = _check_text("data_status", "no evidence of: " + ", ".join(unresolved))
    if state["has_energy"] and not np.isfinite(state["energy_hartree"]):
        raise ValueError("state energy must be finite")
    if state["has_multiplicity"] and state["multiplicity"] < 1:
        raise ValueError("state multiplicity must be positive")
    if state["converged"] and not state["solved"]:
        raise ValueError("a converged state must be solved")
    if state["has_ensemble_id"] and state["ensemble_id"] < 0:
        raise ValueError("ensemble id must be nonnegative")
    if (state["has_ensemble_id"] or state["has_ensemble_weight"]) and not state["ensemble_member"]:
        raise ValueError("an ensemble id or weight belongs to a member of the ensemble only")
    if state["ensemble_member"] and not state["has_ensemble_id"]:
        raise ValueError("an ensemble member needs an ensemble id")
    if has_weight and not (np.isfinite(state["ensemble_weight"]) and state["ensemble_weight"] >= 0.0):
        raise ValueError("ensemble weight must be finite and nonnegative (zero is a valid weight)")
    return state


def _coverage_records(state_id: int, active_only: bool, n_core: int, n_active: int,
                      reconstructed: bool = False) -> List[Dict[str, Any]]:
    """One coverage record per rank and density kind the exporter does or does not carry."""
    electron = "electron"
    response = "a DMRG state has no orbital-response (Z-vector) density; the density is the unrelaxed one"
    pair_reason = None
    if reconstructed:
        pair_reason = (
            "the pair density over all exported orbitals is built from the %d doubly occupied inactive "
            "orbitals as a closed determinant uncorrelated with the %d active orbitals, whose own 2-RDM is "
            "exported; trace, contraction and the energy contraction were checked" % (n_core, n_active)
        )
    elif active_only:
        pair_reason = (
            "the 2-RDM covers the %d active orbitals; the %d inactive orbitals are doubly occupied in the "
            "exported 1-RDM and uncorrelated with the active space, so the full pair density is a closed-shell "
            "reconstruction that is not exported as a tensor" % (n_active, n_core)
        )
    rows = [
        (1, "CI_UNRELAXED", COVERAGE_AVAILABLE, None),
        (2, "CI_UNRELAXED", COVERAGE_ACTIVE_SPACE_ONLY if active_only else COVERAGE_AVAILABLE, pair_reason),
        (3, "CI_UNRELAXED", COVERAGE_NOT_EXPORTED, "QCMaquis can measure the 3-RDM but this exporter does not write it"),
        (4, "CI_UNRELAXED", COVERAGE_NOT_EXPORTED, "QCMaquis can measure the 4-RDM but this exporter does not write it"),
        (1, "ZVEC_RELAXED", COVERAGE_NOT_APPLICABLE, response),
        (2, "ZVEC_RELAXED", COVERAGE_NOT_APPLICABLE, response),
    ]
    return [
        {
            "state_id": state_id,
            "rank": rank,
            "species_by_leg": [electron] * rank,
            "density_kind": kind,
            "status": status,
            "reason": reason,
        }
        for rank, kind, status, reason in rows
    ]


def build_state_archive(
    states: Sequence[Mapping[str, Any]],
    *,
    mo_primitive_coeffs: np.ndarray,
    active_mo_indices_0based: Sequence[int],
    n_core: int,
    n_electrons: float,
) -> Dict[str, Any]:
    """Bind every exported root to its 1- and 2-RDM blocks, with the coverage of what is not exported.

    ``states`` holds one mapping per root: ``identity`` (the AIM state-catalog fields; see
    ``_state_record``), ``rdm1_full`` (spin-summed 1-RDM over all exported MOs) and
    ``rdm2_active_chemist`` (spin-summed 2-RDM over the active MOs, PySCF order); an optional
    ``rdm2_full_chemist`` (the same over all exported MOs, from a verified reconstruction of the
    inactive determinant) replaces the active-space tensor in the archive and makes the pair
    density cover every exported orbital. The legacy
    WFX block ordinal of root ``k`` is ``k + 1``, separate from the file-local ``state_id``.
    """
    if not states:
        raise ValueError("state catalog needs at least one state")
    coeff = np.asarray(mo_primitive_coeffs, dtype=np.float64)
    active = np.asarray(active_mo_indices_0based, dtype=np.int64).reshape(-1)
    n_mo = coeff.shape[0] if coeff.ndim == 2 else -1
    if coeff.ndim != 2:
        raise ValueError("state catalog requires full-space MO coefficients")
    if active.size == 0 or np.any(active < 0) or np.any(active >= n_mo) or np.unique(active).size != active.size:
        raise ValueError("state catalog active MO map is invalid")
    if not np.isfinite(n_electrons) or n_electrons < 0.0:
        raise ValueError("state catalog electron count must be finite and nonnegative")
    full_two_rdm = active.size == n_mo and np.array_equal(active, np.arange(n_mo))
    n_active_electrons = max(0.0, float(n_electrons) - 2.0 * int(n_core))

    records: List[Dict[str, Any]] = []
    links: List[Dict[str, Any]] = []
    catalog: List[Dict[str, Any]] = []
    coverage: List[Dict[str, Any]] = []
    maps: List[Dict[str, Any]] = [{
        "basis_id": "mo_basis",
        "parent_basis_id": "primitive_basis",
        "state_id": -1,
        "n_parent_functions": int(coeff.shape[1]),
        "n_functions": int(n_mo),
        "coefficients_real": coeff.T.reshape(-1),
        "coefficients_imag": None,
        "active_to_parent": None,
    }]
    roots = [{"basis_id": "primitive_basis", "n_functions": int(coeff.shape[1])}]
    seen_ids = set()
    reconstructed_ids = set()
    selected = 0

    def add_record(state_id: int, ordinal: int, record_id: int, rank: int, basis_id: str, values: np.ndarray,
                   dimensions: Sequence[int], expected_trace: float,
                   source_permutation: Optional[Sequence[int]] = None, scope: Optional[str] = None) -> None:
        records.append({
            "record_id": record_id,
            "bra_state_id": state_id,
            "ket_state_id": state_id,
            "rank": rank,
            "density_kind": "CI_UNRELAXED",
            "normalization": "particle_counting",
            "basis_scope": scope or ("full" if rank == 1 or full_two_rdm else "active_space"),
            "representation": "real",
            "index_convention": "aim.rdm.normal_ordered.v1",
            "source_index_convention": "pyscf.chemist.pqrs" if source_permutation else None,
            "source_axis_permutation": list(source_permutation) if source_permutation else None,
            "metric_convention": "orthonormal_delta",
            "label": "QCMaquis native CI_UNRELAXED RDM",
            "dimensions": list(map(int, dimensions)),
            "species_by_axis": ["electron"] * (2 * rank),
            "basis_by_axis": [basis_id] * (2 * rank),
            "real_values": np.asarray(values, dtype=np.float64).reshape(-1),
            "expected_trace_real": float(expected_trace),
            "expected_trace_imag": 0.0,
            "trace_tolerance": 1.0e-10,
        })
        links.append({
            "state_id": state_id,
            "record_id": record_id,
            "rank": rank,
            "wfx_ordinal": ordinal,
            "density_kind": "CI_UNRELAXED",
            "storage": "RDM_BLOCK",
        })

    for index, item in enumerate(states):
        state = _state_record(item["identity"])
        state_id = state["state_id"]
        if state_id in seen_ids:
            raise ValueError(f"state id {state_id} occurs twice in the catalog")
        seen_ids.add(state_id)
        selected += int(state["selected"])
        dm1 = np.asarray(item["rdm1_full"], dtype=np.float64)
        dm2 = np.asarray(item["rdm2_active_chemist"], dtype=np.float64)
        if dm1.shape != (n_mo, n_mo):
            raise ValueError("state catalog requires a full-space 1-RDM for every state")
        if dm2.shape != (active.size,) * 4:
            raise ValueError("state catalog requires an active-space chemist-order 2-RDM for every state")
        active_basis_id = "mo_basis" if full_two_rdm else f"active_mo_basis_{state_id}"
        ordinal = index + 1
        full_pair = item.get("rdm2_full_chemist")
        add_record(state_id, ordinal, 2 * index, 1, "mo_basis", dm1, (n_mo, n_mo), n_electrons)
        if full_pair is not None and not full_two_rdm:
            full_pair = np.asarray(full_pair, dtype=np.float64)
            if full_pair.shape != (n_mo,) * 4:
                raise ValueError("a reconstructed pair density must cover every exported orbital")
            # chemist [p,q,r,s] = <p+ r+ s q> becomes the canonical axes [p,r,q,s]
            add_record(state_id, ordinal, 2 * index + 1, 2, "mo_basis", np.transpose(full_pair, (0, 2, 1, 3)),
                       (n_mo,) * 4, float(n_electrons) * max(0.0, float(n_electrons) - 1.0), (0, 2, 1, 3),
                       scope="full")
            reconstructed_ids.add(state_id)
        else:
            add_record(state_id, ordinal, 2 * index + 1, 2, active_basis_id, np.transpose(dm2, (0, 2, 1, 3)),
                       (active.size,) * 4, n_active_electrons * max(0.0, n_active_electrons - 1.0), (0, 2, 1, 3))
        if not full_two_rdm and state_id not in reconstructed_ids:
            selection = np.zeros((n_mo, active.size), dtype=np.float64)
            selection[active, np.arange(active.size)] = 1.0
            maps.append({
                "basis_id": active_basis_id,
                "parent_basis_id": "mo_basis",
                "state_id": state_id,
                "n_parent_functions": int(n_mo),
                "n_functions": int(active.size),
                "coefficients_real": selection.reshape(-1),
                "coefficients_imag": None,
                "active_to_parent": active.astype(np.uint64),
            })
        catalog.append(state)
        coverage.extend(_coverage_records(
            state_id, not full_two_rdm and state_id not in reconstructed_ids, int(n_core), int(active.size),
            reconstructed=state_id in reconstructed_ids))
    if len(states) > 1 and selected != 1:
        raise ValueError("a catalog of several states must select exactly one of them")
    if selected > 1:
        raise ValueError("at most one state can be selected")
    return {
        "states": catalog,
        "records": records,
        "links": links,
        "roots": roots,
        "maps": maps,
        "coverage": coverage,
        "wfx_orbital_basis_id": "mo_basis",
    }


def build_scalar_state_archive(
    state_identity: Mapping[str, Any],
    *,
    mo_primitive_coeffs: np.ndarray,
    rdm1_full: np.ndarray,
    rdm2_active_chemist: np.ndarray,
    active_mo_indices_0based: Sequence[int],
    n_electrons: float,
) -> Dict[str, Any]:
    """Bind one explicitly identified scalar root to its 1- and 2-RDM blocks.

    The legacy QCMaquis block ordinals are one-based; this archive uses the
    same ordinal while carrying a separate stable, file-local ``state_id``.
    """
    return build_state_archive(
        [{"identity": state_identity, "rdm1_full": rdm1_full, "rdm2_active_chemist": rdm2_active_chemist}],
        mo_primitive_coeffs=mo_primitive_coeffs,
        active_mo_indices_0based=active_mo_indices_0based,
        n_core=int(state_identity.get("n_core", 0)),
        n_electrons=n_electrons,
    )


def _tag(name: str, value: Any) -> str:
    return f"<{name}>\n {value}\n</{name}>\n"


def _text_tag(name: str, value: Any) -> str:
    escaped = (str(value).replace("&", "&amp;").replace("<", "&lt;")
               .replace(">", "&gt;").replace('"', "&quot;").replace("'", "&apos;"))
    return _tag(name, escaped)


def _real_tag(name: str, values: Sequence[float]) -> str:
    data = np.asarray(values, dtype=np.float64).reshape(-1)
    return f"<{name}>\n" + " ".join(f"{float(value):.17e}" for value in data) + f"\n</{name}>\n"


def _put_str_scalar(grp: Any, name: str, value: str) -> None:
    import h5py

    encoded = str(value).encode("ascii", errors="replace")
    dtype = h5py.string_dtype(encoding="ascii", length=len(encoded) + 1)
    grp.create_dataset(name, data=np.bytes_(encoded), dtype=dtype)


def _put_i32_scalar(grp: Any, name: str, value: int) -> None:
    grp.create_dataset(name, data=np.int32(value), dtype=np.dtype("<i4"))


def _put_i64_scalar(grp: Any, name: str, value: int) -> None:
    grp.create_dataset(name, data=np.int64(value), dtype=np.dtype("<i8"))


def _put_f64_scalar(grp: Any, name: str, value: float) -> None:
    grp.create_dataset(name, data=np.float64(value), dtype=np.dtype("<f8"))


def _put_f64_arr(grp: Any, name: str, values: Sequence[float]) -> None:
    grp.create_dataset(name, data=np.asarray(values, dtype=np.dtype("<f8")))


def state_archive_wfx_text(archive: Mapping[str, Any]) -> str:
    """Serialize the archive using the structured AIM-WFX extension tags."""
    parts = [_text_tag("AIM RDM WFX Orbital Basis ID", archive["wfx_orbital_basis_id"])]
    parts.append("<AIM RDM State Catalog>\n")
    for state in archive["states"]:
        parts.append("<AIM State Identity Record>\n")
        parts.append(_tag("AIM State ID", state["state_id"]))
        for field, tag in (("producer", "AIM Producer"), ("method", "AIM Method")):
            if state[field]:
                parts.append(_text_tag(tag, state[field]))
        parts.append(_tag("AIM Has Native Root", state["has_native_root"]))
        parts.append(_tag("AIM Native Root", state["native_root"]))
        parts.append(_tag("AIM Native Root Index Base", state["root_index_base"]))
        parts.append(_tag("AIM Native Root Resolved", state["root_resolved"]))
        for field, tag in (("symmetry", "AIM State Symmetry"), ("spin_sector", "AIM State Spin Sector")):
            if state[field]:
                parts.append(_text_tag(tag, state[field]))
        parts.append(_tag("AIM Has State Multiplicity", state["has_multiplicity"]))
        if state["has_multiplicity"]:
            parts.append(_tag("AIM State Multiplicity", state["multiplicity"]))
        parts.append(_tag("AIM Has State Spin Projection", state["has_spin_projection"]))
        if state["has_spin_projection"]:
            parts.append(_tag("AIM State Spin Projection", f"{state['spin_projection']:.17e}"))
        if state["label"]:
            parts.append(_text_tag("AIM State Label", state["label"]))
        parts.append(_tag("AIM Has State Energy", state["has_energy"]))
        if state["has_energy"]:
            parts.append(_tag("AIM State Energy Hartree", f"{state['energy_hartree']:.17e}"))
        parts.append(_tag("AIM Has Ensemble ID", state["has_ensemble_id"]))
        if state["has_ensemble_id"]:
            parts.append(_tag("AIM Ensemble ID", state["ensemble_id"]))
        parts.append(_tag("AIM Has Ensemble Member", state["has_ensemble_member"]))
        if state["has_ensemble_member"]:
            parts.append(_tag("AIM Ensemble Member", state["ensemble_member"]))
        parts.append(_tag("AIM Has Ensemble Weight", state["has_ensemble_weight"]))
        if state["has_ensemble_weight"]:
            parts.append(_tag("AIM Ensemble Weight", f"{state['ensemble_weight']:.17e}"))
        for field, tag in (("ensemble_label", "AIM Ensemble Label"), ("data_status", "AIM State Data Status")):
            if state.get(field):
                parts.append(_text_tag(tag, state[field]))
        parts.extend((_tag("AIM State Solved", state["solved"]),
                      _tag("AIM State Converged", state["converged"]),
                      _tag("AIM State Selected", state["selected"])))
        for has_field, has_tag, status_field, status_tag, reason_field, reason_tag in (
            ("has_solved", "AIM Has State Solved Evidence", "solved_status",
             "AIM State Solved Status", "solved_reason", "AIM State Solved Reason"),
            ("has_converged", "AIM Has State Convergence Evidence", "convergence_status",
             "AIM State Convergence Status", "convergence_reason", "AIM State Convergence Reason"),
            ("has_selected", "AIM Has State Selection Evidence", "selection_status",
             "AIM State Selection Status", "selection_reason", "AIM State Selection Reason"),
        ):
            parts.append(_tag(has_tag, state[has_field]))
            parts.append(_text_tag(status_tag, state[status_field]))
            parts.append(_text_tag(reason_tag, state[reason_field]))
        for link in archive["links"]:
            if link["state_id"] != state["state_id"]:
                continue
            parts.append("<AIM RDM Block Link>\n")
            parts.extend((_tag("AIM RDM Record ID", link["record_id"]),
                          _tag("AIM RDM Rank", link["rank"]),
                          _text_tag("AIM Density Kind", link["density_kind"]),
                          _tag("AIM WFX State Ordinal", link["wfx_ordinal"]),
                          _text_tag("AIM RDM Storage", link["storage"]),
                          "</AIM RDM Block Link>\n"))
        parts.append("</AIM State Identity Record>\n")
    parts.append("</AIM RDM State Catalog>\n")

    parts.append("<AIM RDM Basis Maps>\n")
    for root in archive["roots"]:
        parts.extend(("<AIM RDM Basis Root>\n",
                      _text_tag("AIM RDM Basis ID", root["basis_id"]),
                      _tag("AIM RDM Basis Function Count", root["n_functions"]),
                      "</AIM RDM Basis Root>\n"))
    for basis_map in archive["maps"]:
        parts.extend(("<AIM RDM Basis Map>\n",
                      _text_tag("AIM RDM Basis ID", basis_map["basis_id"]),
                      _text_tag("AIM RDM Parent Basis ID", basis_map["parent_basis_id"]),
                      _tag("AIM State ID", basis_map["state_id"]),
                      _tag("AIM RDM Parent Function Count", basis_map["n_parent_functions"]),
                      _tag("AIM RDM Function Count", basis_map["n_functions"]),
                      _real_tag("AIM RDM Coefficients Real", basis_map["coefficients_real"])))
        if basis_map["coefficients_imag"] is not None:
            parts.append(_real_tag("AIM RDM Coefficients Imag", basis_map["coefficients_imag"]))
        if basis_map["active_to_parent"] is not None:
            parts.append(_tag("AIM Active-to-Parent Map", " ".join(
                str(int(value)) for value in basis_map["active_to_parent"])))
        parts.append("</AIM RDM Basis Map>\n")
    parts.append("</AIM RDM Basis Maps>\n")

    parts.append("<AIM RDM Tensor Blocks>\n")
    for record in archive["records"]:
        parts.append("<AIM RDM Tensor Block>\n")
        for field, tag in (("record_id", "AIM RDM Record ID"),
                           ("bra_state_id", "AIM Bra State ID"),
                           ("ket_state_id", "AIM Ket State ID"),
                           ("rank", "AIM RDM Rank")):
            parts.append(_tag(tag, record[field]))
        for species, basis_id, dimension in zip(record["species_by_axis"],
                                                 record["basis_by_axis"], record["dimensions"]):
            parts.extend((_text_tag("AIM RDM Species Axis", species),
                          _text_tag("AIM RDM Basis Axis", basis_id),
                          _tag("AIM RDM Axis Dimension", dimension)))
        for field, tag in (("density_kind", "AIM RDM Density Kind"),
                           ("normalization", "AIM RDM Normalization"),
                           ("basis_scope", "AIM RDM Basis Scope"),
                           ("representation", "AIM RDM Representation"),
                           ("index_convention", "AIM RDM Index Convention")):
            parts.append(_text_tag(tag, record[field]))
        if record["source_index_convention"]:
            parts.append(_text_tag("AIM RDM Source Index Convention", record["source_index_convention"]))
        if record["source_axis_permutation"]:
            parts.append(_tag("AIM RDM Source Axis Permutation", " ".join(
                str(value) for value in record["source_axis_permutation"])))
        parts.extend((_text_tag("AIM RDM Metric Convention", record["metric_convention"]),
                      _text_tag("AIM RDM Label", record["label"]),
                      _tag("AIM RDM Has Trace", 0),
                      _tag("AIM RDM Has Expected Trace", 1),
                      _real_tag("AIM RDM Expected Trace",
                                (record["expected_trace_real"], record["expected_trace_imag"])),
                      _tag("AIM RDM Trace Tolerance", f"{record['trace_tolerance']:.17e}"),
                      _tag("AIM RDM Trace Verified", 0),
                      _real_tag("AIM RDM Real Values", record["real_values"]),
                      "</AIM RDM Tensor Block>\n"))
    parts.append("</AIM RDM Tensor Blocks>\n")

    parts.append("<AIM RDM Coverage>\n")
    for row in archive.get("coverage", ()):
        parts.append("<AIM RDM Coverage Record>\n")
        parts.extend((_tag("AIM State ID", row["state_id"]),
                      _tag("AIM RDM Rank", row["rank"]),
                      _text_tag("AIM Density Kind", row["density_kind"]),
                      _text_tag("AIM RDM Coverage Status", row["status"])))
        if row.get("reason"):
            parts.append(_text_tag("AIM RDM Coverage Reason", row["reason"]))
        for species in row["species_by_leg"]:
            parts.append(_text_tag("AIM RDM Species Leg", species))
        parts.append("</AIM RDM Coverage Record>\n")
    parts.append("</AIM RDM Coverage>\n")
    return "".join(parts)


def write_state_archive_h5(rdm_group: Any, archive: Mapping[str, Any]) -> None:
    """Write the AIM HDF5 structured state/RDM archive schema (schema_version 1)."""
    rdm_group.create_dataset("schema_version", data=np.int32(1), dtype=np.dtype("<i4"))
    groups = {}
    for name, rows in (("state_catalog", archive["states"]), ("tensors", archive["records"]),
                       ("basis_roots", archive["roots"]), ("basis_maps", archive["maps"]),
                       ("coverage", archive.get("coverage", []))):
        group = rdm_group.create_group(name, track_order=True)
        group.attrs.create("record_count", np.int64(len(rows)), dtype=np.dtype("<i8"))
        groups[name] = group

    for index, state in enumerate(archive["states"]):
        group = groups["state_catalog"].create_group(f"state_{index:020d}", track_order=True)
        _put_i64_scalar(group, "state_id", state["state_id"])
        for field in ("has_native_root", "has_ensemble_id", "has_ensemble_member",
                      "has_multiplicity", "has_spin_projection", "has_energy",
                      "has_ensemble_weight", "has_solved", "solved", "has_converged",
                      "converged", "has_selected", "selected"):
            _put_i32_scalar(group, field, state[field])
        if state["has_native_root"]:
            _put_i64_scalar(group, "native_root", state["native_root"])
            _put_i32_scalar(group, "root_index_base", state["root_index_base"])
            _put_i32_scalar(group, "root_resolved", state["root_resolved"])
        if state["has_ensemble_id"]:
            _put_i64_scalar(group, "ensemble_id", state["ensemble_id"])
        if state["has_ensemble_member"]:
            _put_i32_scalar(group, "ensemble_member", state["ensemble_member"])
        if state["has_multiplicity"]:
            _put_i32_scalar(group, "multiplicity", state["multiplicity"])
        if state["has_spin_projection"]:
            _put_f64_scalar(group, "spin_projection", state["spin_projection"])
        if state["has_energy"]:
            _put_f64_scalar(group, "energy_hartree", state["energy_hartree"])
        if state["has_ensemble_weight"]:
            _put_f64_scalar(group, "ensemble_weight", state["ensemble_weight"])
        for field in ("producer", "method", "symmetry", "spin_sector", "label", "ensemble_label",
                      "data_status", "solved_status", "solved_reason", "convergence_status",
                      "convergence_reason", "selection_status", "selection_reason"):
            if state.get(field):
                _put_str_scalar(group, field, state[field])
        links = [link for link in archive["links"] if link["state_id"] == state["state_id"]]
        link_group = group.create_group("links", track_order=True)
        link_group.attrs.create("record_count", np.int64(len(links)), dtype=np.dtype("<i8"))
        for link_index, link in enumerate(links):
            child = link_group.create_group(f"link_{link_index:020d}", track_order=True)
            _put_i64_scalar(child, "state_id", link["state_id"])
            _put_i64_scalar(child, "record_id", link["record_id"])
            _put_i64_scalar(child, "rank", link["rank"])
            _put_i32_scalar(child, "wfx_ordinal", link["wfx_ordinal"])
            _put_str_scalar(child, "density_kind", link["density_kind"])
            _put_str_scalar(child, "storage", link["storage"])

    for index, row in enumerate(archive.get("coverage", ())):
        group = groups["coverage"].create_group(f"coverage_{index:020d}", track_order=True)
        _put_i64_scalar(group, "state_id", row["state_id"])
        _put_i64_scalar(group, "rank", row["rank"])
        _put_i64_scalar(group, "species_count", len(row["species_by_leg"]))
        _put_str_scalar(group, "density_kind", row["density_kind"])
        _put_str_scalar(group, "status", row["status"])
        if row.get("reason"):
            _put_str_scalar(group, "reason", row["reason"])
        for leg, species in enumerate(row["species_by_leg"]):
            child = group.create_group(f"species_leg_{leg:020d}", track_order=True)
            _put_i32_scalar(child, "leg_ordinal", leg)
            _put_str_scalar(child, "species", species)

    for index, root in enumerate(archive["roots"]):
        group = groups["basis_roots"].create_group(f"root_{index:020d}", track_order=True)
        _put_str_scalar(group, "basis_id", root["basis_id"])
        _put_i64_scalar(group, "n_functions", root["n_functions"])

    maps_group = groups["basis_maps"]
    _put_str_scalar(maps_group, "wfx_orbital_basis_id", archive["wfx_orbital_basis_id"])
    for index, basis_map in enumerate(archive["maps"]):
        group = maps_group.create_group(f"map_{index:020d}", track_order=True)
        _put_str_scalar(group, "basis_id", basis_map["basis_id"])
        _put_str_scalar(group, "parent_basis_id", basis_map["parent_basis_id"])
        _put_i64_scalar(group, "state_id", basis_map["state_id"])
        for field in ("n_parent_functions", "n_functions"):
            _put_i64_scalar(group, field, basis_map[field])
        _put_i32_scalar(group, "has_imag", basis_map["coefficients_imag"] is not None)
        _put_i32_scalar(group, "has_active_to_parent", basis_map["active_to_parent"] is not None)
        _put_f64_arr(group, "coefficients_real", np.asarray(basis_map["coefficients_real"]).reshape(
            basis_map["n_parent_functions"], basis_map["n_functions"]))
        if basis_map["coefficients_imag"] is not None:
            _put_f64_arr(group, "coefficients_imag", np.asarray(basis_map["coefficients_imag"]).reshape(
                basis_map["n_parent_functions"], basis_map["n_functions"]))
        if basis_map["active_to_parent"] is not None:
            group.create_dataset("active_to_parent", data=np.asarray(basis_map["active_to_parent"], dtype=np.dtype("<i8")))

    for index, record in enumerate(archive["records"]):
        group = groups["tensors"].create_group(f"record_{index:020d}", track_order=True)
        for field in ("record_id", "bra_state_id", "ket_state_id", "rank"):
            _put_i64_scalar(group, field, record[field])
        _put_i64_scalar(group, "n_axes", len(record["dimensions"]))
        values = np.asarray(record["real_values"], dtype=np.float64).reshape(-1)
        _put_i64_scalar(group, "value_count", values.size)
        for field in ("density_kind", "normalization", "basis_scope", "representation", "index_convention", "metric_convention", "label"):
            if record.get(field):
                _put_str_scalar(group, field, record[field])
        if record.get("source_index_convention"):
            _put_str_scalar(group, "source_index_convention", record["source_index_convention"])
        for field, value in (("has_source_axis_permutation", record["source_axis_permutation"] is not None),
                             ("has_imag", 0), ("has_trace", 0), ("has_expected_trace", 1),
                             ("trace_verified", 0)):
            _put_i32_scalar(group, field, int(value))
        _put_f64_scalar(group, "trace_tolerance", record["trace_tolerance"])
        _put_f64_scalar(group, "trace_real", 0.0)
        _put_f64_scalar(group, "trace_imag", 0.0)
        _put_f64_scalar(group, "expected_trace_real", record["expected_trace_real"])
        _put_f64_scalar(group, "expected_trace_imag", record["expected_trace_imag"])
        dims = np.asarray(record["dimensions"], dtype=np.dtype("<i8"))
        group.create_dataset("dimensions", data=dims)
        if record["source_axis_permutation"] is not None:
            group.create_dataset("source_axis_permutation", data=np.asarray(
                record["source_axis_permutation"], dtype=np.dtype("<i8")))
        for axis, (dimension, species, basis_id) in enumerate(zip(
                record["dimensions"], record["species_by_axis"], record["basis_by_axis"])):
            child = group.create_group(f"axis_{axis:020d}", track_order=True)
            _put_i32_scalar(child, "axis_ordinal", axis)
            _put_i64_scalar(child, "dimension", dimension)
            _put_str_scalar(child, "species", species)
            _put_str_scalar(child, "basis_id", basis_id)
        _put_f64_arr(group, "real_values", values)

