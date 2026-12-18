# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Build exact-state AIM RDM archive metadata for scalar QCMaquis exports."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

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
    required = ("state_id", "native_root", "root_index_base", "symmetry", "spin_sector")
    missing = [key for key in required if key not in state_identity]
    if missing:
        raise ValueError(f"state identity is missing required fields: {', '.join(missing)}")

    state_id = int(state_identity["state_id"])
    native_root = int(state_identity["native_root"])
    root_index_base = int(state_identity["root_index_base"])
    symmetry = str(state_identity["symmetry"]).strip()
    spin_sector = str(state_identity["spin_sector"]).strip()
    if state_id < 0 or root_index_base not in (0, 1) or native_root < root_index_base:
        raise ValueError("state identity has an invalid id or native root convention")
    if not symmetry or not spin_sector:
        raise ValueError("resolved QCMaquis state identity requires symmetry and spin sector")

    coeff = np.asarray(mo_primitive_coeffs, dtype=np.float64)
    dm1 = np.asarray(rdm1_full, dtype=np.float64)
    dm2 = np.asarray(rdm2_active_chemist, dtype=np.float64)
    active = np.asarray(active_mo_indices_0based, dtype=np.int64).reshape(-1)
    if coeff.ndim != 2 or dm1.shape != (coeff.shape[0], coeff.shape[0]):
        raise ValueError("state catalog requires full-space MO coefficients and a full-space 1-RDM")
    if dm2.shape != (active.size, active.size, active.size, active.size) or active.size == 0:
        raise ValueError("state catalog requires an active-space chemist-order 2-RDM")
    if np.any(active < 0) or np.any(active >= coeff.shape[0]) or np.unique(active).size != active.size:
        raise ValueError("state catalog active MO map is invalid")
    if not np.isfinite(n_electrons) or n_electrons < 0.0:
        raise ValueError("state catalog electron count must be finite and nonnegative")

    full_two_rdm = active.size == coeff.shape[0] and np.array_equal(active, np.arange(coeff.shape[0]))
    active_basis_id = "mo_basis" if full_two_rdm else f"active_mo_basis_{state_id}"
    state = {
        "state_id": state_id,
        "producer": str(state_identity.get("producer", "QCMaquis")),
        "method": str(state_identity.get("method", "DMRG-SCF")),
        "has_native_root": 1,
        "native_root": native_root,
        "root_index_base": root_index_base,
        "root_resolved": 1,
        "has_ensemble_id": 0,
        "has_ensemble_member": 0,
        "ensemble_member": 0,
        "has_multiplicity": int("multiplicity" in state_identity),
        "multiplicity": int(state_identity.get("multiplicity", 0)),
        "has_spin_projection": int("spin_projection" in state_identity),
        "spin_projection": float(state_identity.get("spin_projection", 0.0)),
        "symmetry": symmetry,
        "spin_sector": spin_sector,
        "label": str(state_identity.get("label", "QCMaquis selected native root")),
        "has_energy": int("energy_hartree" in state_identity),
        "energy_hartree": float(state_identity.get("energy_hartree", 0.0)),
        "has_ensemble_weight": 0,
        "ensemble_weight": 0.0,
    }
    state.update(_lifecycle_metadata(state_identity))
    if state["has_energy"] and not np.isfinite(state["energy_hartree"]):
        raise ValueError("state energy must be finite")
    if state["has_multiplicity"] and state["multiplicity"] < 1:
        raise ValueError("state multiplicity must be positive")
    if state["converged"] and not state["solved"]:
        raise ValueError("a converged state must be solved")

    records = []
    links = []

    def add_record(record_id: int, rank: int, basis_id: str, values: np.ndarray,
                   dimensions: Sequence[int], expected_trace: float,
                   source_permutation: Optional[Sequence[int]] = None) -> None:
        records.append({
            "record_id": record_id,
            "bra_state_id": state_id,
            "ket_state_id": state_id,
            "rank": rank,
            "density_kind": "CI_UNRELAXED",
            "normalization": "particle_counting",
            "basis_scope": "full" if rank == 1 or full_two_rdm else "active_space",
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
            "wfx_ordinal": 1,
            "density_kind": "CI_UNRELAXED",
            "storage": "RDM_BLOCK",
        })

    add_record(0, 1, "mo_basis", dm1, (coeff.shape[0], coeff.shape[0]), n_electrons)
    n_active_electrons = max(0.0, float(n_electrons) - 2.0 * int(state_identity.get("n_core", 0)))
    dm2_canonical = np.transpose(dm2, (0, 2, 1, 3))
    add_record(
        1,
        2,
        active_basis_id,
        dm2_canonical,
        (active.size,) * 4,
        n_active_electrons * max(0.0, n_active_electrons - 1.0),
        (0, 2, 1, 3),
    )

    roots = [{"basis_id": "primitive_basis", "n_functions": int(coeff.shape[1])}]
    maps = [{
        "basis_id": "mo_basis",
        "parent_basis_id": "primitive_basis",
        "state_id": -1,
        "n_parent_functions": int(coeff.shape[1]),
        "n_functions": int(coeff.shape[0]),
        "coefficients_real": coeff.T.reshape(-1),
        "coefficients_imag": None,
        "active_to_parent": None,
    }]
    if not full_two_rdm:
        active_coeff = coeff[active, :].T
        maps.append({
            "basis_id": active_basis_id,
            "parent_basis_id": "mo_basis",
            "state_id": state_id,
            "n_parent_functions": int(coeff.shape[0]),
            "n_functions": int(active.size),
            "coefficients_real": active_coeff.reshape(-1),
            "coefficients_imag": None,
            "active_to_parent": active.astype(np.uint64),
        })

    return {
        "states": [state],
        "records": records,
        "links": links,
        "roots": roots,
        "maps": maps,
        "wfx_orbital_basis_id": "mo_basis",
    }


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
        for field, tag in (("has_ensemble_id", "AIM Has Ensemble ID"),
                           ("has_ensemble_member", "AIM Has Ensemble Member"),
                           ("has_ensemble_weight", "AIM Has Ensemble Weight")):
            parts.append(_tag(tag, state[field]))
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
    return "".join(parts)


def write_state_archive_h5(rdm_group: Any, archive: Mapping[str, Any]) -> None:
    """Write the AIM HDF5 structured state/RDM archive schema (schema_version 1)."""
    rdm_group.create_dataset("schema_version", data=np.int32(1), dtype=np.dtype("<i4"))
    groups = {}
    for name, rows in (("state_catalog", archive["states"]), ("tensors", archive["records"]),
                       ("basis_roots", archive["roots"]), ("basis_maps", archive["maps"]),
                       ("coverage", [])):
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
        for field in ("producer", "method", "symmetry", "spin_sector", "label",
                      "solved_status", "solved_reason", "convergence_status",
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

