"""Canonical 14-group AIM HDF5 (.h5 / .aimh5, libver V110) wavefunction exporter.

Writes the exact aimh5 v1.0.0 schema matching libaim (aim_h5_wfx.c) for:
  - 1c scalar wavefunctions (/rdm/state_specific_1rdm, /rdm/active_2rdm)
  - 4c relativistic wavefunctions (/orbitals/spinor_basis, /rdm/kramers_1rdm,
    /rdm/kramers_active_2rdm)
  - PreBO multicomponent wavefunctions (/multicomponent)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from .aim_wfx_exporter import (
    cartesian_gto_norm,
    unfold_pyscf_mol_to_raw_primitives,
)
from .aim_rdm_catalog import build_scalar_state_archive, write_state_archive_h5


AIM_C_AU = 137.035999084


def _put_str_attr(obj: Any, name: str, val: str) -> None:
    s = (val or "").encode("ascii", errors="replace")
    dt = h5py.string_dtype(encoding="ascii", length=len(s) + 1)
    obj.attrs.create(name, np.bytes_(s), dtype=dt)


def _put_i32_attr(obj: Any, name: str, val: int) -> None:
    obj.attrs.create(name, np.int32(val), dtype=np.dtype("<i4"))


def _put_str_scalar(grp: h5py.Group, name: str, val: str) -> None:
    s = (val or "").encode("ascii", errors="replace")
    dt = h5py.string_dtype(encoding="ascii", length=len(s) + 1)
    grp.create_dataset(name, data=np.bytes_(s), dtype=dt)


def _put_str_arr(grp: h5py.Group, name: str, vals: Sequence[str], stride: int) -> None:
    dt = h5py.string_dtype(encoding="ascii", length=stride)
    arr = np.zeros(len(vals), dtype=dt)
    for i, v in enumerate(vals):
        arr[i] = v[: stride - 1].encode("ascii", errors="replace")
    grp.create_dataset(name, data=arr, dtype=dt)


def _put_i32_scalar(grp: h5py.Group, name: str, val: int) -> None:
    grp.create_dataset(name, data=np.int32(val), dtype=np.dtype("<i4"))


def _put_f64_scalar(grp: h5py.Group, name: str, val: float) -> None:
    grp.create_dataset(name, data=np.float64(val), dtype=np.dtype("<f8"))


def _put_i32_arr(grp: h5py.Group, name: str, arr: Any) -> None:
    grp.create_dataset(name, data=np.asarray(arr, dtype=np.dtype("<i4")))


def _put_f64_arr(grp: h5py.Group, name: str, arr: Any) -> None:
    grp.create_dataset(name, data=np.asarray(arr, dtype=np.dtype("<f8")))


def _init_14_groups(hf: h5py.File, src_fmt: str, title: str) -> Dict[str, h5py.Group]:
    _put_i32_attr(hf, "index_base", 0)
    _put_str_attr(hf, "format", "aimh5")
    _put_str_attr(hf, "format_name", "AIM HDF5")
    _put_str_attr(hf, "format_version", "1.0.0")
    _put_str_attr(hf, "units", "hartree_atomic_units")
    _put_str_attr(hf, "source_format", src_fmt)
    _put_str_attr(hf, "title", title)

    names = (
        "geometry",
        "system",
        "basis",
        "orbitals",
        "rdm",
        "fields",
        "multicomponent",
        "integrals",
        "approx_density",
        "aim",
        "metadata",
        "trajectory",
        "response",
        "wfx_passthrough",
    )
    groups = {nm: hf.create_group(nm, track_order=True) for nm in names}
    _put_i32_scalar(groups["integrals"], "has_integrals", 0)
    _put_i32_attr(groups["approx_density"], "present", 0)
    _put_str_scalar(groups["aim"], "status", "pending")
    _put_i32_scalar(groups["aim"], "has_topology", 0)
    _put_i32_scalar(groups["aim"], "has_basins", 0)
    _put_i32_scalar(groups["aim"], "has_iqa", 0)
    _put_str_scalar(groups["metadata"], "producer", "qcmaquis")
    _put_str_scalar(groups["metadata"], "format_version", "1.0.0")
    _put_str_scalar(groups["metadata"], "wfx_source_tag", src_fmt)
    _put_str_scalar(groups["metadata"], "molecule_title", title)
    _put_i32_scalar(groups["fields"], "has_ext_field_frame", 0)
    _put_f64_arr(groups["fields"], "ext_efield_au", np.zeros(3, dtype=np.float64))
    _put_f64_arr(groups["fields"], "ext_bfield_au", np.zeros(3, dtype=np.float64))
    return groups


def _write_unrolled_prims(
    g_basis: h5py.Group,
    sector: str,
    ctr0: Sequence[int],
    lxyz: np.ndarray,
    exps: Sequence[float],
) -> None:
    lxyz_a = np.asarray(lxyz, dtype=np.int32).reshape(-1, 3)
    gs = g_basis.create_group(sector, track_order=True)
    gu = gs.create_group("unrolled_primitives", track_order=True)
    _put_i32_scalar(gu, "n_primitives", lxyz_a.shape[0])
    _put_i32_arr(gu, "center_index", np.asarray(ctr0, dtype=np.int32))
    _put_i32_arr(gu, "lx", lxyz_a[:, 0])
    _put_i32_arr(gu, "ly", lxyz_a[:, 1])
    _put_i32_arr(gu, "lz", lxyz_a[:, 2])
    _put_f64_arr(gu, "exponents", np.asarray(exps, dtype=np.float64))


def write_aim_h5_1c(
    path: str | Path,
    *,
    atomic_numbers: Sequence[float],
    nuclear_charges: Sequence[float],
    coords_bohr: np.ndarray,
    prim_center_0based: Sequence[int],
    prim_lxyz: np.ndarray,
    prim_exponents: Sequence[float],
    mo_occ: Sequence[float],
    mo_coeffs_re: np.ndarray,
    n_electrons: float,
    title: str = "QCMaquis AIM-WFX-3.0 Wavefunction",
    model: str = "DMRG-SCF",
    keywords: str = "GTO",
    net_charge: float = 0.0,
    n_alpha: Optional[int] = None,
    n_beta: Optional[int] = None,
    multiplicity: int = 1,
    mo_energies: Optional[Sequence[float]] = None,
    mo_spin_types: Optional[Sequence[str]] = None,
    mo_coeffs_im: Optional[np.ndarray] = None,
    energy_hartree: Optional[float] = None,
    virial_ratio: Optional[float] = None,
    ext_mo_coeffs_re: Optional[np.ndarray] = None,
    state_1rdms: Optional[Sequence[Tuple[int, str, np.ndarray]]] = None,
    active_mo_indices_0based: Optional[Sequence[int]] = None,
    active_2rdms: Optional[Sequence[Tuple[int, np.ndarray]]] = None,
    state_archive: Optional[Dict[str, Any]] = None,
    raw_wfx_text: Optional[str] = None,
) -> Path:
    """Write canonical 14-group V110 AIM HDF5 file for a 1c scalar wavefunction."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    coords = np.asarray(coords_bohr, dtype=np.float64).reshape(-1, 3)
    mo_re = np.asarray(mo_coeffs_re, dtype=np.float64)
    n_mo = mo_re.shape[0]

    with h5py.File(out_p, "w", libver=("v110", "v110")) as hf:
        g = _init_14_groups(hf, "AIM-WFX-3.0", title)
        _put_i32_scalar(g["geometry"], "n_atoms", coords.shape[0])
        _put_f64_arr(g["geometry"], "atomic_numbers", atomic_numbers)
        _put_f64_arr(g["geometry"], "nuclear_charges", nuclear_charges)
        _put_f64_arr(g["geometry"], "coordinates_bohr", coords)

        _put_str_scalar(g["system"], "title", title)
        _put_str_scalar(g["system"], "keywords", keywords)
        _put_str_scalar(g["system"], "model", model)
        _put_f64_scalar(g["system"], "net_charge", float(net_charge))
        _put_f64_scalar(g["system"], "n_electrons", float(n_electrons))
        _put_i32_scalar(g["system"], "is_four_component", 0)
        _put_i32_scalar(g["system"], "is_spinor", 0)
        _put_i32_scalar(g["system"], "is_spin_free", 1)
        _put_f64_scalar(g["system"], "c_au", AIM_C_AU)
        _put_f64_scalar(g["system"], "xc_trunc_residual", 0.0)
        _put_f64_scalar(g["system"], "horizon_lambda_c", 1.0 / AIM_C_AU)
        _put_i32_scalar(g["system"], "pair_density_unavailable", 0)
        _put_i32_scalar(g["system"], "no_exchange", 0)
        _put_str_scalar(g["system"], "aim_extended_wfx_version", "AIM-WFX-3.0  QCMaquis")
        if energy_hartree is not None:
            _put_f64_scalar(g["system"], "energy_hartree", float(energy_hartree))
        if virial_ratio is not None:
            _put_f64_scalar(g["system"], "virial_ratio", float(virial_ratio))
        if n_alpha is not None:
            _put_i32_scalar(g["system"], "n_alpha_electrons", int(n_alpha))
        if n_beta is not None:
            _put_i32_scalar(g["system"], "n_beta_electrons", int(n_beta))
        if multiplicity > 0:
            _put_i32_scalar(g["system"], "multiplicity", int(multiplicity))

        _write_unrolled_prims(
            g["basis"], "electronic_scalar", prim_center_0based, prim_lxyz, prim_exponents
        )

        _put_i32_scalar(g["orbitals"], "mo_count", n_mo)
        _put_f64_arr(g["orbitals"], "occupations", mo_occ)
        _put_f64_arr(g["orbitals"], "prim_coeffs_re", mo_re)
        if mo_coeffs_im is not None:
            _put_f64_arr(g["orbitals"], "prim_coeffs_im", mo_coeffs_im)
        if mo_spin_types is not None:
            _put_str_arr(g["orbitals"], "spin_types", list(mo_spin_types), 16)
        if mo_energies is not None:
            _put_f64_arr(g["orbitals"], "energies_hartree", mo_energies)
        if ext_mo_coeffs_re is not None:
            ext_m = np.asarray(ext_mo_coeffs_re, dtype=np.float64)
            _put_i32_scalar(g["orbitals"], "extended_mo_count", ext_m.shape[0])
            _put_f64_arr(g["orbitals"], "extended_prim_coeffs_re", ext_m)

        if state_1rdms:
            gss = g["rdm"].create_group("state_specific_1rdm", track_order=True)
            dim = np.asarray(state_1rdms[0][2]).shape[0]
            _put_i32_scalar(gss, "block_count", len(state_1rdms))
            _put_i32_scalar(gss, "dimension", dim)
            _put_i32_arr(gss, "state_index", [int(st1) - 1 for st1, _, _ in state_1rdms])
            _put_str_arr(gss, "kind", [kd for _, kd, _ in state_1rdms], 32)
            mats = np.stack([np.asarray(m, dtype=np.float64) for _, _, m in state_1rdms], axis=0)
            _put_f64_arr(gss, "matrices", mats)

        if active_mo_indices_0based and active_2rdms:
            ga2 = g["rdm"].create_group("active_2rdm", track_order=True)
            n_act = len(active_mo_indices_0based)
            _put_i32_scalar(ga2, "n_active", n_act)
            _put_i32_arr(ga2, "active_mo_indices", active_mo_indices_0based)
            _put_i32_scalar(ga2, "block_count", len(active_2rdms))
            _put_i32_arr(ga2, "state_index", [int(st1) - 1 for st1, _ in active_2rdms])
            tens = np.stack(
                [np.asarray(t, dtype=np.float64).ravel() for _, t in active_2rdms], axis=0
            )
            _put_f64_arr(ga2, "tensors", tens)

        if state_archive is not None:
            write_state_archive_h5(g["rdm"], state_archive)

        if raw_wfx_text:
            raw_b = np.frombuffer(raw_wfx_text.encode("utf-8"), dtype=np.uint8)
            g["wfx_passthrough"].create_dataset("raw_wfx_text", data=raw_b, dtype=np.uint8)
    return out_p


def write_aim_h5_4c(
    path: str | Path,
    *,
    atomic_numbers: Sequence[float],
    nuclear_charges: Sequence[float],
    coords_bohr: np.ndarray,
    large_center_0based: Sequence[int],
    large_lxyz: np.ndarray,
    large_exponents: Sequence[float],
    large_alpha_beta_re_im: np.ndarray,
    n_electrons: float,
    small_center_0based: Optional[Sequence[int]] = None,
    small_lxyz: Optional[np.ndarray] = None,
    small_exponents: Optional[Sequence[float]] = None,
    small_alpha_beta_re_im: Optional[np.ndarray] = None,
    spinor_energies: Optional[Sequence[float]] = None,
    spinor_occ: Optional[Sequence[float]] = None,
    kramers_1rdms: Optional[Sequence[Tuple[int, str, np.ndarray, np.ndarray]]] = None,
    active_spinor_map_0based: Optional[Sequence[int]] = None,
    kramers_active_2rdms: Optional[Sequence[Tuple[int, str, np.ndarray, np.ndarray]]] = None,
    hamiltonian: str = "DIRAC-COULOMB",
    c_au: float = AIM_C_AU,
    energy_hartree: Optional[float] = None,
    net_charge: float = 0.0,
    title: str = "QCMaquis 4c-DMRG PGA-WFX-2.0 Wavefunction",
) -> Path:
    """Write canonical 14-group V110 AIM HDF5 file for a 4c relativistic spinor wavefunction."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    coords = np.asarray(coords_bohr, dtype=np.float64).reshape(-1, 3)
    l_lxyz = np.asarray(large_lxyz, dtype=np.int32).reshape(-1, 3)
    n_prim_l = l_lxyz.shape[0]
    lab = np.asarray(large_alpha_beta_re_im, dtype=np.float64).reshape(-1, n_prim_l, 4)
    n_spinors = lab.shape[0]
    n_kp = max(1, n_spinors // 2)

    with h5py.File(out_p, "w", libver=("v110", "v110")) as hf:
        g = _init_14_groups(hf, "PGA-WFX-2.0", title)
        _put_i32_scalar(g["geometry"], "n_atoms", coords.shape[0])
        _put_f64_arr(g["geometry"], "atomic_numbers", atomic_numbers)
        _put_f64_arr(g["geometry"], "nuclear_charges", nuclear_charges)
        _put_f64_arr(g["geometry"], "coordinates_bohr", coords)

        _put_str_scalar(g["system"], "title", title)
        _put_str_scalar(g["system"], "keywords", "GTO")
        _put_str_scalar(g["system"], "model", "4C-DMRG")
        _put_str_scalar(g["system"], "relativistic_hamiltonian", hamiltonian)
        _put_f64_scalar(g["system"], "net_charge", float(net_charge))
        _put_f64_scalar(g["system"], "n_electrons", float(n_electrons))
        _put_i32_scalar(g["system"], "is_four_component", 1)
        _put_i32_scalar(g["system"], "is_spinor", 1)
        _put_i32_scalar(g["system"], "is_spin_free", 0)
        _put_f64_scalar(g["system"], "c_au", float(c_au))
        _put_str_scalar(g["system"], "pga_extended_wfx_version", "PGA-WFX-2.0  QCMaquis")
        if energy_hartree is not None:
            _put_f64_scalar(g["system"], "energy_hartree", float(energy_hartree))

        _write_unrolled_prims(
            g["basis"], "electronic_large", large_center_0based, l_lxyz, large_exponents
        )
        n_prim_s = 0
        if small_lxyz is not None and small_center_0based is not None and small_exponents is not None:
            s_lxyz = np.asarray(small_lxyz, dtype=np.int32).reshape(-1, 3)
            n_prim_s = s_lxyz.shape[0]
            if n_prim_s > 0:
                _write_unrolled_prims(
                    g["basis"], "electronic_small", small_center_0based, s_lxyz, small_exponents
                )

        _put_i32_scalar(g["orbitals"], "n_spinors", n_spinors)
        _put_i32_scalar(g["orbitals"], "n_kramers_pairs", n_kp)
        gspb = g["orbitals"].create_group("spinor_basis", track_order=True)
        _put_i32_arr(gspb, "pair_index", [s // 2 for s in range(n_spinors)])
        _put_i32_arr(gspb, "kramers_partner", [1 if s % 2 == 0 else -1 for s in range(n_spinors)])
        _put_f64_arr(
            gspb,
            "energies_hartree",
            spinor_energies if spinor_energies is not None else np.zeros(n_spinors),
        )
        _put_f64_arr(
            gspb,
            "occupations",
            spinor_occ if spinor_occ is not None else np.zeros(n_spinors),
        )
        _put_i32_arr(gspb, "shell_class", np.zeros(n_spinors, dtype=np.int32))
        _put_f64_arr(gspb, "large_alpha_beta_re_im", lab)
        if n_prim_s > 0 and small_alpha_beta_re_im is not None:
            sab = np.asarray(small_alpha_beta_re_im, dtype=np.float64).reshape(
                n_spinors, n_prim_s, 4
            )
            _put_f64_arr(gspb, "small_alpha_beta_re_im", sab)

        if kramers_1rdms:
            gk1 = g["rdm"].create_group("kramers_1rdm", track_order=True)
            _put_i32_scalar(gk1, "block_count", len(kramers_1rdms))
            _put_i32_arr(gk1, "state_index", [int(s) - 1 for s, _, _, _ in kramers_1rdms])
            _put_str_arr(gk1, "kind", [k for _, k, _, _ in kramers_1rdms], 64)
            _put_i32_arr(gk1, "dimension", [n_spinors] * len(kramers_1rdms))
            _put_f64_arr(gk1, "re", np.stack([np.asarray(r, dtype=np.float64) for _, _, r, _ in kramers_1rdms]))
            _put_f64_arr(gk1, "im", np.stack([np.asarray(im, dtype=np.float64) for _, _, _, im in kramers_1rdms]))

        if active_spinor_map_0based and kramers_active_2rdms:
            gk2 = g["rdm"].create_group("kramers_active_2rdm", track_order=True)
            n_act = len(active_spinor_map_0based)
            _put_i32_scalar(gk2, "n_roots", len(kramers_active_2rdms))
            _put_i32_scalar(gk2, "n_active", n_act)
            _put_i32_scalar(gk2, "n_spinors", n_spinors)
            _put_i32_arr(gk2, "active_spinor_map", active_spinor_map_0based)
            _put_i32_scalar(gk2, "block_count", len(kramers_active_2rdms))
            _put_i32_arr(gk2, "state_index", [int(s) - 1 for s, _, _, _ in kramers_active_2rdms])
            _put_str_arr(gk2, "kind", [k for _, k, _, _ in kramers_active_2rdms], 64)
            _put_f64_arr(gk2, "re", np.stack([np.asarray(r, dtype=np.float64).ravel() for _, _, r, _ in kramers_active_2rdms]))
            _put_f64_arr(gk2, "im", np.stack([np.asarray(im, dtype=np.float64).ravel() for _, _, _, im in kramers_active_2rdms]))
    return out_p


def write_aim_h5_prebo(
    path: str | Path,
    *,
    species: Sequence[Dict[str, Any]],
    title: str = "QCMaquis PreBO AIM-WFX-3.0 Wavefunction",
    coordinate_frame: str = "body_frame",
    rdm_norm: str = "PARTICLE_COUNTING",
) -> Path:
    """Write canonical 14-group V110 AIM HDF5 file for a PreBO multicomponent wavefunction."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_p, "w", libver=("v110", "v110")) as hf:
        g = _init_14_groups(hf, "AIM-WFX-3.0", title)
        g_mc = g["multicomponent"]
        _put_str_scalar(g_mc, "coordinate_frame", coordinate_frame)
        _put_i32_scalar(g_mc, "rdm_norm", 1 if rdm_norm == "UNIT" else 0)
        _put_i32_scalar(g_mc, "n_species", len(species))
        for idx, sp in enumerate(species):
            gs = g_mc.create_group(f"species_{idx}", track_order=True)
            coords = np.asarray(sp["coords_bohr"], dtype=np.float64).reshape(-1, 3)
            lxyz = np.asarray(sp["lxyz"], dtype=np.int32).reshape(-1, 3)
            exps = np.asarray(sp["exponents"], dtype=np.float64).ravel()
            _put_str_scalar(gs, "symbol", str(sp["symbol"]))
            _put_f64_scalar(gs, "mass_me", float(sp["mass_me"]))
            _put_f64_scalar(gs, "charge", float(sp["charge"]))
            _put_f64_scalar(gs, "spin", float(sp["spin"]))
            _put_str_scalar(gs, "statistics", str(sp["statistics"]))
            _put_f64_scalar(gs, "n_particles", float(sp["n_particles"]))
            _put_i32_scalar(gs, "n_prims", coords.shape[0])
            _put_f64_arr(gs, "coordinates_bohr", coords)
            _put_i32_arr(gs, "lx", lxyz[:, 0])
            _put_i32_arr(gs, "ly", lxyz[:, 1])
            _put_i32_arr(gs, "lz", lxyz[:, 2])
            _put_f64_arr(gs, "exponents", exps)
            if sp.get("occ") is not None and sp.get("orb_coeffs") is not None:
                occ = np.asarray(sp["occ"], dtype=np.float64).ravel()
                moc = np.asarray(sp["orb_coeffs"], dtype=np.float64)
                _put_i32_scalar(gs, "n_orb", occ.size)
                _put_f64_arr(gs, "occ", occ)
                _put_f64_arr(gs, "orb_coeffs", moc)
            elif sp.get("rdm1") is not None and sp.get("mo_prim_coeffs") is not None:
                dm1 = np.asarray(sp["rdm1"], dtype=np.float64)
                c_mo = np.asarray(sp["mo_prim_coeffs"], dtype=np.float64)
                evals, evecs = np.linalg.eigh(0.5 * (dm1 + dm1.T))
                order = np.argsort(evals)[::-1]
                occ = evals[order]
                no_c = evecs[:, order].T @ c_mo
                _put_i32_scalar(gs, "n_orb", occ.size)
                _put_f64_arr(gs, "occ", occ)
                _put_f64_arr(gs, "orb_coeffs", no_c)
            elif sp.get("rdm1") is not None:
                _put_i32_scalar(gs, "n_orb", 0)
                _put_f64_arr(gs, "rdm1", np.asarray(sp["rdm1"], dtype=np.float64))
            if sp.get("ea_2rdm") is not None and sp.get("ea_n_e_orb") and sp.get("ea_n_sp_orb"):
                ea = np.asarray(sp["ea_2rdm"], dtype=np.float64).ravel()
                _put_i32_scalar(gs, "has_ea_2rdm", 1)
                _put_i32_scalar(gs, "ea_n_e_orb", int(sp["ea_n_e_orb"]))
                _put_i32_scalar(gs, "ea_n_sp_orb", int(sp["ea_n_sp_orb"]))
                _put_f64_arr(gs, "gamma_ea", ea)
                gs["ea_2rdm"] = gs["gamma_ea"]
    return out_p


def export_prebo_sa_gasscf_to_aimh5(
    path: str | Path,
    species_specs: Sequence[Dict[str, Any]],
    *,
    sa_rdm1: Sequence[np.ndarray],
    sa_ea_2rdm: Optional[Dict[int, np.ndarray]] = None,
    title: str = "QCMaquis PreBO-DMRG-SA-GASSCF AIM HDF5",
    coordinate_frame: str = "body_frame",
    rdm_norm: str = "PARTICLE_COUNTING",
) -> Path:
    """Export PreBO-DMRG-SA-GASSCF species natural orbitals/1-RDMs and ea_2rdm into V110 HDF5."""
    from .aim_wfx_exporter import cartesian_gto_norm

    payload: List[Dict[str, Any]] = []
    n_e_orb = int(species_specs[0]["n_mo"]) if species_specs else 0
    for s_idx, sp in enumerate(species_specs):
        dm1 = np.asarray(sa_rdm1[s_idx], dtype=np.float64)
        n_prims = int(sp.get("n_prims", sp["n_mo"]))
        coords = sp.get("coords_bohr")
        if coords is None:
            coords = np.zeros((n_prims, 3), dtype=np.float64)
            coords[:, 2] = np.arange(n_prims, dtype=np.float64) * 100.0
        lxyz = sp.get("lxyz")
        if lxyz is None:
            lxyz = np.zeros((n_prims, 3), dtype=np.int32)
        exps = sp.get("exponents")
        if exps is None:
            exps = np.ones(n_prims, dtype=np.float64)
        c_mo = sp.get("mo_prim_coeffs")
        if c_mo is None:
            n_s = cartesian_gto_norm(1.0, 0, 0, 0)
            c_mo = np.eye(int(sp["n_mo"]), n_prims, dtype=np.float64) * n_s
        entry: Dict[str, Any] = {
            "symbol": sp.get("symbol", f"sp_{s_idx}"),
            "mass_me": float(sp.get("mass_me", 1.0 if s_idx == 0 else 1836.15267343)),
            "charge": float(sp.get("charge", -1.0 if s_idx == 0 else 1.0)),
            "spin": float(sp.get("spin", 0.5)),
            "statistics": "FERMION" if sp.get("is_fermion", True) else "BOSON",
            "n_particles": float(sp["n_particles"]),
            "coords_bohr": coords,
            "lxyz": lxyz,
            "exponents": exps,
            "rdm1": dm1,
            "mo_prim_coeffs": c_mo,
        }
        if sa_ea_2rdm and s_idx in sa_ea_2rdm:
            entry["ea_n_e_orb"] = n_e_orb
            entry["ea_n_sp_orb"] = int(sp["n_mo"])
            entry["ea_2rdm"] = sa_ea_2rdm[s_idx]
        payload.append(entry)
    return write_aim_h5_prebo(
        path,
        species=payload,
        title=title,
        coordinate_frame=coordinate_frame,
        rdm_norm=rdm_norm,
    )


def export_pyscf_dmrg_to_aimh5(
    path: str | Path,
    mol: Any,
    mo_coeff: np.ndarray,
    *,
    n_core: int = 0,
    n_act: Optional[int] = None,
    rdm1_act: Optional[np.ndarray] = None,
    rdm2_act_chem: Optional[np.ndarray] = None,
    root_rdm1_act: Optional[Sequence[np.ndarray]] = None,
    root_rdm2_act_chem: Optional[Sequence[np.ndarray]] = None,
    energy_hartree: Optional[float] = None,
    state_identity: Optional[Mapping[str, Any]] = None,
    title: str = "QCMaquis DMRG-SCF AIM HDF5",
) -> Path:
    """Export PySCF + QCMaquis 1c DMRG/SA-GASSCF wavefunction into 14-group V110 AIM HDF5."""
    mo_arr = np.asarray(mo_coeff, dtype=np.float64)
    n_mo = mo_arr.shape[1]
    n_act_use = (n_mo - n_core) if n_act is None else int(n_act)
    n_occ_space = n_core + n_act_use
    mo_occ_sub = mo_arr[:, :n_occ_space]
    ctr0, _, lxyz, exps, mo_prim = unfold_pyscf_mol_to_raw_primitives(mol, mo_occ_sub)

    occ = np.zeros(n_occ_space, dtype=np.float64)
    occ[:n_core] = 2.0
    if rdm1_act is not None:
        occ[n_core:n_occ_space] = np.clip(np.diag(np.asarray(rdm1_act, dtype=np.float64)), 0.0, 2.0)

    state_1rdms: List[Tuple[int, str, np.ndarray]] = []
    active_2rdms: List[Tuple[int, np.ndarray]] = []
    if root_rdm1_act:
        for st_idx, r1 in enumerate(root_rdm1_act, start=1):
            full_1 = np.zeros((n_occ_space, n_occ_space), dtype=np.float64)
            for i in range(n_core):
                full_1[i, i] = 2.0
            full_1[n_core:n_occ_space, n_core:n_occ_space] = np.asarray(r1, dtype=np.float64)
            state_1rdms.append((st_idx, "CI_UNRELAXED", full_1))
    elif rdm1_act is not None:
        full_1 = np.zeros((n_occ_space, n_occ_space), dtype=np.float64)
        for i in range(n_core):
            full_1[i, i] = 2.0
        full_1[n_core:n_occ_space, n_core:n_occ_space] = np.asarray(rdm1_act, dtype=np.float64)
        state_1rdms.append((1, "CI_UNRELAXED", full_1))

    if root_rdm2_act_chem:
        for st_idx, r2 in enumerate(root_rdm2_act_chem, start=1):
            active_2rdms.append((st_idx, np.asarray(r2, dtype=np.float64)))
    elif rdm2_act_chem is not None:
        active_2rdms.append((1, np.asarray(rdm2_act_chem, dtype=np.float64)))

    state_archive = None
    if state_identity is not None:
        if len(state_1rdms) != 1 or len(active_2rdms) != 1 or not active_2rdms:
            raise ValueError("exact QCMaquis state identity requires one matching 1- and 2-RDM block")
        if state_1rdms[0][0] != active_2rdms[0][0] or state_1rdms[0][1] != "CI_UNRELAXED":
            raise ValueError("exact QCMaquis state identity must match the CI_UNRELAXED rank-1/2 block")
        identity = dict(state_identity)
        identity["n_core"] = int(n_core)
        state_archive = build_scalar_state_archive(
            identity,
            mo_primitive_coeffs=mo_prim,
            rdm1_full=state_1rdms[0][2],
            rdm2_active_chemist=active_2rdms[0][1],
            active_mo_indices_0based=list(range(n_core, n_occ_space)),
            n_electrons=float(mol.tot_electrons()),
        )

    n_elec = float(mol.tot_electrons())
    spin = int(getattr(mol, "spin", 0))
    return write_aim_h5_1c(
        path,
        atomic_numbers=[float(mol.atom_charge(a)) for a in range(mol.natm)],
        nuclear_charges=[float(mol.atom_charge(a)) for a in range(mol.natm)],
        coords_bohr=np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64),
        prim_center_0based=ctr0,
        prim_lxyz=lxyz,
        prim_exponents=exps,
        mo_occ=occ,
        mo_coeffs_re=mo_prim,
        n_electrons=n_elec,
        title=title,
        net_charge=float(getattr(mol, "charge", 0)),
        n_alpha=int((round(n_elec) + spin) // 2),
        n_beta=int((round(n_elec) - spin) // 2),
        multiplicity=spin + 1,
        energy_hartree=energy_hartree,
        ext_mo_coeffs_re=mo_prim if state_1rdms else None,
        state_1rdms=state_1rdms or None,
        active_mo_indices_0based=list(range(n_core, n_occ_space)) if active_2rdms else None,
        active_2rdms=active_2rdms or None,
        state_archive=state_archive,
    )


def maybe_export_aim_h5_from_env(
    tag: str,
    n_orb: int,
    n_elec: float,
    energy_hartree: float,
    symmetry: str,
    rdm1: Optional[np.ndarray] = None,
    rdm2: Optional[np.ndarray] = None,
) -> Optional[Path]:
    exp_dir = os.environ.get("QCMAQUIS_AIM_EXPORT_DIR", "").strip()
    if not exp_dir or n_orb <= 0:
        return None
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in tag).strip("_") or "qcmaquis"
    out_path = Path(exp_dir) / f"{safe}.h5"
    coords = np.zeros((n_orb, 3), dtype=np.float64)
    coords[:, 2] = np.arange(n_orb, dtype=np.float64) * 100.0
    ctr0 = np.arange(n_orb, dtype=np.int32)
    lxyz = np.zeros((n_orb, 3), dtype=np.int32)
    exps = np.ones(n_orb, dtype=np.float64)
    n_s = cartesian_gto_norm(1.0, 0, 0, 0)
    if symmetry == "u1dg":
        lab = np.zeros((n_orb, n_orb, 4), dtype=np.float64)
        for s in range(n_orb):
            lab[s, s, 0 if s % 2 == 0 else 2] = n_s
        r1 = np.zeros((n_orb, n_orb), dtype=np.complex128) if rdm1 is None else np.asarray(rdm1, dtype=np.complex128)
        k2 = [(1, "CI_UNRELAXED", np.asarray(rdm2).real, np.asarray(rdm2).imag)] if rdm2 is not None else None
        return write_aim_h5_4c(
            out_path,
            atomic_numbers=np.ones(n_orb),
            nuclear_charges=np.ones(n_orb),
            coords_bohr=coords,
            large_center_0based=ctr0,
            large_lxyz=lxyz,
            large_exponents=exps,
            large_alpha_beta_re_im=lab,
            n_electrons=n_elec,
            energy_hartree=energy_hartree,
            spinor_occ=np.real(np.diag(r1)),
            kramers_1rdms=[(1, "CI_UNRELAXED", r1.real, r1.imag)],
            active_spinor_map_0based=list(range(n_orb)) if k2 else None,
            kramers_active_2rdms=k2,
        )
    mo_c = np.eye(n_orb, dtype=np.float64) * n_s
    r1_real = np.zeros((n_orb, n_orb), dtype=np.float64) if rdm1 is None else np.real(rdm1)
    a2 = [(1, np.real(rdm2))] if rdm2 is not None else None
    return write_aim_h5_1c(
        out_path,
        atomic_numbers=np.ones(n_orb),
        nuclear_charges=np.ones(n_orb),
        coords_bohr=coords,
        prim_center_0based=ctr0,
        prim_lxyz=lxyz,
        prim_exponents=exps,
        mo_occ=np.diag(r1_real),
        mo_coeffs_re=mo_c,
        n_electrons=n_elec,
        energy_hartree=energy_hartree,
        ext_mo_coeffs_re=mo_c,
        state_1rdms=[(1, "CI_UNRELAXED", r1_real)],
        active_mo_indices_0based=list(range(n_orb)) if a2 else None,
        active_2rdms=a2,
    )
