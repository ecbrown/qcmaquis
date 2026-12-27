"""Standalone AIM-WFX-3.0 / PGA-WFX-2.0 wavefunction exporter for QCMaquis.

Supports 1c scalar (<Active 2-RDMs>, <State Specific 1-RDMs>),
relativistic 4c (<Quaternion Kramers Spinor Basis>,
<Kramers State Specific Spinor 1-RDMs>, <Kramers State Specific Active 2-RDMs>),
and PreBO multicomponent (<Non-BO Quantum Species>) wavefunctions paired with
AO/MO basis definitions (including PySCF GTO basis unrolling).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .aim_rdm_catalog import build_scalar_state_archive, state_archive_wfx_text


_TAB35: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1),
    (3, 0, 0), (0, 3, 0), (0, 0, 3),
    (2, 1, 0), (2, 0, 1), (0, 2, 1),
    (1, 2, 0), (1, 0, 2), (0, 1, 2),
    (1, 1, 1),
    (4, 0, 0), (0, 4, 0), (0, 0, 4),
    (3, 1, 0), (3, 0, 1), (1, 3, 0), (0, 3, 1), (1, 0, 3), (0, 1, 3),
    (2, 2, 0), (2, 0, 2), (0, 2, 2),
    (2, 1, 1), (1, 2, 1), (1, 1, 2),
)


_ELEMENT_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
    "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg "
    "Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()


def lxyz_to_keith_type(lx: int, ly: int, lz: int) -> int:
    lx, ly, lz = int(lx), int(ly), int(lz)
    if lx < 0 or ly < 0 or lz < 0:
        raise ValueError(f"Negative exponent ({lx}, {ly}, {lz})")
    ltot = lx + ly + lz
    if ltot <= 4:
        return _TAB35.index((lx, ly, lz)) + 1
    if ltot == 5:
        return 36 + (lx * (13 - lx)) // 2 + ly
    if ltot == 6:
        return 57 + (lx * (15 - lx)) // 2 + ly
    return (
        1
        + (ltot * (ltot + 1) * (ltot + 2)) // 6
        + (lx * (2 * ltot + 3 - lx)) // 2
        + ly
    )


def keith_type_to_lxyz(ptype: int) -> Tuple[int, int, int]:
    ptype = int(ptype)
    if ptype < 1:
        raise ValueError(f"Invalid Keith type {ptype}")
    if ptype <= 35:
        return _TAB35[ptype - 1]
    ltot = 5
    while 1 + ((ltot + 1) * (ltot + 2) * (ltot + 3)) // 6 <= ptype:
        ltot += 1
    rem = ptype - (1 + (ltot * (ltot + 1) * (ltot + 2)) // 6)
    for lx in range(ltot + 1):
        row = ltot + 1 - lx
        if rem < row:
            return (lx, rem, ltot - lx - rem)
        rem -= row
    raise ValueError(f"Cannot decode Keith type {ptype}")


def cartesian_gto_norm(alpha: float, lx: int, ly: int, lz: int) -> float:
    def _df_odd(k: int) -> float:
        v = 1.0
        m = k
        while m >= 3:
            v *= float(m)
            m -= 2
        return v

    l = lx + ly + lz
    pre = ((2.0 * alpha / math.pi) ** 0.75) * ((4.0 * alpha) ** (0.5 * l))
    denom = math.sqrt(_df_odd(2 * lx - 1) * _df_odd(2 * ly - 1) * _df_odd(2 * lz - 1))
    return pre / denom


def _pyscf_cart_powers(l: int) -> List[Tuple[int, int, int]]:
    out = []
    for lx in range(l, -1, -1):
        for ly in range(l - lx, -1, -1):
            out.append((lx, ly, l - lx - ly))
    return out


def unfold_pyscf_mol_to_raw_primitives(
    mol: Any,
    mo_coeff: np.ndarray,
    merge_duplicates: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unfold PySCF contracted GTO shells and MOs to unnormalized Cartesian primitives.

    Returns (prim_center_0based, prim_keith_types, prim_lxyz, prim_exps, mo_prim_coeffs)
    where mo_prim_coeffs has shape (n_mo, n_prims).
    """
    from pyscf import gto

    mo_arr = np.asarray(mo_coeff)
    is_cpx = np.iscomplexobj(mo_arr)
    mo_arr = np.asarray(mo_arr, dtype=np.complex128 if is_cpx else np.float64)
    nao, nmo = mo_arr.shape
    if nao != mol.nao:
        raise ValueError(f"mo_coeff row count {nao} != mol.nao {mol.nao}")

    sqrt_1_4pi = 0.282094791773878143
    sqrt_3_4pi = 0.488602511902919921

    raw_ctr: List[int] = []
    raw_typ: List[int] = []
    raw_lxyz: List[Tuple[int, int, int]] = []
    raw_exp: List[float] = []
    raw_rows: List[np.ndarray] = []

    p0 = 0
    for ib in range(mol.nbas):
        ia = int(mol.bas_atom(ib))
        l = int(mol.bas_angular(ib))
        exps = np.asarray(mol.bas_exp(ib), dtype=np.float64)
        c_lib = np.asarray(mol._libcint_ctr_coeff(ib), dtype=np.float64)
        nprim, nctr = c_lib.shape
        ncart = (l + 1) * (l + 2) // 2
        if mol.cart:
            nang = ncart
            if l == 0:
                ang_mat = np.eye(ncart) * sqrt_1_4pi
            elif l == 1:
                ang_mat = np.eye(ncart) * sqrt_3_4pi
            else:
                ang_mat = np.eye(ncart)
        else:
            nang = 2 * l + 1
            ang_mat = gto.cart2sph(l, normalized=None)
        nd = nctr * nang
        mosub = mo_arr[p0 : p0 + nd, :].reshape(nctr, nang, nmo)
        prim_blk = np.einsum("pk,cy,kyi->cpi", c_lib, ang_mat, mosub)
        powers = _pyscf_cart_powers(l)
        for ic, pw in enumerate(powers):
            tcode = lxyz_to_keith_type(*pw)
            for ip in range(nprim):
                raw_ctr.append(ia)
                raw_typ.append(tcode)
                raw_lxyz.append(pw)
                raw_exp.append(float(exps[ip]))
                raw_rows.append(prim_blk[ic, ip, :])
        p0 += nd

    if not merge_duplicates:
        return (
            np.asarray(raw_ctr, dtype=np.int32),
            np.asarray(raw_typ, dtype=np.int32),
            np.asarray(raw_lxyz, dtype=np.int32),
            np.asarray(raw_exp, dtype=np.float64),
            np.vstack(raw_rows).T.copy(),
        )

    key_to_idx: Dict[Tuple[int, int, str], int] = {}
    u_ctr, u_typ, u_lxyz, u_exp, u_rows = [], [], [], [], []
    for c_id, t_id, pw, al, row in zip(raw_ctr, raw_typ, raw_lxyz, raw_exp, raw_rows):
        k = (c_id, t_id, f"{al:.14e}")
        idx = key_to_idx.get(k)
        if idx is None:
            key_to_idx[k] = len(u_rows)
            u_ctr.append(c_id)
            u_typ.append(t_id)
            u_lxyz.append(pw)
            u_exp.append(al)
            u_rows.append(row.copy())
        else:
            u_rows[idx] += row
    return (
        np.asarray(u_ctr, dtype=np.int32),
        np.asarray(u_typ, dtype=np.int32),
        np.asarray(u_lxyz, dtype=np.int32),
        np.asarray(u_exp, dtype=np.float64),
        np.vstack(u_rows).T.copy(),
    )


def _fmt_int_list(tag: str, vals: Sequence[int], shift: int = 0, per_line: int = 10) -> str:
    lines = [f"<{tag}>"]
    buf: List[str] = []
    for i, v in enumerate(vals):
        buf.append(f" {int(v) + shift}")
        if (i % per_line == per_line - 1) or (i + 1 == len(vals)):
            lines.append("".join(buf))
            buf = []
    lines.append(f"</{tag}>")
    return "\n".join(lines) + "\n"


def _fmt_real_list(tag: str, vals: Sequence[float], per_line: int = 5) -> str:
    flat = np.asarray(vals, dtype=np.float64).ravel()
    lines = [f"<{tag}>"]
    buf: List[str] = []
    for i, v in enumerate(flat):
        buf.append(f" {float(v):.16e}")
        if (i % per_line == per_line - 1) or (i + 1 == flat.size):
            lines.append("".join(buf))
            buf = []
    lines.append(f"</{tag}>")
    return "\n".join(lines) + "\n"


def _fmt_lxyz_list(tag: str, lxyz: np.ndarray) -> str:
    arr = np.asarray(lxyz, dtype=np.int32).reshape(-1, 3)
    lines = [f"<{tag}>"]
    for lx, ly, lz in arr:
        lines.append(f" {int(lx)} {int(ly)} {int(lz)}")
    lines.append(f"</{tag}>")
    return "\n".join(lines) + "\n"


def _fmt_mo_block(tag: str, coeffs: np.ndarray) -> str:
    mat = np.asarray(coeffs, dtype=np.float64)
    lines = [f"<{tag}>"]
    n_mo, n_prims = mat.shape
    for im in range(n_mo):
        lines.append(f"<MO Number>\n {im + 1}\n</MO Number>")
        buf: List[str] = []
        for ip in range(n_prims):
            buf.append(f" {float(mat[im, ip]):.16e}")
            if (ip % 5 == 4) or (ip + 1 == n_prims):
                lines.append("".join(buf))
                buf = []
    lines.append(f"</{tag}>")
    return "\n".join(lines) + "\n"


def _common_header(
    title: str,
    keywords: str,
    model: str,
    atomic_numbers: Sequence[float],
    nuclear_charges: Sequence[float],
    coords_bohr: np.ndarray,
    n_prims: int,
    n_mo_occ: int,
    net_charge: float,
    n_electrons: float,
    n_alpha: Optional[int] = None,
    n_beta: Optional[int] = None,
    multiplicity: Optional[int] = None,
) -> str:
    coords = np.asarray(coords_bohr, dtype=np.float64).reshape(-1, 3)
    n_atoms = coords.shape[0]
    parts = [
        f"<Title>\n {title}\n</Title>\n",
        f"<Keywords>\n {keywords}\n</Keywords>\n",
        f"<Number of Nuclei>\n {n_atoms}\n</Number of Nuclei>\n",
        f"<Number of Primitives>\n {int(n_prims)}\n</Number of Primitives>\n",
    ]
    if n_mo_occ > 0:
        parts.append(
            f"<Number of Occupied Molecular Orbitals>\n {int(n_mo_occ)}\n</Number of Occupied Molecular Orbitals>\n"
        )
    parts.append(f"<Net Charge>\n {float(net_charge):.16e}\n</Net Charge>\n")
    if abs(n_electrons - round(n_electrons)) < 1e-6:
        parts.append(f"<Number of Electrons>\n {int(round(n_electrons))}\n</Number of Electrons>\n")
    else:
        parts.append(f"<Number of Electrons>\n {float(n_electrons):.12f}\n</Number of Electrons>\n")
    if n_alpha is not None:
        parts.append(f"<Number of Alpha Electrons>\n {int(n_alpha)}\n</Number of Alpha Electrons>\n")
    if n_beta is not None:
        parts.append(f"<Number of Beta Electrons>\n {int(n_beta)}\n</Number of Beta Electrons>\n")
    if multiplicity is not None and multiplicity > 0:
        parts.append(f"<Electronic Spin Multiplicity>\n {int(multiplicity)}\n</Electronic Spin Multiplicity>\n")
    parts.append(f"<Model>\n {model}\n</Model>\n")
    z_int = [int(round(float(z))) for z in atomic_numbers]
    if all(1 <= z <= len(_ELEMENT_SYMBOLS) for z in z_int):  # critic2 and Multiwfn require the names
        parts.append(
            "<Nuclear Names>\n"
            + "".join(f" {_ELEMENT_SYMBOLS[z - 1]}{a + 1}\n" for a, z in enumerate(z_int))
            + "</Nuclear Names>\n"
        )
    parts.append(
        "<Atomic Numbers>\n"
        + "".join(f" {int(round(float(z)))}\n" for z in atomic_numbers)
        + "</Atomic Numbers>\n"
    )
    parts.append(_fmt_real_list("Nuclear Charges", nuclear_charges, per_line=5))
    parts.append(
        "<Nuclear Cartesian Coordinates>\n"
        + "".join(f" {float(x):.16e} {float(y):.16e} {float(z):.16e}\n" for x, y, z in coords)
        + "</Nuclear Cartesian Coordinates>\n"
    )
    return "".join(parts)


def write_aim_wfx_1c(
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
    rdm_archive_text: Optional[str] = None,
    gas_spec_text: Optional[str] = None,
) -> Path:
    """Write a canonical AIM-WFX-3.0 1c scalar wavefunction file."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lxyz_arr = np.asarray(prim_lxyz, dtype=np.int32).reshape(-1, 3)
    n_prims = lxyz_arr.shape[0]
    keith_types = [lxyz_to_keith_type(lx, ly, lz) for lx, ly, lz in lxyz_arr]
    mo_re = np.asarray(mo_coeffs_re, dtype=np.float64)
    n_mo = mo_re.shape[0]

    chunks = [
        _common_header(
            title,
            keywords,
            model,
            atomic_numbers,
            nuclear_charges,
            coords_bohr,
            n_prims,
            n_mo,
            net_charge,
            n_electrons,
            n_alpha=n_alpha,
            n_beta=n_beta,
            multiplicity=multiplicity,
        ),
        _fmt_int_list("Primitive Centers", prim_center_0based, shift=1, per_line=10),
        _fmt_int_list("Primitive Types", keith_types, shift=0, per_line=10),
        _fmt_real_list("Primitive Exponents", prim_exponents, per_line=5),
        _fmt_real_list("Molecular Orbital Occupation Numbers", mo_occ, per_line=5),
    ]
    if mo_energies is not None:
        chunks.append(_fmt_real_list("Molecular Orbital Energies", mo_energies, per_line=5))
    if mo_spin_types is not None:
        chunks.append(
            "<Molecular Orbital Spin Types>\n"
            + "".join(f" {s}\n" for s in mo_spin_types)
            + "</Molecular Orbital Spin Types>\n"
        )
    chunks.append(_fmt_mo_block("Molecular Orbital Primitive Coefficients", mo_re))
    if mo_coeffs_im is not None:
        chunks.append(
            _fmt_mo_block(
                "Molecular Orbital Primitive Coefficients Imag",
                np.asarray(mo_coeffs_im, dtype=np.float64),
            )
        )
    if energy_hartree is not None:
        chunks.append(f"<Energy = T + Vne + Vee + Vnn>\n {float(energy_hartree):.16e}\n</Energy = T + Vne + Vee + Vnn>\n")
    if virial_ratio is not None:
        chunks.append(f"<Virial Ratio (-V/T)>\n {float(virial_ratio):.16e}\n</Virial Ratio (-V/T)>\n")
    chunks.append("<AIM Extended WFX Version>\n AIM-WFX-3.0  QCMaquis\n</AIM Extended WFX Version>\n")
    chunks.append(_fmt_lxyz_list("Primitive Exponents Lx Ly Lz", lxyz_arr))

    if ext_mo_coeffs_re is not None and state_1rdms:
        ext_mat = np.asarray(ext_mo_coeffs_re, dtype=np.float64)
        chunks.append(f"<Extended MO Count>\n {ext_mat.shape[0]}\n</Extended MO Count>\n")
        chunks.append(_fmt_mo_block("Extended MO Primitive Coefficients", ext_mat))
    if state_1rdms:
        chunks.append("<State Specific 1-RDMs>\n")
        for st1, kind, mat in state_1rdms:
            arr = np.asarray(mat, dtype=np.float64).ravel()
            chunks.append(f"<RDM Block>\n {int(st1)} {kind}\n")
            buf: List[str] = []
            for i, v in enumerate(arr):
                buf.append(f" {float(v):.16e}")
                if (i % 5 == 4) or (i + 1 == arr.size):
                    chunks.append("".join(buf) + "\n")
                    buf = []
            chunks.append("</RDM Block>\n")
        chunks.append("</State Specific 1-RDMs>\n")
    if active_mo_indices_0based and active_2rdms:
        n_act = len(active_mo_indices_0based)
        chunks.append(f"<Active 2-RDMs>\n {n_act}\n")
        chunks.append(" " + " ".join(str(int(u) + 1) for u in active_mo_indices_0based) + "\n")
        for st1, tens in active_2rdms:
            arr = np.asarray(tens, dtype=np.float64).ravel()
            chunks.append(f"<2RDM Block>\n {int(st1)}\n")
            buf = []
            for i, v in enumerate(arr):
                buf.append(f" {float(v):.16e}")
                if (i % 5 == 4) or (i + 1 == arr.size):
                    chunks.append("".join(buf) + "\n")
                    buf = []
            chunks.append("</2RDM Block>\n")
        chunks.append("</Active 2-RDMs>\n")
    if rdm_archive_text:
        chunks.append(rdm_archive_text)
    if gas_spec_text:
        chunks.append(f"<GAS Subspace Specification>\n{gas_spec_text}\n</GAS Subspace Specification>\n")
    chunks.append("<End of WFX File>\n")
    out_p.write_text("".join(chunks), encoding="utf-8")
    return out_p


def write_aim_wfx_4c(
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
    c_au: float = 137.035999084,
    energy_hartree: Optional[float] = None,
    net_charge: float = 0.0,
    title: str = "QCMaquis 4c-DMRG PGA-WFX-2.0 Wavefunction",
    gas_spec_text: Optional[str] = None,
) -> Path:
    """Write a canonical PGA-WFX-2.0 relativistic 4c Kramers spinor WFX file."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    l_lxyz = np.asarray(large_lxyz, dtype=np.int32).reshape(-1, 3)
    n_prim_l = l_lxyz.shape[0]
    l_keith = [lxyz_to_keith_type(lx, ly, lz) for lx, ly, lz in l_lxyz]
    lab = np.asarray(large_alpha_beta_re_im, dtype=np.float64).reshape(-1, n_prim_l, 4)
    n_spinors = lab.shape[0]
    n_kp = max(1, n_spinors // 2)

    chunks = [
        _common_header(
            title,
            "GTO",
            "4C-DMRG",
            atomic_numbers,
            nuclear_charges,
            coords_bohr,
            n_prim_l,
            0,
            net_charge,
            n_electrons,
        ),
        _fmt_int_list("Primitive Centers", large_center_0based, shift=1, per_line=10),
        _fmt_int_list("Primitive Types", l_keith, shift=0, per_line=10),
        _fmt_real_list("Primitive Exponents", large_exponents, per_line=5),
    ]
    if energy_hartree is not None:
        chunks.append(f"<Energy = T + Vne + Vee + Vnn>\n {float(energy_hartree):.16e}\n</Energy = T + Vne + Vee + Vnn>\n")
    chunks.append("<PGA Extended WFX Version>\n PGA-WFX-2.0  QCMaquis\n</PGA Extended WFX Version>\n")
    chunks.append(_fmt_lxyz_list("Primitive Exponents Lx Ly Lz", l_lxyz))
    chunks.append("<Relativistic 4c and X2C Spinor Blocks>\n")
    chunks.append(f"<Relativistic Hamiltonian>\n {hamiltonian}\n</Relativistic Hamiltonian>\n")
    chunks.append(f"<Speed of Light au>\n {float(c_au):.16e}\n</Speed of Light au>\n")

    n_prim_s = 0 if small_lxyz is None else int(np.asarray(small_lxyz).reshape(-1, 3).shape[0])
    chunks.append(f"<Small Component Primitive Count>\n {n_prim_s}\n</Small Component Primitive Count>\n")
    if n_prim_s > 0 and small_center_0based is not None and small_exponents is not None:
        s_lxyz = np.asarray(small_lxyz, dtype=np.int32).reshape(-1, 3)
        s_keith = [lxyz_to_keith_type(lx, ly, lz) for lx, ly, lz in s_lxyz]
        chunks.append(_fmt_int_list("Small Component Primitive Centers", small_center_0based, shift=1, per_line=10))
        chunks.append(_fmt_int_list("Small Component Primitive Types", s_keith, shift=0, per_line=10))
        chunks.append(_fmt_real_list("Small Component Primitive Exponents", small_exponents, per_line=5))
        chunks.append(_fmt_lxyz_list("Small Component Primitive Exponents Lx Ly Lz", s_lxyz))

    chunks.append(f"<Kramers Spinor Count>\n {n_spinors}\n</Kramers Spinor Count>\n")
    chunks.append(f"<Kramers Pair Spinor Count>\n {n_kp}\n</Kramers Pair Spinor Count>\n")
    chunks.append("<Quaternion Kramers Spinor Basis>\n")
    sab = (
        np.asarray(small_alpha_beta_re_im, dtype=np.float64).reshape(n_spinors, n_prim_s, 4)
        if (n_prim_s > 0 and small_alpha_beta_re_im is not None)
        else None
    )
    for s in range(n_spinors):
        ev = float(spinor_energies[s]) if spinor_energies is not None else 0.0
        ov = float(spinor_occ[s]) if spinor_occ is not None else 0.0
        chunks.append(f"<Spinor Number>\n {s + 1}\n</Spinor Number>\n")
        chunks.append(f" {s // 2 + 1} {1 if s % 2 == 0 else -1} {ev:.16e} {ov:.16e} 0\n")
        chunks.append("<Large Spinor AlphaRe AlphaIm BetaRe BetaIm>\n")
        for i in range(n_prim_l):
            a0, a1, b0, b1 = lab[s, i]
            chunks.append(f" {a0:.16e} {a1:.16e} {b0:.16e} {b1:.16e}\n")
        chunks.append("</Large Spinor AlphaRe AlphaIm BetaRe BetaIm>\n")
        if sab is not None:
            chunks.append("<Small Spinor AlphaRe AlphaIm BetaRe BetaIm>\n")
            for i in range(n_prim_s):
                a0, a1, b0, b1 = sab[s, i]
                chunks.append(f" {a0:.16e} {a1:.16e} {b0:.16e} {b1:.16e}\n")
            chunks.append("</Small Spinor AlphaRe AlphaIm BetaRe BetaIm>\n")
    chunks.append("</Quaternion Kramers Spinor Basis>\n")

    if gas_spec_text:
        chunks.append(f"<GAS Subspace Specification>\n{gas_spec_text}\n</GAS Subspace Specification>\n")
    if kramers_1rdms:
        chunks.append("<Kramers State Specific Spinor 1-RDMs>\n")
        for st1, kind, re_m, im_m in kramers_1rdms:
            chunks.append(f"<KRDM Block>\n {int(st1)} {kind} {n_spinors}\n")
            chunks.append(_fmt_real_list("Real Part", re_m, per_line=5))
            chunks.append(_fmt_real_list("Imag Part", im_m, per_line=5))
            chunks.append("</KRDM Block>\n")
        chunks.append("</Kramers State Specific Spinor 1-RDMs>\n")
    if active_spinor_map_0based and kramers_active_2rdms:
        n_act = len(active_spinor_map_0based)
        chunks.append(
            f"<Kramers State Specific Active 2-RDMs>\n {len(kramers_active_2rdms)} {n_act} {n_spinors}\n"
        )
        chunks.append(_fmt_int_list("Active Spinor Map", active_spinor_map_0based, shift=1, per_line=10))
        for st1, kind, re_t, im_t in kramers_active_2rdms:
            chunks.append(f"<K2RDM Block>\n {int(st1)} {kind} {n_act}\n")
            chunks.append(_fmt_real_list("Real Part", re_t, per_line=5))
            chunks.append(_fmt_real_list("Imag Part", im_t, per_line=5))
            chunks.append("</K2RDM Block>\n")
        chunks.append("</Kramers State Specific Active 2-RDMs>\n")
    chunks.append("</Relativistic 4c and X2C Spinor Blocks>\n")
    chunks.append("<End of WFX File>\n")
    out_p.write_text("".join(chunks), encoding="utf-8")
    return out_p


def write_aim_wfx_prebo(
    path: str | Path,
    *,
    species: Sequence[Dict[str, Any]],
    title: str = "QCMaquis PreBO AIM-WFX-3.0 Wavefunction",
    coordinate_frame: str = "body_frame",
    rdm_norm: str = "PARTICLE_COUNTING",
) -> Path:
    """Write a PreBO multicomponent AIM-WFX-3.0 (<Non-BO Quantum Species>) file."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    chunks = [
        f"<Title>\n {title}\n</Title>\n",
        "<AIM Extended WFX Version>\n AIM-WFX-3.0  QCMaquis-PreBO\n</AIM Extended WFX Version>\n",
        "<Non-BO Quantum Species>\n",
        f"<Number of Quantum Species>\n {len(species)}\n</Number of Quantum Species>\n",
        f"<Coordinate Frame>\n {coordinate_frame}\n</Coordinate Frame>\n",
        f"<RDM Normalization>\n {rdm_norm}\n</RDM Normalization>\n",
    ]
    for sp in species:
        coords = np.asarray(sp["coords_bohr"], dtype=np.float64).reshape(-1, 3)
        lxyz = np.asarray(sp["lxyz"], dtype=np.int32).reshape(-1, 3)
        exps = np.asarray(sp["exponents"], dtype=np.float64).ravel()
        n_prims = coords.shape[0]
        ptypes = [lxyz_to_keith_type(lx, ly, lz) for lx, ly, lz in lxyz]
        chunks.extend([
            "<Quantum Species>\n",
            f"<Species Symbol>\n {sp['symbol']}\n</Species Symbol>\n",
            f"<Species Mass Me>\n {float(sp['mass_me']):.16e}\n</Species Mass Me>\n",
            f"<Species Charge>\n {float(sp['charge']):.16e}\n</Species Charge>\n",
            f"<Species Spin>\n {float(sp['spin']):.16e}\n</Species Spin>\n",
            f"<Species Statistics>\n {sp['statistics']}\n</Species Statistics>\n",
            f"<Species Particle Count>\n {float(sp['n_particles']):.16e}\n</Species Particle Count>\n",
            f"<Species Number of Primitives>\n {n_prims}\n</Species Number of Primitives>\n",
            _fmt_real_list("Species Primitive Centers", coords, per_line=3),
            _fmt_int_list("Species Primitive Types", ptypes, shift=0, per_line=10),
            _fmt_real_list("Species Primitive Exponents", exps, per_line=5),
            _fmt_lxyz_list("Species Primitive Exponents Lx Ly Lz", lxyz),
        ])
        if sp.get("occ") is not None and sp.get("orb_coeffs") is not None:
            occ = np.asarray(sp["occ"], dtype=np.float64).ravel()
            moc = np.asarray(sp["orb_coeffs"], dtype=np.float64).ravel()
            chunks.append(f"<Species Natural Orbitals Count>\n {occ.size}\n</Species Natural Orbitals Count>\n")
            chunks.append(_fmt_real_list("Species Natural Orbital Occupations", occ, per_line=5))
            chunks.append(_fmt_real_list("Species Natural Orbital Coefficients", moc, per_line=5))
        elif sp.get("rdm1") is not None and sp.get("mo_prim_coeffs") is not None:
            dm1 = np.asarray(sp["rdm1"], dtype=np.float64)
            c_mo = np.asarray(sp["mo_prim_coeffs"], dtype=np.float64)
            evals, evecs = np.linalg.eigh(0.5 * (dm1 + dm1.T))
            order = np.argsort(evals)[::-1]
            occ = evals[order]
            no_c = evecs[:, order].T @ c_mo
            chunks.append(f"<Species Natural Orbitals Count>\n {occ.size}\n</Species Natural Orbitals Count>\n")
            chunks.append(_fmt_real_list("Species Natural Orbital Occupations", occ, per_line=5))
            chunks.append(_fmt_real_list("Species Natural Orbital Coefficients", no_c, per_line=5))
        elif sp.get("rdm1") is not None:
            chunks.append(_fmt_real_list("Species Primitive 1-RDM", sp["rdm1"], per_line=5))
        if sp.get("ea_2rdm") is not None and sp.get("ea_n_e_orb") and sp.get("ea_n_sp_orb"):
            ea = np.asarray(sp["ea_2rdm"], dtype=np.float64).ravel()
            ne_o = int(sp["ea_n_e_orb"])
            nsp_o = int(sp["ea_n_sp_orb"])
            chunks.append(f"<Species Electron-Nucleus Pair 2-RDM>\n {ne_o} {nsp_o}\n")
            vals = ea.tolist()
            for idx_v in range(0, len(vals), 5):
                chunks.append(" " + " ".join(f"{v:.16e}" for v in vals[idx_v : idx_v + 5]) + "\n")
            chunks.append("</Species Electron-Nucleus Pair 2-RDM>\n")
        chunks.append("</Quantum Species>\n")
    chunks.append("</Non-BO Quantum Species>\n")
    chunks.append("<End of WFX File>\n")
    out_p.write_text("".join(chunks), encoding="utf-8")
    return out_p


def export_prebo_sa_gasscf_to_wfx(
    path: str | Path,
    species_specs: Sequence[Dict[str, Any]],
    *,
    sa_rdm1: Sequence[np.ndarray],
    sa_ea_2rdm: Optional[Dict[int, np.ndarray]] = None,
    title: str = "QCMaquis PreBO-DMRG-SA-GASSCF AIM-WFX-3.0",
    coordinate_frame: str = "body_frame",
    rdm_norm: str = "PARTICLE_COUNTING",
) -> Path:
    """Export PreBO-DMRG-SA-GASSCF species natural orbitals/1-RDMs and Gamma^{e alpha}."""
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
    return write_aim_wfx_prebo(
        path,
        species=payload,
        title=title,
        coordinate_frame=coordinate_frame,
        rdm_norm=rdm_norm,
    )


def export_pyscf_dmrg_to_wfx(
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
    title: str = "QCMaquis DMRG-SCF AIM-WFX-3.0",
    gas_spec_text: Optional[str] = None,
) -> Path:
    """Export PySCF + QCMaquis 1c DMRG/SA-GASSCF wavefunction into AIM-WFX-3.0."""
    mo_arr = np.asarray(mo_coeff, dtype=np.float64)
    n_mo = mo_arr.shape[1]
    n_act_use = (n_mo - n_core) if n_act is None else int(n_act)
    n_occ_space = n_core + n_act_use
    mo_occ_sub = mo_arr[:, :n_occ_space]

    ctr0, _, lxyz, exps, mo_prim = unfold_pyscf_mol_to_raw_primitives(mol, mo_occ_sub)
    occ = np.zeros(n_occ_space, dtype=np.float64)
    occ[:n_core] = 2.0
    if rdm1_act is not None:
        dm1 = np.asarray(rdm1_act, dtype=np.float64)
        occ[n_core:n_occ_space] = np.clip(np.diag(dm1), 0.0, 2.0)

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

    n_elec = float(mol.tot_electrons())
    spin = int(getattr(mol, "spin", 0))
    n_alpha = int((round(n_elec) + spin) // 2)
    n_beta = int((round(n_elec) - spin) // 2)
    at_nums = [float(mol.atom_charge(a)) for a in range(mol.natm)]
    nuc_q = [float(mol.atom_charge(a)) for a in range(mol.natm)]
    coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)

    rdm_archive_text = None
    if state_identity is not None:
        if len(state_1rdms) != 1 or len(active_2rdms) != 1:
            raise ValueError("exact QCMaquis state identity requires one matching 1- and 2-RDM block")
        if state_1rdms[0][0] != active_2rdms[0][0] or state_1rdms[0][1] != "CI_UNRELAXED":
            raise ValueError("exact QCMaquis state identity must match the CI_UNRELAXED rank-1/2 block")
        identity = dict(state_identity)
        identity["n_core"] = int(n_core)
        archive = build_scalar_state_archive(
            identity,
            mo_primitive_coeffs=mo_prim,
            rdm1_full=state_1rdms[0][2],
            rdm2_active_chemist=active_2rdms[0][1],
            active_mo_indices_0based=list(range(n_core, n_occ_space)),
            n_electrons=n_elec,
        )
        rdm_archive_text = state_archive_wfx_text(archive)

    return write_aim_wfx_1c(
        path,
        atomic_numbers=at_nums,
        nuclear_charges=nuc_q,
        coords_bohr=coords,
        prim_center_0based=ctr0,
        prim_lxyz=lxyz,
        prim_exponents=exps,
        mo_occ=occ,
        mo_coeffs_re=mo_prim,
        n_electrons=n_elec,
        title=title,
        net_charge=float(getattr(mol, "charge", 0)),
        n_alpha=n_alpha,
        n_beta=n_beta,
        multiplicity=spin + 1,
        energy_hartree=energy_hartree,
        ext_mo_coeffs_re=mo_prim if state_1rdms else None,
        state_1rdms=state_1rdms or None,
        active_mo_indices_0based=list(range(n_core, n_occ_space)) if active_2rdms else None,
        active_2rdms=active_2rdms or None,
        rdm_archive_text=rdm_archive_text,
        gas_spec_text=gas_spec_text,
    )


def maybe_export_aim_wfx_from_env(
    tag: str,
    n_orb: int,
    n_elec: float,
    energy_hartree: float,
    symmetry: str,
    rdm1: Optional[np.ndarray] = None,
    rdm2: Optional[np.ndarray] = None,
) -> Optional[Path]:
    """Silent post-run hook active only when QCMAQUIS_AIM_EXPORT_DIR is set."""
    exp_dir = os.environ.get("QCMAQUIS_AIM_EXPORT_DIR", "").strip()
    if not exp_dir or n_orb <= 0:
        return None
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in tag).strip("_") or "qcmaquis"
    out_path = Path(exp_dir) / f"{safe}.wfx"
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
        k2 = None
        if rdm2 is not None:
            r2 = np.asarray(rdm2, dtype=np.complex128)
            k2 = [(1, "CI_UNRELAXED", r2.real, r2.imag)]
        return write_aim_wfx_4c(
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
    return write_aim_wfx_1c(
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
