# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""State record shared by the AIM-WFX and AIM-H5 exporters of PySCF + QCMaquis calculations.

Both exporters take the same inputs (a PySCF molecule, the orbitals, and for every exported
root its active-space RDMs and energy) and write the same states; they differ only in the
file format. Everything that decides what is written, and what is refused, is done once here:

* the operator guard (no ECP, finite nuclei, X2C, density fitting, solvent, fields),
* the identities of every root's RDMs and their contraction with integrals rebuilt from the
  molecule, which must give the energy of that root,
* the multiplicity, taken from the state and checked against the molecule,
* the state catalog with ensemble weights, the selected root and the coverage of what is
  not exported,
* the native energy terms of the selected root that AIM compares with its own evaluation,
* the evidence record: residuals, digests, convergence and truncation of each run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .aim_operator_guard import check_pyscf_operator
from .aim_rdm_catalog import build_state_archive
from .aim_rdm_checks import (
    ActiveSpaceHamiltonian,
    RdmCheckError,
    check_rdm_energy,
    reconstruct_full_pair_density,
    validate_active_rdm1,
    validate_active_rdms,
)
from .aim_run_evidence import sha256_array
from .aim_wfx_exporter import unfold_pyscf_mol_to_raw_primitives

NATIVE_TERMS_IDENTITY = "total = one_electron + nuclear_repulsion + two_electron"
EXPORT_EVIDENCE_SCHEMA = "qcmaquis.aim.export_evidence.v1"


@dataclass
class PyscfDmrgState:
    """Everything the file writers need for the exported DMRG states."""

    atomic_numbers: List[float]
    nuclear_charges: List[float]
    coords_bohr: np.ndarray
    prim_center_0based: Any
    prim_lxyz: np.ndarray
    prim_exponents: Any
    mo_occ: np.ndarray
    mo_prim_coeffs: np.ndarray
    n_electrons: float
    net_charge: float
    n_alpha: int
    n_beta: int
    multiplicity: int
    energy_hartree: Optional[float]
    state_1rdms: List[Tuple[int, str, np.ndarray]]
    active_2rdms: List[Tuple[int, np.ndarray]]
    active_mo_indices_0based: List[int]
    state_archive: Optional[Dict[str, Any]]
    native_energy_terms: Optional[Dict[str, Any]] = None
    virial_ratio: Optional[float] = None
    evidence: Dict[str, Any] = field(default_factory=dict)


def _orbital_orthonormality_error(mol: Any, coeff: np.ndarray) -> float:
    overlap = mol.intor_symmetric("int1e_ovlp")
    gram = coeff.T @ overlap @ coeff
    return float(np.max(np.abs(gram - np.eye(coeff.shape[1]))))


def prepare_pyscf_dmrg_state(
    mol: Any,
    mo_coeff: np.ndarray,
    *,
    n_core: int = 0,
    n_act: Optional[int] = None,
    rdm1_act: Optional[np.ndarray] = None,
    rdm2_act_chem: Optional[np.ndarray] = None,
    energy_hartree: Optional[float] = None,
    state_identity: Optional[Mapping[str, Any]] = None,
    run_evidence: Optional[Mapping[str, Any]] = None,
    states: Optional[Sequence[Mapping[str, Any]]] = None,
    selected_state: Optional[int] = None,
    ensemble: Optional[Mapping[str, Any]] = None,
    mf: Optional[Any] = None,
    reconstruct_full_pair: bool = False,
    rdm_tolerance: float = 1e-8,
    energy_tolerance: float = 1e-8,
) -> PyscfDmrgState:
    """Collect, check and describe the exported states; raise if anything about them is not verified.

    One state is given by the arguments ``rdm1_act``, ``rdm2_act_chem``, ``energy_hartree``,
    ``state_identity`` and ``run_evidence``; several by ``states``, a sequence of mappings with
    the keys ``rdm1_act``, ``rdm2_act_chem``, ``energy_hartree``, ``identity`` and ``run_evidence``.
    The energy is the total energy (nuclear repulsion and inactive core included) of the state
    as the DMRG reported it. With several states ``selected_state`` (a position in ``states``)
    names the one AIM analyses, and ``ensemble`` (``id``, ``label``, ``weights`` aligned with the
    states, None for a root outside the ensemble) records a state average. ``mf`` is the
    mean-field or CASCI object the integrals came from, if there is one, so its settings can be
    checked as well. With ``reconstruct_full_pair`` (and an inactive core) the pair density over
    all exported orbitals is rebuilt from the closed inactive determinant, checked by trace,
    contraction and its own energy contraction, and exported as the rank-2 tensor.
    """
    if states is not None and (rdm1_act is not None or rdm2_act_chem is not None or state_identity is not None):
        raise ValueError("give either states or the single-state arguments, not both")
    if states is None:
        states = [{
            "rdm1_act": rdm1_act, "rdm2_act_chem": rdm2_act_chem, "energy_hartree": energy_hartree,
            "identity": state_identity, "run_evidence": run_evidence,
        }] if (rdm1_act is not None or rdm2_act_chem is not None) else []
    elif energy_hartree is not None:
        raise ValueError("with several states each state carries its own energy_hartree")
    states = [dict(s) for s in states]
    n_states = len(states)
    if n_states > 1 and selected_state is None:
        raise ValueError("several states are exported: name the one AIM analyses with selected_state")
    selected = 0 if selected_state is None else int(selected_state)
    if n_states and not 0 <= selected < n_states:
        raise ValueError("selected_state %d is not one of the %d states" % (selected, n_states))

    operator = check_pyscf_operator(mol, mf)

    mo_arr = np.asarray(mo_coeff, dtype=np.float64)
    n_mo = mo_arr.shape[1]
    n_act_use = (n_mo - n_core) if n_act is None else int(n_act)
    n_occ_space = n_core + n_act_use
    mo_occ_sub = mo_arr[:, :n_occ_space]
    orth_error = _orbital_orthonormality_error(mol, mo_occ_sub)
    if not orth_error <= 1e-8:
        raise RdmCheckError(
            "the exported orbitals are not orthonormal in the overlap of the molecule (max error %.3e)"
            % orth_error
        )

    n_elec = float(mol.tot_electrons())
    n_active_electrons = n_elec - 2.0 * n_core
    if n_active_electrons < 0.0 or abs(n_active_electrons - round(n_active_electrons)) > 1e-9:
        raise RdmCheckError(
            "%d inactive orbitals hold more electrons than the molecule has (%g)" % (n_core, n_elec)
        )

    any_pair = any(s.get("rdm2_act_chem") is not None for s in states)
    hamiltonian = ActiveSpaceHamiltonian(mol, mo_arr, n_core, n_act_use) if any_pair else None
    full_hamiltonian = (
        ActiveSpaceHamiltonian(mol, mo_arr, 0, n_occ_space) if (any_pair and reconstruct_full_pair and n_core > 0) else None
    )
    weights = None
    if ensemble is not None:
        weights = list(ensemble.get("weights", ()))
        if len(weights) != n_states:
            raise ValueError("the ensemble needs one weight (or None) per state")

    state_evidence: List[Dict[str, Any]] = []
    contracted_terms: List[Optional[Dict[str, float]]] = []
    for idx, entry in enumerate(states):
        label = "state %d" % (idx + 1)
        g1 = entry.get("rdm1_act")
        g2 = entry.get("rdm2_act_chem")
        if g1 is None:
            raise ValueError("%s has no 1-RDM" % label)
        g1 = np.asarray(g1, dtype=np.float64)
        entry["rdm1_act"] = g1
        if g1.shape != (n_act_use, n_act_use):
            raise RdmCheckError("%s: 1-RDM has shape %s for %d active orbitals" % (label, g1.shape, n_act_use))
        energy = entry.get("energy_hartree")
        record: Dict[str, Any] = {"index": idx + 1, "energy_hartree": energy}
        if g2 is not None:
            g2 = np.asarray(g2, dtype=np.float64)
            entry["rdm2_act_chem"] = g2
            if energy is None:
                raise RdmCheckError(
                    "%s: energy_hartree is required: the exported 2-RDM is checked against the DMRG energy "
                    "of its state" % label
                )
            record["rdm_residuals"] = validate_active_rdms(g1, g2, n_active_electrons, tol=rdm_tolerance)
            terms = hamiltonian.terms(g1, g2)
            record["contracted_terms"] = terms
            record["energy_residual"] = check_rdm_energy(terms, energy, tol=energy_tolerance, label=label)
            record["rdm2_sha256"] = sha256_array(g2)
            contracted_terms.append(terms)
        else:
            record["rdm_residuals"] = validate_active_rdm1(g1, n_active_electrons, tol=rdm_tolerance)
            contracted_terms.append(None)
        record["rdm1_sha256"] = sha256_array(g1)
        if entry.get("run_evidence") is not None:
            record["run"] = dict(entry["run_evidence"])
        state_evidence.append(record)

    spin_from_mol = int(getattr(mol, "spin", 0))
    multiplicity = spin_from_mol + 1
    identities: List[Optional[Dict[str, Any]]] = []
    for idx, entry in enumerate(states):
        ident = dict(entry["identity"]) if entry.get("identity") is not None else None
        if ident is not None and "multiplicity" in ident and int(ident["multiplicity"]) != spin_from_mol + 1:
            raise RdmCheckError(
                "the DMRG state %d has multiplicity %d but the molecule is declared with spin %d (multiplicity %d)"
                % (idx + 1, int(ident["multiplicity"]), spin_from_mol, spin_from_mol + 1)
            )
        identities.append(ident)
    if n_states > 1 and any(i is None for i in identities):
        raise ValueError("several states need an identity (root, symmetry, spin sector) each")
    n_alpha = int((round(n_elec) + multiplicity - 1) // 2)
    n_beta = int((round(n_elec) - multiplicity + 1) // 2)
    active_mo_indices = list(range(n_core, n_occ_space))

    ctr0, _, lxyz, exps, mo_prim = unfold_pyscf_mol_to_raw_primitives(mol, mo_occ_sub)

    state_1rdms: List[Tuple[int, str, np.ndarray]] = []
    active_2rdms: List[Tuple[int, np.ndarray]] = []
    full_1rdms: List[np.ndarray] = []
    for st_idx, entry in enumerate(states, start=1):
        full_1 = np.zeros((n_occ_space, n_occ_space), dtype=np.float64)
        for i in range(n_core):
            full_1[i, i] = 2.0
        full_1[n_core:n_occ_space, n_core:n_occ_space] = entry["rdm1_act"]
        full_1rdms.append(full_1)
        state_1rdms.append((st_idx, "CI_UNRELAXED", full_1))
        if entry.get("rdm2_act_chem") is not None:
            active_2rdms.append((st_idx, entry["rdm2_act_chem"]))

    occ = np.zeros(n_occ_space, dtype=np.float64)
    occ[:n_core] = 2.0
    if states:
        occ[n_core:n_occ_space] = np.clip(np.diag(states[selected]["rdm1_act"]), 0.0, 2.0)

    state_archive = None
    if n_states and any(i is not None for i in identities):
        if any(i is None for i in identities):
            raise ValueError("either every state has an identity or none does")
        if any(e.get("rdm2_act_chem") is None for e in states):
            raise ValueError("a state catalog binds each state to its 2-RDM: a state lacks one")
        catalog_states = []
        for idx, (entry, ident) in enumerate(zip(states, identities)):
            ident["n_core"] = int(n_core)
            ident.setdefault("multiplicity", multiplicity)
            energy = float(entry["energy_hartree"])
            if "energy_hartree" in ident and abs(float(ident["energy_hartree"]) - energy) > energy_tolerance:
                raise RdmCheckError(
                    "the energy in the state identity (%.12f) differs from the exported energy (%.12f)"
                    % (float(ident["energy_hartree"]), energy)
                )
            ident.setdefault("energy_hartree", energy)
            ident["selected"] = bool(idx == selected)
            ident.setdefault("selection_reason", (
                "the exporter was asked to analyse this root" if idx == selected
                else "another root was selected for analysis; this root is kept in the catalog"))
            if ensemble is not None:
                # AIM accepts an ensemble id, label and weight only on a member; a root outside the
                # ensemble stays in the catalog with an explicit "not a member".
                is_member = weights[idx] is not None
                ident["ensemble_member"] = bool(is_member)
                if is_member:
                    ident["ensemble_id"] = int(ensemble.get("id", 0))
                    if ensemble.get("label"):
                        ident["ensemble_label"] = str(ensemble["label"])
                    ident["ensemble_weight"] = float(weights[idx])
            item = {
                "identity": ident,
                "rdm1_full": full_1rdms[idx],
                "rdm2_active_chemist": entry["rdm2_act_chem"],
            }
            if reconstruct_full_pair and n_core > 0:
                full2 = reconstruct_full_pair_density(
                    full_1rdms[idx], entry["rdm2_act_chem"], list(range(n_core, n_occ_space)))
                label = "state %d (reconstructed pair density)" % (idx + 1)
                state_evidence[idx]["full_pair_residuals"] = validate_active_rdms(
                    full_1rdms[idx], full2, n_elec, tol=rdm_tolerance)
                full_terms = full_hamiltonian.terms(full_1rdms[idx], full2)
                state_evidence[idx]["full_pair_energy_residual"] = check_rdm_energy(
                    full_terms, entry["energy_hartree"], tol=energy_tolerance, label=label)
                item["rdm2_full_chemist"] = full2
            catalog_states.append(item)
        state_archive = build_state_archive(
            catalog_states,
            mo_primitive_coeffs=mo_prim,
            active_mo_indices_0based=active_mo_indices,
            n_core=n_core,
            n_electrons=n_elec,
        )

    native_terms = None
    sel_terms = contracted_terms[selected] if states else None
    sel_energy = states[selected].get("energy_hartree") if states else None
    if sel_terms is not None and abs(state_evidence[selected]["energy_residual"]) <= 1e-8 * max(1.0, abs(float(sel_energy))):
        root = identities[selected].get("native_root") if identities[selected] is not None else None
        native_terms = {
            "state": "QCMAQUIS_DMRG" if root is None else "QCMAQUIS_DMRG_ROOT_%d" % int(root),
            "identity": NATIVE_TERMS_IDENTITY,
            "terms": [
                ("one_electron", sel_terms["one_electron"]),
                ("nuclear_repulsion", sel_terms["nuclear_repulsion"]),
                ("two_electron", sel_terms["two_electron"]),
                ("total", sel_terms["total"]),
            ],
        }

    virial_ratio = None
    if states and sel_energy is not None:
        # -V/T of the selected root, V = E - T, T from its 1-RDM and the nonrelativistic kinetic
        # integrals (ECP and X2C inputs were refused by check_pyscf_operator)
        kinetic_mo = mo_occ_sub.T @ mol.intor_symmetric("int1e_kin") @ mo_occ_sub
        kinetic = float(np.einsum("ij,ij->", full_1rdms[selected], kinetic_mo))
        virial_ratio = 1.0 - float(sel_energy) / kinetic

    return PyscfDmrgState(
        atomic_numbers=[float(mol.atom_charge(a)) for a in range(mol.natm)],
        nuclear_charges=[float(mol.atom_charge(a)) for a in range(mol.natm)],
        coords_bohr=np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64),
        prim_center_0based=ctr0,
        prim_lxyz=lxyz,
        prim_exponents=exps,
        mo_occ=occ,
        mo_prim_coeffs=mo_prim,
        n_electrons=n_elec,
        net_charge=float(getattr(mol, "charge", 0)),
        n_alpha=n_alpha,
        n_beta=n_beta,
        multiplicity=multiplicity,
        energy_hartree=float(sel_energy) if sel_energy is not None else None,
        state_1rdms=state_1rdms,
        active_2rdms=active_2rdms,
        active_mo_indices_0based=active_mo_indices,
        state_archive=state_archive,
        native_energy_terms=native_terms,
        virial_ratio=virial_ratio,
        evidence={
            "schema": EXPORT_EVIDENCE_SCHEMA,
            "operator": operator,
            "orbital_orthonormality_max_error": orth_error,
            "mo_coeff_sha256": sha256_array(mo_occ_sub),
            "rebuilt_integrals_sha256": hamiltonian.digest() if hamiltonian is not None else None,
            "n_core": int(n_core),
            "n_active": int(n_act_use),
            "selected_state": int(selected) if states else None,
            "tolerances": {"rdm": rdm_tolerance, "energy_hartree": energy_tolerance},
            "states": state_evidence,
        },
    )
