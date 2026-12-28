# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Consistency checks on the RDMs QCMaquis measured, applied before they are exported to AIM.

The spin-summed active-space RDMs use the PySCF convention that AIM reads,
    gamma[p,q]     = <q+ p>              (trace N_act)
    Gamma[p,q,r,s] = <p+ r+ s q>         (trace N_act (N_act - 1)),
and the energy of the state is
    E = E_nuc + E_core + sum_tu h_eff[t,u] gamma[t,u] + 1/2 sum_tuvw (tu|vw) Gamma[t,u,v,w],
with the doubly occupied inactive orbitals folded into E_core and h_eff. A tensor that
passes the trace and contraction identities can still be wrong (an unpacker that sets a
wrong extra index image does so for closed-shell states of four or more electrons), so
the energy contraction against the integrals is the check that fixes the elements: it
must reproduce the energy of the matrix product state to the requested tolerance.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np


class RdmCheckError(ValueError):
    """Raised when exported RDMs are inconsistent or do not reproduce the DMRG energy."""


def validate_active_rdms(
    rdm1: np.ndarray,
    rdm2_chem: np.ndarray,
    n_active_electrons: float,
    *,
    tol: float = 1e-8,
) -> Dict[str, float]:
    """Check trace, contraction identity, Hermiticity and the four-fold symmetry.

    Returns the largest residual of each identity; raises RdmCheckError when one
    exceeds ``tol`` times the larger of 1 and the magnitude of the quantity checked.
    """
    g1 = np.asarray(rdm1)
    g2 = np.asarray(rdm2_chem)
    if g1.ndim != 2 or g1.shape[0] != g1.shape[1]:
        raise RdmCheckError("1-RDM must be a square matrix, got shape %s" % (g1.shape,))
    n = g1.shape[0]
    if g2.shape != (n, n, n, n):
        raise RdmCheckError("2-RDM shape %s does not match the %d active orbitals" % (g2.shape, n))
    if not (np.all(np.isfinite(g1)) and np.all(np.isfinite(g2))):
        raise RdmCheckError("RDMs contain non-finite values")
    if np.iscomplexobj(g1) or np.iscomplexobj(g2):
        raise RdmCheckError("complex RDMs belong to the relativistic routes, not the scalar export")
    n_el = float(n_active_electrons)

    residuals = {
        "trace_1rdm": abs(float(np.trace(g1)) - n_el),
        "trace_2rdm": abs(float(np.einsum("ppqq->", g2)) - n_el * (n_el - 1.0)),
        "contraction": float(np.max(np.abs(np.einsum("uvxx->uv", g2) - (n_el - 1.0) * g1))),
        "hermiticity_1rdm": float(np.max(np.abs(g1 - g1.T))),
        "symmetry_2rdm": float(
            max(
                np.max(np.abs(g2 - g2.transpose(2, 3, 0, 1))),
                np.max(np.abs(g2 - g2.transpose(1, 0, 3, 2))),
                np.max(np.abs(g2 - g2.transpose(3, 2, 1, 0))),
            )
        ),
    }
    limits = {
        "trace_1rdm": tol * max(1.0, n_el),
        "trace_2rdm": tol * max(1.0, n_el * (n_el - 1.0)),
        "contraction": tol * max(1.0, n_el),
        "hermiticity_1rdm": tol,
        "symmetry_2rdm": tol,
    }
    failed = [k for k, v in residuals.items() if not v <= limits[k]]
    if failed:
        detail = ", ".join("%s %.3e > %.3e" % (k, residuals[k], limits[k]) for k in failed)
        raise RdmCheckError("RDM identity check failed: " + detail)
    return residuals


def validate_active_rdm1(rdm1: np.ndarray, n_active_electrons: float, *, tol: float = 1e-8) -> Dict[str, float]:
    """Trace and Hermiticity of a spin-summed active-space 1-RDM."""
    g1 = np.asarray(rdm1)
    if g1.ndim != 2 or g1.shape[0] != g1.shape[1]:
        raise RdmCheckError("1-RDM must be a square matrix, got shape %s" % (g1.shape,))
    if not np.all(np.isfinite(g1)) or np.iscomplexobj(g1):
        raise RdmCheckError("1-RDM is not a finite real matrix")
    n_el = float(n_active_electrons)
    residuals = {
        "trace_1rdm": abs(float(np.trace(g1)) - n_el),
        "hermiticity_1rdm": float(np.max(np.abs(g1 - g1.T))),
    }
    if residuals["trace_1rdm"] > tol * max(1.0, n_el) or residuals["hermiticity_1rdm"] > tol:
        raise RdmCheckError(
            "1-RDM identity check failed: trace %.3e from %g electrons, asymmetry %.3e"
            % (residuals["trace_1rdm"], n_el, residuals["hermiticity_1rdm"])
        )
    return residuals


def reconstruct_full_pair_density(
    rdm1_full: np.ndarray, rdm2_active_chem: np.ndarray, active_mo_indices: Sequence[int]
) -> np.ndarray:
    """Spin-summed 2-RDM over all exported MOs of a closed inactive determinant times an active state.

    For a wavefunction |inactive determinant> x |active state> the inactive orbitals are
    uncorrelated with everything, so the cumulant of the full 2-RDM is the active one and
        Gamma[p,q,r,s] = gamma[p,q] gamma[r,s] - 1/2 gamma[p,s] gamma[r,q]  (+ cumulant, active block),
    with gamma the full 1-RDM (2 on the inactive diagonal) and PySCF's <p+ r+ s q> order.
    The result is exact for CASCI and CASSCF states; its trace, its contraction and its energy
    are checked by the caller.
    """
    g = np.asarray(rdm1_full, dtype=np.float64)
    g2 = np.asarray(rdm2_active_chem, dtype=np.float64)
    act = np.asarray(active_mo_indices, dtype=np.int64)
    ga = g[np.ix_(act, act)]
    cumulant = g2 - (np.einsum("tu,vw->tuvw", ga, ga) - 0.5 * np.einsum("tw,vu->tuvw", ga, ga))
    full = np.einsum("pq,rs->pqrs", g, g) - 0.5 * np.einsum("ps,rq->pqrs", g, g)
    full[np.ix_(act, act, act, act)] += cumulant
    return full


class ActiveSpaceHamiltonian:
    """Integrals of a doubly occupied core plus an active space, rebuilt from the molecule.

    Only kinetic energy and point-nucleus attraction enter the one-electron operator, so a
    state solved with anything else does not reproduce its energy through this object.
    """

    def __init__(self, mol: Any, mo_coeff: np.ndarray, n_core: int, n_act: int) -> None:
        from pyscf import ao2mo, scf

        _require_standard_operator(mol)
        coeff = np.asarray(mo_coeff, dtype=np.float64)
        if coeff.shape[1] < n_core + n_act:
            raise RdmCheckError("fewer MOs than the inactive plus active space")
        c_core = coeff[:, :n_core]
        c_act = coeff[:, n_core : n_core + n_act]
        hcore = mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
        d_core = 2.0 * c_core @ c_core.T
        if n_core > 0:
            vj, vk = scf.hf.get_jk(mol, d_core)
            f_core = hcore + vj - 0.5 * vk
            self.core_one_electron = float(np.einsum("ij,ji->", d_core, hcore))
            self.core_two_electron = 0.5 * float(np.einsum("ij,ji->", d_core, vj - 0.5 * vk))
        else:
            f_core = hcore
            self.core_one_electron = 0.0
            self.core_two_electron = 0.0
        self.nuclear_repulsion = float(mol.energy_nuc())
        self.h_act = c_act.T @ hcore @ c_act
        self.h_eff = c_act.T @ f_core @ c_act
        self.eri_act = ao2mo.restore(1, ao2mo.kernel(mol, c_act), n_act)
        self.n_core = int(n_core)
        self.n_act = int(n_act)

    def digest(self) -> str:
        """sha256 of the rebuilt active-space integrals and the constants of the energy."""
        import hashlib

        digest = hashlib.sha256()
        for arr in (self.h_act, self.h_eff, self.eri_act,
                    np.array([self.nuclear_repulsion, self.core_one_electron, self.core_two_electron])):
            digest.update(np.ascontiguousarray(np.asarray(arr, dtype="<f8")).tobytes())
        return digest.hexdigest()

    def terms(self, rdm1_act: np.ndarray, rdm2_act_chem: np.ndarray) -> Dict[str, float]:
        """Energy terms (hartree) of the state with these spin-summed active-space RDMs.

        ``one_electron`` is Tr[h D] over core and active electrons, ``two_electron`` the
        core-core, core-active and active-active electron repulsion, ``total`` their sum with
        ``nuclear_repulsion``, and ``core_energy`` the nuclear repulsion plus the energy of the
        inactive determinant (the constant QCMaquis adds to the active-space energy).
        """
        g1 = np.asarray(rdm1_act, dtype=np.float64)
        g2 = np.asarray(rdm2_act_chem, dtype=np.float64)
        e_act_one = float(np.einsum("tu,tu->", self.h_act, g1))
        e_act_core = float(np.einsum("tu,tu->", self.h_eff - self.h_act, g1))
        e_act_two = 0.5 * float(np.einsum("tuvw,tuvw->", self.eri_act, g2))
        one_electron = self.core_one_electron + e_act_one
        two_electron = self.core_two_electron + e_act_core + e_act_two
        return {
            "nuclear_repulsion": self.nuclear_repulsion,
            "one_electron": one_electron,
            "two_electron": two_electron,
            "total": self.nuclear_repulsion + one_electron + two_electron,
            "core_energy": self.nuclear_repulsion + self.core_one_electron + self.core_two_electron,
        }


def _require_standard_operator(mol: Any) -> None:
    """The contraction uses kinetic energy and point-nucleus attraction only."""
    from pyscf.gto.mole import NUC_MOD_OF, NUC_POINT

    if mol.has_ecp():
        raise RdmCheckError(
            "effective core potentials are not representable: the energy check cannot rebuild the "
            "one-electron operator, so the state is not exported"
        )
    if np.any(np.asarray(mol._atm)[:, NUC_MOD_OF] != NUC_POINT):
        raise RdmCheckError("only point nuclei are supported by the exported-state energy check")


def rdm_contraction_energy(
    mol: Any,
    mo_coeff: np.ndarray,
    n_core: int,
    n_act: int,
    rdm1_act: np.ndarray,
    rdm2_act_chem: np.ndarray,
) -> Dict[str, float]:
    """Energy terms of one state, rebuilding the integrals (see ActiveSpaceHamiltonian)."""
    return ActiveSpaceHamiltonian(mol, mo_coeff, n_core, n_act).terms(rdm1_act, rdm2_act_chem)


def check_rdm_energy(
    terms: Dict[str, float],
    dmrg_energy: Optional[float],
    *,
    tol: float = 1e-8,
    label: str = "state",
) -> float:
    """Require the RDM contraction ``terms['total']`` to equal the DMRG energy to ``tol``."""
    if dmrg_energy is None or not np.isfinite(dmrg_energy):
        raise RdmCheckError(
            "%s: the DMRG energy of this state is required to check the RDMs against it" % label
        )
    residual = float(terms["total"]) - float(dmrg_energy)
    if not abs(residual) <= tol:
        raise RdmCheckError(
            "%s: the RDMs contracted with the integrals give %.12f Ha but the DMRG energy is %.12f Ha "
            "(difference %+.3e, tolerance %.1e); the tensors, the orbitals and the energy do not belong "
            "to the same state, the integrals differ from the Hamiltonian that was solved, or the MPS "
            "is not converged enough for its energy to equal the expectation value of its own RDMs"
            % (label, terms["total"], float(dmrg_energy), residual, tol)
        )
    return residual
