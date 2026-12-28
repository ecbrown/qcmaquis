# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Checks applied to RDMs before export: identities and energy against the integrals."""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import fci, gto, mcscf, scf  # noqa: E402

from scine_qcmaquis.aim_rdm_checks import (  # noqa: E402
    RdmCheckError,
    check_rdm_energy,
    rdm_contraction_energy,
    reconstruct_full_pair_density,
    validate_active_rdms,
)
from scine_qcmaquis.maquis_dmrg import unpack_2rdm_dense_chemist  # noqa: E402
from scine_qcmaquis.tests.test_aim_rdm_unpack import measured_2rdm_tuples  # noqa: E402


def _lih_casci(ncas=6, nelecas=4):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.fcisolver = fci.direct_spin1.FCI(mol)
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    return mol, mf, mc, dm1, dm2


def test_identities_hold_for_exact_rdms():
    _, _, _, dm1, dm2 = _lih_casci()
    residuals = validate_active_rdms(dm1, dm2, 4)
    assert max(residuals.values()) < 1e-10


def test_identities_refuse_a_wrong_electron_count_and_a_tampered_tensor():
    _, _, _, dm1, dm2 = _lih_casci()
    with pytest.raises(RdmCheckError):
        validate_active_rdms(dm1, dm2, 5)
    broken = dm2.copy()
    broken[0, 1, 2, 3] += 1e-3
    with pytest.raises(RdmCheckError):
        validate_active_rdms(dm1, broken, 4)


@pytest.mark.parametrize("n_core,n_act,n_elec_act", [(0, 6, 4), (1, 5, 2), (1, 3, 2)])
def test_contraction_energy_reproduces_casci(n_core, n_act, n_elec_act):
    mol, mf, mc, dm1, dm2 = _lih_casci(n_act, n_elec_act)
    assert mc.ncore == n_core
    terms = rdm_contraction_energy(mol, mf.mo_coeff, n_core, n_act, dm1, dm2)
    assert abs(terms["total"] - mc.e_tot) < 1e-9
    split = terms["nuclear_repulsion"] + terms["one_electron"] + terms["two_electron"]
    assert abs(split - mc.e_tot) < 1e-9


def test_energy_check_detects_the_extra_image_unpacker_defect():
    """Tensors an unpacker with extra images would give pass the trace but not the energy."""
    mol, mf, mc, dm1, dm2 = _lih_casci()
    indices, values = measured_2rdm_tuples(dm2)
    norb = dm1.shape[0]
    wrong = np.zeros((norb,) * 4)
    for (p, q, r, s), v in zip(indices, values):
        for a, b, c, d in ((p, s, q, r), (q, r, p, s), (s, p, r, q), (r, q, s, p),
                           (p, r, q, s), (q, s, p, r), (r, p, s, q), (s, q, r, p)):
            wrong[a, b, c, d] = v
    terms = rdm_contraction_energy(mol, mf.mo_coeff, 0, norb, dm1, wrong)
    with pytest.raises(RdmCheckError):
        check_rdm_energy(terms, mc.e_tot)
    right = unpack_2rdm_dense_chemist((indices, values), norb)
    terms = rdm_contraction_energy(mol, mf.mo_coeff, 0, norb, dm1, right)
    assert abs(check_rdm_energy(terms, mc.e_tot)) < 1e-9


def test_energy_check_needs_the_energy_and_refuses_a_mismatch():
    mol, mf, mc, dm1, dm2 = _lih_casci()
    terms = rdm_contraction_energy(mol, mf.mo_coeff, 0, 6, dm1, dm2)
    with pytest.raises(RdmCheckError):
        check_rdm_energy(terms, None)
    with pytest.raises(RdmCheckError):
        check_rdm_energy(terms, mc.e_tot + 1e-6)
    assert abs(check_rdm_energy(terms, mc.e_tot + 1e-9, tol=1e-8)) < 2e-9


def test_energy_check_refuses_an_effective_core_potential():
    mol = gto.M(atom="Na 0 0 0; H 0 0 2.0", basis={"Na": "lanl2dz", "H": "sto-3g"}, ecp={"Na": "lanl2dz"}, verbose=0)
    with pytest.raises(RdmCheckError):
        rdm_contraction_energy(mol, np.eye(mol.nao), 0, 2, np.eye(2), np.zeros((2, 2, 2, 2)))


@pytest.mark.parametrize("n_act,n_elec_act", [(5, 2), (3, 2)])
def test_closed_inactive_determinant_reconstruction_is_exact(n_act, n_elec_act):
    """The pair density over core and active MOs reproduces trace, contraction and the CASCI energy."""
    mol, mf, mc, dm1, dm2 = _lih_casci(n_act, n_elec_act)
    n_core = mc.ncore
    n_exported = n_core + n_act
    gamma = np.zeros((n_exported, n_exported))
    gamma[np.arange(n_core), np.arange(n_core)] = 2.0
    gamma[n_core:, n_core:] = dm1
    full = reconstruct_full_pair_density(gamma, dm2, list(range(n_core, n_exported)))
    assert max(validate_active_rdms(gamma, full, 4).values()) < 1e-10
    terms = rdm_contraction_energy(mol, mf.mo_coeff, 0, n_exported, gamma, full)
    assert abs(terms["total"] - mc.e_tot) < 1e-9
    # without an inactive core the tensor is the active one
    again = reconstruct_full_pair_density(dm1, dm2, list(range(dm1.shape[0])))
    assert np.max(np.abs(again - dm2)) < 1e-12
