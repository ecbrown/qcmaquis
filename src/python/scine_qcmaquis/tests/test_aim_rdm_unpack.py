# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Unpacking of QCMaquis RDM tuples into dense tensors, against exact references.

QCMaquis measures one representative of each group of four equal elements of the
spin-summed 2-RDM, <p+ q+ r s> = <q+ p+ s r> = <r+ s+ p q> = <s+ r+ q p>
(iterate_rdm_indices<F, 2>, bra == ket). The dense unpacker has to rebuild the full
tensor from those representatives. These tests generate the representatives from
exact reduced density matrices (analytic closed-shell determinants and PySCF full
CI) and require the rebuilt tensor to be the exact one: for a closed-shell state of
four or more electrons the trace and the one-index contraction do not detect a wrong
extra image, only the element-wise comparison does.
"""

import itertools

import numpy as np
import pytest

from scine_qcmaquis.maquis_dmrg import unpack_1rdm_dense, unpack_2rdm_dense_chemist

pyscf = pytest.importorskip("pyscf")
from pyscf import ao2mo, fci, gto, scf  # noqa: E402


def measured_2rdm_tuples(dm2):
    """Representatives QCMaquis measures, taken from a PySCF-convention 2-RDM.

    dm2[p,q,r,s] = <p+ r+ s q> (summed over spins); QCMaquis tuple (a,b,c,d)
    is <a+ b+ c d>, so tuple[a,b,c,d] = dm2[a,d,b,c]. Elements are listed with the
    loop and the exclusion rule of iterate_rdm_indices<F, 2>.
    """
    norb = dm2.shape[0]
    tuples = dm2.transpose(0, 2, 3, 1)
    assert np.allclose(tuples, tuples.transpose(1, 0, 3, 2), atol=1e-10)
    assert np.allclose(tuples, tuples.transpose(2, 3, 0, 1), atol=1e-10)
    assert np.allclose(tuples, tuples.transpose(3, 2, 1, 0), atol=1e-10)
    indices, values = [], []
    for p1 in range(norb):
        for p2 in range(p1, norb):
            for p3 in range(p1, norb):
                for p4 in range(p1, norb):
                    if (
                        (p1 == p2 and p3 > p4)
                        or (p1 == p3 and p2 > p4)
                        or (p1 == p4 and p2 > p3)
                    ):
                        continue
                    indices.append([p1, p2, p3, p4])
                    values.append(float(tuples[p1, p2, p3, p4]))
    return indices, values


def measured_1rdm_tuples(dm1):
    norb = dm1.shape[0]
    indices = [[p, q] for p in range(norb) for q in range(p, norb)]
    return indices, [float(dm1[p, q]) for p, q in indices]


def closed_shell_rdms(n_electrons, norb):
    """Exact RDMs of one closed-shell determinant, PySCF convention."""
    n_occ = n_electrons // 2
    dm1 = np.zeros((norb, norb))
    dm1[np.arange(n_occ), np.arange(n_occ)] = 2.0
    dm2 = np.einsum("pq,rs->pqrs", dm1, dm1) - 0.5 * np.einsum("ps,rq->pqrs", dm1, dm1)
    return dm1, dm2


def fci_rdms(atom, basis, nelec, spin=0, charge=0):
    mol = gto.M(atom=atom, basis=basis, spin=spin, charge=charge, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol)).run()
    coeff = mf.mo_coeff
    norb = coeff.shape[1]
    h1 = coeff.T @ mf.get_hcore() @ coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, coeff), norb)
    na = (nelec + spin) // 2
    nb = (nelec - spin) // 2
    energy, ci = fci.direct_spin1.kernel(h1, eri, norb, (na, nb))
    dm1, dm2 = fci.direct_spin1.make_rdm12(ci, norb, (na, nb))
    return dm1, dm2


def test_unpack_1rdm_symmetric_fill():
    dm1, _ = closed_shell_rdms(4, 4)
    dm1[0, 1] = dm1[1, 0] = 0.125
    indices, values = measured_1rdm_tuples(dm1)
    assert np.array_equal(unpack_1rdm_dense((indices, values), 4), dm1)


@pytest.mark.parametrize("n_electrons,norb", [(2, 3), (4, 4), (4, 6), (6, 4), (6, 7), (8, 6)])
def test_unpack_2rdm_closed_shell_determinant_is_exact(n_electrons, norb):
    dm1, dm2 = closed_shell_rdms(n_electrons, norb)
    unpacked = unpack_2rdm_dense_chemist(measured_2rdm_tuples(dm2), norb)
    assert np.max(np.abs(unpacked - dm2)) < 1e-12
    assert np.isclose(np.einsum("pprr->", unpacked), n_electrons * (n_electrons - 1))
    assert np.allclose(np.einsum("uvxx->uv", unpacked), (n_electrons - 1) * dm1)


@pytest.mark.parametrize(
    "atom,basis,nelec,spin",
    [
        ("H 0 0 0; H 0 0 0.74", "sto-3g", 2, 0),
        ("Li 0 0 0; H 0 0 1.6", "sto-3g", 4, 0),
        ("B 0 0 0; H 0 0 1.23", "sto-3g", 6, 0),
        ("Li 0 0 0", "sto-3g", 3, 1),
        ("H 0 0 0; H 0 0 1.0; H 0 0 2.0; H 0 0 3.0", "sto-3g", 4, 0),
    ],
)
def test_unpack_2rdm_correlated_states_against_pyscf_full_ci(atom, basis, nelec, spin):
    dm1, dm2 = fci_rdms(atom, basis, nelec, spin=spin)
    norb = dm1.shape[0]
    unpacked = unpack_2rdm_dense_chemist(measured_2rdm_tuples(dm2), norb)
    assert np.max(np.abs(unpacked - dm2)) < 1e-10
    assert np.isclose(np.einsum("pprr->", unpacked), nelec * (nelec - 1), atol=1e-10)
    assert np.allclose(np.einsum("uvxx->uv", unpacked), (nelec - 1) * dm1, atol=1e-10)


def test_extra_swap_images_would_be_wrong_for_four_electrons():
    """The pair-swapped images that an earlier unpacker added differ from the exact tensor."""
    dm1, dm2 = fci_rdms("Li 0 0 0; H 0 0 1.6", "sto-3g", 4)
    norb = dm1.shape[0]
    indices, values = measured_2rdm_tuples(dm2)
    over = np.zeros((norb,) * 4)
    for (p, q, r, s), v in zip(indices, values):
        for a, b, c, d in ((p, s, q, r), (q, r, p, s), (s, p, r, q), (r, q, s, p),
                           (p, r, q, s), (q, s, p, r), (r, p, s, q), (s, q, r, p)):
            over[a, b, c, d] = v
    assert np.max(np.abs(over - dm2)) > 1e-3


def test_unpack_matches_the_pyscf_interface_reader():
    """unpack_2rdm_dense_chemist and DMRGSolver._get_rdm2 read the same tuples alike."""
    from scine_qcmaquis.pyscf_interface.pyscf_interface import DMRGSolver

    dm1, dm2 = fci_rdms("Li 0 0 0; H 0 0 1.6", "sto-3g", 4)
    norb = dm1.shape[0]
    tuples = measured_2rdm_tuples(dm2)

    class FakeDmrg:
        def get_two_rdm(self):
            return tuples

    solver = object.__new__(DMRGSolver)
    solver.dmrg = FakeDmrg()
    solver.verbose = 0
    via_solver = solver._get_rdm2(norb)
    via_unpack = unpack_2rdm_dense_chemist(tuples, norb)
    assert np.max(np.abs(via_solver - via_unpack)) < 1e-14
    assert np.max(np.abs(via_unpack - dm2)) < 1e-10

