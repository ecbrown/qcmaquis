import itertools

import numpy as np
import pytest

from scine_qcmaquis.parameters_wrapper import ParametersWrapper
from scine_qcmaquis.maquis_dmrg import unpack_1rdm_dense, unpack_2rdm_dense_chemist
from scine_qcmaquis.pyscf_interface.pyscf_interface import (
    PreBODMRGSAGASSCF,
    gas_rotation_pairs,
    prebo_species_rotation_pairs,
)


def test_gas_subspaces_1_to_8():
    for ngas in range(1, 9):
        pw = ParametersWrapper(set_defaults=False)
        spaces = [1] * ngas
        gmin = [0] * ngas
        gmax = [2] * ngas
        pw.set_gas_subspaces(spaces, gmin, gmax)
        assert pw.get("n_gas") == ngas
        assert pw.get("gas_spaces") == ",".join(["1"] * ngas)


def test_inter_gas_rotation_mask():
    # 1 core, 2 GAS subspaces of size 2 each, 1 virtual => 6 MOs
    pairs = gas_rotation_pairs(1, 6, [2, 2], inter_gas_rotations=True)
    # core-act (4) + core-vir (1) + act-vir (4) + inter-GAS (2*2=4) = 13
    assert len(pairs) == 13
    assert (1, 3) in pairs
    assert (1, 2) not in pairs


def test_sa_rdm_unpack_scalar_and_rel():
    dm1 = unpack_1rdm_dense(([[0, 0], [0, 1], [1, 1]], [1.5, 0.25, 0.5]), 2)
    assert np.allclose(dm1, [[1.5, 0.25], [0.25, 0.5]])

    # Four-component: two electrons in four spinors with the fixed antisymmetric pair amplitude c.
    # The chemist element (pq|rs) is <a+_p a+_r a_s a_q> = conj(c[p,r]) c[q,s]; give one
    # representative of each set of symmetry partners and require the whole tensor back.
    pairs = list(itertools.combinations(range(4), 2))
    c = np.zeros((4, 4), dtype=complex)
    for k, (p, r) in enumerate(pairs):
        c[p, r] = (1.0 + 0.3 * k) * np.exp(0.7j * (k + 1))
        c[r, p] = -c[p, r]
    c /= np.sqrt(np.sum(np.abs(c) ** 2) / 2.0)
    exact = np.einsum("pr,qs->pqrs", c.conj(), c)
    labels = [(p, q, r, s) for i, (p, r) in enumerate(pairs) for (q, s) in pairs[i:]]
    dm2_rel = unpack_2rdm_dense_chemist(
        (labels, [exact[label] for label in labels]), 4, is_relativistic=True
    )
    assert np.abs(exact.imag).max() > 0.1
    assert np.allclose(dm2_rel, exact, rtol=0.0, atol=1e-13)


def test_prebo_sa_gasscf_multicomponent_config_and_ea_2rdm():
    specs = [
        {"symbol": "e-", "n_particles": 2, "is_fermion": True, "n_inact": 0, "n_mo": 4,
         "gas_spaces": [2, 2], "gas_min": [1, 0], "gas_max": [2, 1]},
        {"symbol": "H+", "n_particles": 1, "is_fermion": True, "n_inact": 0, "n_mo": 3,
         "gas_spaces": [1, 2], "gas_min": [0, 0], "gas_max": [1, 1]},
        {"symbol": "D+", "n_particles": 1, "is_fermion": False, "n_inact": 0, "n_mo": 2,
         "gas_spaces": [1, 1], "gas_min": [0, 0], "gas_max": [1, 1]},
    ]
    pw = ParametersWrapper(set_defaults=False)
    driver = PreBODMRGSAGASSCF(specs, n_states=2, weights=[0.5, 0.5])
    driver.configure_parameters(pw)
    assert pw.get("PreBO_GAS_n_gas") == "2,2,2"
    assert pw.get("PreBO_SpeciesSymbols") == "e-,H+,D+"
    masks = prebo_species_rotation_pairs(specs, inter_gas_rotations=True)
    assert len(masks) == 3
    assert len(masks[0]) == 4
    ea0 = {1: np.ones((4, 4, 3, 3)), 2: np.full((4, 4, 2, 2), 2.0)}
    ea1 = {1: np.full((4, 4, 3, 3), 3.0), 2: np.full((4, 4, 2, 2), 4.0)}
    driver.accumulate_state_averaged_densities(
        [-1.5, -1.0],
        [[np.eye(4), np.eye(3), np.eye(2)], [np.eye(4), np.eye(3), np.eye(2)]],
        [[np.zeros((4, 4, 4, 4)), np.zeros((3, 3, 3, 3)), np.zeros((2, 2, 2, 2))]] * 2,
        root_ea_2rdm=[ea0, ea1],
    )
    assert np.isclose(driver.e_tot, -1.25)
    assert np.allclose(driver.sa_ea_2rdm[1], 2.0)
    assert np.allclose(driver.sa_ea_2rdm[2], 3.0)
