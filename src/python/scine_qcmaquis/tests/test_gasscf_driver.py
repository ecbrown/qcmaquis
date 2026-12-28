import inspect
import itertools
import os
import subprocess
import sys
import typing

import numpy as np
import pytest

pytest.importorskip("pyscf")

from scine_qcmaquis.aim_wfx_exporter import write_aim_wfx_1c, write_aim_wfx_4c
from scine_qcmaquis.parameters_wrapper import GASRestrictionError, ParametersWrapper
from scine_qcmaquis.maquis_dmrg import unpack_1rdm_dense, unpack_2rdm_dense_chemist
from scine_qcmaquis.pyscf_interface.pyscf_interface import (
    DMRGSAGASSCF,
    DMRGSAGASSCFRefusedError,
    PreBODMRGSAGASSCF,
    gas_rotation_pairs,
    prebo_species_rotation_pairs,
)


def test_gas_one_subspace_is_set_and_more_are_refused():
    pw = ParametersWrapper(set_defaults=False)
    pw.set_gas_subspaces([4], [0], [4])
    assert (pw.get("n_gas"), pw.get("gas_spaces")) == (1, "4")
    for ngas in range(2, 9):
        pw = ParametersWrapper(set_defaults=False)
        with pytest.raises(GASRestrictionError, match="GAS occupation restrictions are refused"):
            pw.set_gas_subspaces([1] * ngas, [0] * ngas, [2] * ngas)
        assert "n_gas" not in pw.get_parameters_dict()
    with pytest.raises(GASRestrictionError):
        DMRGSAGASSCF(None, [2, 2], [3, 0], [4, 4], 4)


def test_a_restricted_run_does_not_return_the_unrestricted_energy(tmp_path):
    # H2 STO-3G, one orbital per GAS subspace, both electrons kept in the first: asked for one determinant,
    # the sweeps gave the full CI energy, -1.137026513 Eh.  The parameters are set here past the setter, as
    # a checkpoint or a parameter file would, so the calculation itself has to refuse.
    (tmp_path / "fcidump").write_text(
        "&FCI NORB=2, NELEC=2, MS2=0,\n ORBSYM=1,1,\n ISYM=1,\n&END\n"
        " 0.674755926814 1 1 1 1\n 0.181257470000 2 1 2 1\n 0.663711401450 2 2 1 1\n"
        " 0.697393741675 2 2 2 2\n -1.252477495000 1 1 0 0\n -0.475934275000 2 2 0 0\n"
        " 0.713753990500 0 0 0 0\n")
    script = """
from scine_qcmaquis import QCMaquis
run = QCMaquis()
for key, value in (("nsweeps", 4), ("max_bond_dimension", 16), ("n_gas", 2), ("gas_spaces", "1,1"),
                   ("gas_min", "2,0"), ("gas_max", "2,2")):
    run.set_parameter(key, value)
run.set_fcidump("fcidump")
run.run(2, 2, 0)
print("ENERGY", run.get_energy())
"""
    child = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), check=False)
    assert "ENERGY" not in child.stdout, child.stdout[-2000:]
    assert child.returncode != 0 and "GAS occupation restrictions are refused" in child.stdout + child.stderr, (
        child.returncode, child.stdout[-2000:], child.stderr[-2000:])


def test_sa_gasscf_driver_is_refused():
    driver = DMRGSAGASSCF(None, [4], [0], [4], 4)
    with pytest.raises(DMRGSAGASSCFRefusedError, match="do not use.*mcscf.CASSCF"):
        driver.kernel()


def test_prebo_orbital_step_follows_its_documented_gradient():
    # A one-particle energy, E(C) = (C^T h C)_00, and g[p, q] = dE/dx for C exp(x (|p><q| - |q><p|)): a small
    # negative step_scale must lower it by the first-order amount, step_scale * sum of the squared gradients.
    from scipy.linalg import expm

    h = np.array([[-1.0, 0.1, 0.4], [0.1, -0.5, 0.2], [0.4, 0.2, 0.3]])
    driver = PreBODMRGSAGASSCF([{"symbol": "H+", "n_particles": 1, "n_inact": 0, "n_mo": 3, "gas_spaces": [1],
                                 "gas_min": [1], "gas_max": [1]}])

    def energy(c):
        return float(c[:, 0] @ h @ c[:, 0])

    start = driver.species_coeffs[0].copy()
    gradient = np.zeros((3, 3))
    for p, q in driver.non_redundant_rotations()[0]:
        generator = np.zeros((3, 3))
        generator[p, q], generator[q, p] = 1.0, -1.0
        gradient[p, q] = (energy(start @ expm(1e-5 * generator)) - energy(start @ expm(-1e-5 * generator))) / 2e-5
    stepped = driver.apply_species_orbital_gradients([gradient], step_scale=-0.01)[0]
    change = energy(stepped) - energy(start)
    assert change == pytest.approx(-0.01 * float(np.sum(gradient**2)), rel=0.05) and change < -1e-4


def test_interface_annotations_resolve():
    # Python before 3.14 evaluates annotations when the module is imported: a missing name then breaks
    # the whole PySCF interface.  Resolve them all, so that newer Pythons show the same error.
    interface = sys.modules[DMRGSAGASSCF.__module__]
    functions = [f for _, f in inspect.getmembers(interface, inspect.isfunction)]
    for _, cls in inspect.getmembers(interface, inspect.isclass):
        if cls.__module__ == interface.__name__:
            functions += [f for _, f in inspect.getmembers(cls, inspect.isfunction)]
    assert len(functions) > 20
    for function in functions:
        typing.get_type_hints(function)


def test_exporters_refuse_gas_labels(tmp_path):
    out, empty = tmp_path / "gas.wfx", np.zeros((0, 3))
    geometry = dict(atomic_numbers=[], nuclear_charges=[], coords_bohr=empty, n_electrons=0.0, gas_spec_text="2 2")
    with pytest.raises(GASRestrictionError, match="GAS labels are refused"):
        write_aim_wfx_1c(out, prim_center_0based=[], prim_lxyz=empty, prim_exponents=[], mo_occ=[],
                         mo_coeffs_re=empty, **geometry)
    with pytest.raises(GASRestrictionError, match="GAS labels are refused"):
        write_aim_wfx_4c(out, large_center_0based=[], large_lxyz=empty, large_exponents=[],
                         large_alpha_beta_re_im=empty, **geometry)
    assert not out.exists()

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
    driver = PreBODMRGSAGASSCF(specs, n_states=2, weights=[0.5, 0.5])
    with pytest.raises(GASRestrictionError, match="GAS occupation restrictions are refused"):
        driver.configure_parameters(ParametersWrapper(set_defaults=False))
    pw = ParametersWrapper(set_defaults=False)
    single = [dict(spec, gas_spaces=[spec["n_mo"]], gas_min=[spec["n_particles"]], gas_max=[spec["n_particles"]])
              for spec in specs]
    PreBODMRGSAGASSCF(single, n_states=2, weights=[0.5, 0.5]).configure_parameters(pw)
    assert pw.get("PreBO_GAS_n_gas") == "1,1,1"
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
