# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Export of a PySCF + QCMaquis state: what is verified, written and refused."""

import re

import h5py
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import fci, gto, mcscf, scf  # noqa: E402

from scine_qcmaquis.aim_h5_exporter import export_pyscf_dmrg_to_aimh5  # noqa: E402
from scine_qcmaquis.aim_rdm_checks import RdmCheckError  # noqa: E402
from scine_qcmaquis.aim_wfx_exporter import export_pyscf_dmrg_to_wfx  # noqa: E402


def _casci(atom, ncas, nelecas, nroots=1, spin=0, basis="sto-3g"):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol)).run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.fcisolver = fci.direct_spin1.FCI(mol)
    mc.fcisolver.conv_tol = 1e-13
    mc.fcisolver.nroots = nroots
    mc.kernel()
    return mol, mf, mc


def _state(atom="H 0 0 0; H 0 0 0.74", ncas=2, nelecas=2, **kw):
    mol, mf, mc = _casci(atom, ncas, nelecas, **kw)
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    return mol, mf, mc, dict(
        n_core=mc.ncore, n_act=ncas, rdm1_act=dm1, rdm2_act_chem=dm2, energy_hartree=float(mc.e_tot)
    )


def _wfx_terms(text):
    block = re.search(r"<AIM Native Energy Terms>\n(.*?)</AIM Native Energy Terms>", text, re.S)
    assert block is not None
    out = {}
    for line in block.group(1).splitlines():
        key, _, value = line.strip().partition(" ")
        out[key] = value
    return out


def test_export_writes_energy_terms_that_close_on_the_state_energy(tmp_path):
    mol, mf, mc, kw = _state("Li 0 0 0; H 0 0 1.6", 5, 2)
    wfx = export_pyscf_dmrg_to_wfx(tmp_path / "lih.wfx", mol, mf.mo_coeff, **kw)
    terms = _wfx_terms(wfx.read_text())
    assert terms["STATE"] == "QCMAQUIS_DMRG"
    assert terms["IDENTITY"] == "total = one_electron + nuclear_repulsion + two_electron"
    parts = {k: float(terms[k]) for k in ("one_electron", "nuclear_repulsion", "two_electron", "total")}
    assert abs(parts["one_electron"] + parts["nuclear_repulsion"] + parts["two_electron"] - parts["total"]) < 1e-12
    assert abs(parts["total"] - kw["energy_hartree"]) < 1e-9
    assert abs(parts["nuclear_repulsion"] - mol.energy_nuc()) < 1e-12

    h5 = export_pyscf_dmrg_to_aimh5(tmp_path / "lih.aimh5", mol, mf.mo_coeff, **kw)
    with h5py.File(h5, "r") as handle:
        group = handle["system/native_energy_terms"]
        names = [n.decode("ascii").rstrip("\x00 ") for n in group["names"][()]]
        values = dict(zip(names, group["values_hartree"][()]))
        assert group["state"][()].decode("ascii") == "QCMAQUIS_DMRG"
    for key, value in parts.items():
        assert abs(values[key] - value) < 1e-12


def test_multiplicity_and_spin_electrons_follow_the_state(tmp_path):
    mol, mf, mc, kw = _state("Li 0 0 0", 4, 1, spin=1)
    wfx = export_pyscf_dmrg_to_wfx(tmp_path / "li.wfx", mol, mf.mo_coeff, **kw).read_text()
    assert re.search(r"<Number of Alpha Electrons>\n 2\n", wfx)
    assert re.search(r"<Number of Beta Electrons>\n 1\n", wfx)
    assert re.search(r"<Electronic Spin Multiplicity>\n 2\n", wfx)


def test_state_identity_multiplicity_must_match_the_molecule(tmp_path):
    mol, mf, mc, kw = _state()
    identity = {"state_id": 0, "native_root": 1, "root_index_base": 1,
                "symmetry": "su2u1pg", "spin_sector": "S=0", "multiplicity": 3}
    with pytest.raises(RdmCheckError, match="multiplicity"):
        export_pyscf_dmrg_to_wfx(tmp_path / "x.wfx", mol, mf.mo_coeff, state_identity=identity, **kw)
    assert not (tmp_path / "x.wfx").exists()


def test_state_identity_energy_must_match_the_exported_energy(tmp_path):
    mol, mf, mc, kw = _state()
    identity = {"state_id": 0, "native_root": 1, "root_index_base": 1, "symmetry": "su2u1pg",
                "spin_sector": "S=0", "energy_hartree": kw["energy_hartree"] + 1e-3}
    with pytest.raises(RdmCheckError, match="state identity"):
        export_pyscf_dmrg_to_aimh5(tmp_path / "x.aimh5", mol, mf.mo_coeff, state_identity=identity, **kw)


@pytest.mark.parametrize("exporter", [export_pyscf_dmrg_to_wfx, export_pyscf_dmrg_to_aimh5])
def test_energy_that_is_not_the_states_is_refused(exporter, tmp_path):
    mol, mf, mc, kw = _state("Li 0 0 0; H 0 0 1.6", 5, 2)
    kw["energy_hartree"] += 1e-6
    with pytest.raises(RdmCheckError, match="DMRG energy"):
        exporter(tmp_path / "bad", mol, mf.mo_coeff, **kw)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("exporter", [export_pyscf_dmrg_to_wfx, export_pyscf_dmrg_to_aimh5])
def test_missing_energy_is_refused_when_a_pair_density_is_exported(exporter, tmp_path):
    mol, mf, mc, kw = _state()
    del kw["energy_hartree"]
    with pytest.raises(RdmCheckError, match="energy_hartree is required"):
        exporter(tmp_path / "bad", mol, mf.mo_coeff, **kw)


def test_tampered_tensor_and_wrong_active_electron_count_are_refused(tmp_path):
    mol, mf, mc, kw = _state("Li 0 0 0; H 0 0 1.6", 5, 2)
    broken = dict(kw)
    broken["rdm2_act_chem"] = kw["rdm2_act_chem"].copy()
    broken["rdm2_act_chem"][0, 1, 2, 3] += 1e-4
    with pytest.raises(RdmCheckError):
        export_pyscf_dmrg_to_wfx(tmp_path / "bad.wfx", mol, mf.mo_coeff, **broken)
    wrong_core = dict(kw, n_core=0, n_act=6)
    wrong_core["rdm1_act"] = np.pad(kw["rdm1_act"], ((0, 1), (0, 1)))
    wrong_core["rdm2_act_chem"] = np.pad(kw["rdm2_act_chem"], [(0, 1)] * 4)
    with pytest.raises(RdmCheckError):
        export_pyscf_dmrg_to_wfx(tmp_path / "bad2.wfx", mol, mf.mo_coeff, **wrong_core)


def test_orbitals_must_be_orthonormal(tmp_path):
    mol, mf, mc, kw = _state()
    skewed = mf.mo_coeff.copy()
    skewed[:, 0] *= 1.001
    with pytest.raises(RdmCheckError, match="orthonormal"):
        export_pyscf_dmrg_to_wfx(tmp_path / "bad.wfx", mol, skewed, **kw)


def _two_roots(nroots=2):
    mol, mf, mc = _casci("Li 0 0 0; H 0 0 1.6", 4, 2, nroots=nroots)
    states = []
    for k, (ci, energy) in enumerate(zip(mc.ci, mc.e_tot)):
        d1, d2 = mc.fcisolver.make_rdm12(ci, 4, 2)
        states.append({
            "rdm1_act": d1, "rdm2_act_chem": d2, "energy_hartree": float(energy),
            "identity": {"state_id": k, "native_root": k, "root_index_base": 0, "symmetry": "c1 irrep=0",
                         "spin_sector": "S=0", "solved": True, "converged": True},
        })
    return mol, mf, mc, states


def test_two_roots_are_catalogued_with_one_selected_and_the_ensemble_weights(tmp_path):
    mol, mf, mc, states = _two_roots()
    ensemble = {"id": 0, "label": "test average", "weights": [0.25, 0.75]}
    out = export_pyscf_dmrg_to_wfx(tmp_path / "sa.wfx", mol, mf.mo_coeff, n_core=1, n_act=4,
                                   states=states, selected_state=1, ensemble=ensemble)
    text = out.read_text()
    assert text.count("<AIM State Identity Record>") == 2
    assert re.findall(r"<AIM State Selected>\n (\d)", text) == ["0", "1"]
    assert re.findall(r"<AIM Ensemble Weight>\n (\S+)", text) == ["2.50000000000000000e-01", "7.50000000000000000e-01"]
    assert re.findall(r"<AIM Ensemble Member>\n (\d)", text) == ["1", "1"]
    assert re.findall(r"<AIM WFX State Ordinal>\n (\d)", text) == ["1", "1", "2", "2"]
    # the manifest describes the selected root only, and closes on that root's energy
    terms = _wfx_terms(text)
    assert terms["STATE"] == "QCMAQUIS_DMRG_ROOT_1"
    assert abs(float(terms["total"]) - states[1]["energy_hartree"]) < 1e-9
    assert abs(float(re.search(r"<Energy = T \+ Vne \+ Vee \+ Vnn>\n (\S+)", text).group(1))
               - states[1]["energy_hartree"]) < 1e-12
    # six coverage records per root; the pair density is active-space only with an inactive core
    assert text.count("<AIM RDM Coverage Record>") == 12
    assert text.count("<AIM RDM Coverage Status>\n ACTIVE_SPACE_ONLY") == 2
    assert text.count("<AIM RDM Coverage Status>\n AVAILABLE") == 2
    assert text.count("<AIM RDM Coverage Status>\n NOT_EXPORTED") == 4

    h5 = export_pyscf_dmrg_to_aimh5(tmp_path / "sa.aimh5", mol, mf.mo_coeff, n_core=1, n_act=4,
                                    states=states, selected_state=0, ensemble=ensemble)
    with h5py.File(h5, "r") as handle:
        assert int(handle["rdm/coverage"].attrs["record_count"]) == 12
        assert int(handle["rdm/state_catalog"].attrs["record_count"]) == 2
        first = handle["rdm/state_catalog/state_%020d" % 0]
        assert int(first["selected"][()]) == 1
        assert float(first["ensemble_weight"][()]) == 0.25


def test_zero_weight_root_stays_in_the_catalog(tmp_path):
    mol, mf, mc, states = _two_roots()
    ensemble = {"id": 3, "label": "ground only", "weights": [1.0, 0.0]}
    text = export_pyscf_dmrg_to_wfx(tmp_path / "w.wfx", mol, mf.mo_coeff, n_core=1, n_act=4, states=states,
                                    selected_state=0, ensemble=ensemble).read_text()
    assert re.findall(r"<AIM Ensemble Weight>\n (\S+)", text) == ["1.00000000000000000e+00", "0.00000000000000000e+00"]


def test_several_states_need_a_selection_and_identities_and_their_own_energies(tmp_path):
    mol, mf, mc, states = _two_roots()
    kw = dict(n_core=1, n_act=4)
    with pytest.raises(ValueError, match="selected_state"):
        export_pyscf_dmrg_to_wfx(tmp_path / "a.wfx", mol, mf.mo_coeff, states=states, **kw)
    bare = [{k: v for k, v in s.items() if k != "identity"} for s in states]
    with pytest.raises(ValueError, match="identity"):
        export_pyscf_dmrg_to_wfx(tmp_path / "b.wfx", mol, mf.mo_coeff, states=bare, selected_state=0, **kw)
    swapped = [dict(states[0], energy_hartree=states[1]["energy_hartree"]), states[1]]
    with pytest.raises(RdmCheckError, match="state 1"):
        export_pyscf_dmrg_to_wfx(tmp_path / "c.wfx", mol, mf.mo_coeff, states=swapped, selected_state=0, **kw)
    no_energy = [{k: v for k, v in states[0].items() if k != "energy_hartree"}, states[1]]
    with pytest.raises(RdmCheckError, match="energy_hartree is required"):
        export_pyscf_dmrg_to_wfx(tmp_path / "d.wfx", mol, mf.mo_coeff, states=no_energy, selected_state=0, **kw)
    with pytest.raises(ValueError, match="not both"):
        export_pyscf_dmrg_to_wfx(tmp_path / "e.wfx", mol, mf.mo_coeff, states=states, selected_state=0,
                                 rdm1_act=states[0]["rdm1_act"], **kw)
    assert not list(tmp_path.glob("*.wfx"))


def test_inactive_core_gives_a_loadable_active_basis_map(tmp_path):
    mol, mf, mc, kw = _state("Li 0 0 0; H 0 0 1.6", 5, 2)
    ident = {"state_id": 0, "native_root": 0, "root_index_base": 0, "symmetry": "c1 irrep=0", "spin_sector": "S=0"}
    text = export_pyscf_dmrg_to_wfx(tmp_path / "m.wfx", mol, mf.mo_coeff, state_identity=ident, **kw).read_text()
    block = re.search(r"<AIM RDM Basis ID>\n active_mo_basis_0\n</AIM RDM Basis ID>.*?"
                      r"<AIM RDM Parent Function Count>\n (\d+)\n.*?<AIM RDM Function Count>\n (\d+)\n.*?"
                      r"<AIM RDM Coefficients Real>\n(.*?)\n</AIM RDM Coefficients Real>.*?"
                      r"<AIM Active-to-Parent Map>\n (.*?)\n</AIM Active-to-Parent Map>", text, re.S)
    assert block is not None
    n_parent, n_child = int(block.group(1)), int(block.group(2))
    values = np.array(block.group(3).split(), dtype=float)
    assert (n_parent, n_child) == (6, 5) and values.size == n_parent * n_child
    selection = values.reshape(n_parent, n_child)
    assert block.group(4).split() == ["1", "2", "3", "4", "5"]
    assert np.array_equal(selection, np.eye(6)[:, 1:])


def test_reconstructed_pair_density_becomes_the_full_rank_two_record(tmp_path):
    mol, mf, mc, kw = _state("Li 0 0 0; H 0 0 1.6", 5, 2)
    ident = {"state_id": 0, "native_root": 0, "root_index_base": 0, "symmetry": "c1 irrep=0", "spin_sector": "S=0"}
    plain = export_pyscf_dmrg_to_wfx(tmp_path / "a.wfx", mol, mf.mo_coeff, state_identity=ident, **kw).read_text()
    rebuilt = export_pyscf_dmrg_to_wfx(tmp_path / "b.wfx", mol, mf.mo_coeff, state_identity=ident,
                                       reconstruct_full_pair=True, **kw).read_text()
    assert plain.count("<AIM RDM Basis Scope>\n active_space") == 1
    assert "<AIM RDM Coverage Status>\n ACTIVE_SPACE_ONLY" in plain
    assert rebuilt.count("<AIM RDM Basis Scope>\n full") == 2
    assert "ACTIVE_SPACE_ONLY" not in rebuilt and "active_mo_basis_0" not in rebuilt
    assert "closed determinant" in rebuilt
    assert "<Active 2-RDMs>" in rebuilt  # the block the loader reads is still written
    # a tampered energy is caught by the full-space contraction as well
    bad = dict(kw, energy_hartree=kw["energy_hartree"] + 1e-6)
    with pytest.raises(RdmCheckError):
        export_pyscf_dmrg_to_wfx(tmp_path / "c.wfx", mol, mf.mo_coeff, state_identity=ident,
                                 reconstruct_full_pair=True, **bad)


def test_a_root_outside_the_ensemble_stays_in_the_catalog_without_id_or_weight(tmp_path):
    mol, mf, mc, states = _two_roots()
    ensemble = {"id": 2, "label": "ground state only", "weights": [1.0, None]}
    text = export_pyscf_dmrg_to_wfx(tmp_path / "m.wfx", mol, mf.mo_coeff, n_core=1, n_act=4, states=states,
                                    selected_state=1, ensemble=ensemble).read_text()
    assert re.findall(r"<AIM Ensemble Member>\n (\d)", text) == ["1", "0"]
    assert re.findall(r"<AIM Ensemble ID>\n (\d+)", text) == ["2"]
    assert re.findall(r"<AIM Ensemble Weight>\n (\S+)", text) == ["1.00000000000000000e+00"]
    assert re.findall(r"<AIM Has Ensemble ID>\n (\d)", text) == ["1", "0"]
    assert text.count("<AIM State Identity Record>") == 2


def test_export_writes_the_virial_ratio_of_the_selected_state(tmp_path):
    mol, mf, mc, kw = _state("Li 0 0 0; H 0 0 1.6", 5, 2)  # one closed core orbital
    assert kw["n_core"] == 1
    # T from PySCF's own AO density of the CASCI state, not from the exported RDM
    kinetic = float(np.einsum("ij,ji->", mc.make_rdm1(), mol.intor_symmetric("int1e_kin")))
    reference = -(float(mc.e_tot) - kinetic) / kinetic
    assert 1.9 < reference < 2.1
    text = export_pyscf_dmrg_to_wfx(tmp_path / "lih.wfx", mol, mf.mo_coeff, **kw).read_text()
    written = float(re.search(r"<Virial Ratio \(-V/T\)>\n (\S+)", text).group(1))
    assert written == pytest.approx(reference, abs=1e-10)
    h5 = export_pyscf_dmrg_to_aimh5(tmp_path / "lih.aimh5", mol, mf.mo_coeff, **kw)
    with h5py.File(h5, "r") as handle:
        assert float(handle["system/virial_ratio"][()]) == pytest.approx(reference, abs=1e-10)
