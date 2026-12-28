# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""A real DMRG run exported through QCMaquis.export_aim_wfx / export_aim_h5."""

import json
import re

import h5py
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import fci, gto, mcscf, scf  # noqa: E402

from scine_qcmaquis import DMRGSolver  # noqa: E402


def _dmrg_casci(tmp_path, monkeypatch, atom, ncas, nelecas, n_states=None):
    monkeypatch.chdir(tmp_path)
    mol = gto.M(atom=atom, basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    solver = DMRGSolver(mol, verbose=0)
    solver.parameters.set("max_bond_dimension", 32)
    solver.parameters.set("nsweeps", 12)
    solver.parameters.set("conv_thresh", 1e-12)
    if n_states:
        solver.n_states = n_states
        solver.weights = [1.0 / n_states] * n_states
    casci = mcscf.CASCI(mf, ncas, nelecas)
    casci.fcisolver = solver
    casci.kernel()
    return mol, mf, casci, solver


def _terms(text):
    block = re.search(r"<AIM Native Energy Terms>\n(.*?)</AIM Native Energy Terms>", text, re.S).group(1)
    return dict(line.strip().partition(" ")[::2] for line in block.splitlines())


def test_ground_state_export_carries_manifest_catalog_coverage_and_run_evidence(tmp_path, monkeypatch):
    mol, mf, casci, solver = _dmrg_casci(tmp_path, monkeypatch, "Li 0 0 0; H 0 0 1.6", 6, (2, 2))
    ref = mcscf.CASCI(mf, 6, (2, 2))
    ref.fcisolver = fci.direct_spin0.FCI(mol)
    e_ref = float(ref.kernel()[0])
    assert abs(float(casci.e_tot) - e_ref) < 1e-8

    out = tmp_path / "lih"
    wfx = solver.dmrg.export_aim_wfx(str(out) + ".wfx", mol, mf.mo_coeff, n_core=0, mf=mf, model="DMRG-CASCI")
    h5 = solver.dmrg.export_aim_h5(str(out) + ".aimh5", mol, mf.mo_coeff, n_core=0, mf=mf, model="DMRG-CASCI")
    text = wfx.read_text()
    terms = _terms(text)
    assert abs(float(terms["total"]) - float(casci.e_tot)) < 1e-8
    assert terms["STATE"] == "QCMAQUIS_DMRG_ROOT_0"
    assert "<Model>\n DMRG-CASCI\n" in text
    assert re.findall(r"<AIM State Solved>\n (\d)", text) == ["1"]
    assert re.findall(r"<AIM State Converged>\n (\d)", text) == ["1"]
    assert re.findall(r"<AIM State Selected>\n (\d)", text) == ["1"]
    assert re.findall(r"<AIM State Multiplicity>\n (\d+)", text) == ["1"]
    assert text.count("<AIM RDM Coverage Record>") == 6
    assert "ACTIVE_SPACE_ONLY" not in text  # complete active space

    evidence = json.loads(re.search(r"<QCMaquis Export Evidence>\n (.*)\n</QCMaquis Export Evidence>", text).group(1))
    run = evidence["states"][0]["run"]
    assert run["dmrg"]["available"] and run["dmrg"]["converged"] is True
    assert run["dmrg"]["conv_thresh"] == pytest.approx(1e-12)
    assert run["dmrg"]["final_energy_change_hartree"] < 1e-12
    assert run["dmrg"]["bond_dimension_max"] >= 1
    assert run["dmrg"]["truncated_weight_final_sweep_max"] is not None
    assert run["digests"]["resultfile"]["sha256"] and run["digests"]["chkpfile"]["sha256"]
    assert abs(evidence["states"][0]["energy_residual"]) < 1e-8
    assert {"schema", "operator", "mo_coeff_sha256", "rebuilt_integrals_sha256", "states"} <= set(evidence)
    with h5py.File(h5, "r") as handle:
        assert json.loads(handle["metadata/qcmaquis_export_evidence"][()].decode("ascii"))["states"][0]["run"]["dmrg"]["converged"]
        assert int(handle["rdm/coverage"].attrs["record_count"]) == 6


def test_excited_roots_each_export_with_their_own_energy_and_selection(tmp_path, monkeypatch):
    mol, mf, casci, solver = _dmrg_casci(tmp_path, monkeypatch, "H 0 0 -0.3707; H 0 0 0.3707", 2, (1, 1), n_states=2)
    energies = [float(np.real(e)) for e in solver.dmrg._energy]
    assert energies[1] > energies[0]
    ref = mcscf.CASCI(mf, 2, (1, 1))
    ref.fcisolver = fci.direct_spin0.FCI(mol)
    ref.fcisolver.nroots = 2
    e_ref = [float(e) for e in ref.kernel()[0]]
    assert np.allclose(energies, e_ref, rtol=0.0, atol=1e-8)
    assert abs(float(casci.e_tot) - np.mean(e_ref)) < 1e-8  # the state average, not a share of one root
    texts = []
    for k in (0, 1):
        path = solver.dmrg.export_aim_wfx(str(tmp_path / ("root%d.wfx" % k)), mol, mf.mo_coeff, n_core=0, mf=mf,
                                          selected_root=k)
        texts.append(path.read_text())
    for k, text in enumerate(texts):
        assert text.count("<AIM State Identity Record>") == 2
        assert re.findall(r"<AIM State Selected>\n (\d)", text) == ["1" if j == k else "0" for j in (0, 1)]
        assert re.findall(r"<AIM Native Root>\n (\d)", text) == ["0", "1"]
        assert re.findall(r"<AIM Ensemble Weight>\n (\S+)", text) == ["5.00000000000000000e-01"] * 2
        assert abs(float(_terms(text)["total"]) - energies[k]) < 1e-8
        assert "<Energy = T + Vne + Vee + Vnn>\n %.16e\n" % energies[k] in text
    with pytest.raises(ValueError, match="selected_root"):
        solver.dmrg.export_aim_wfx(str(tmp_path / "none.wfx"), mol, mf.mo_coeff, n_core=0, mf=mf)
