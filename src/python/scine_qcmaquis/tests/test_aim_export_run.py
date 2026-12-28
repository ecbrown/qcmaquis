# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Bookkeeping of a QCMaquis run that the AIM export relies on: files per root, energies, guards."""

import numpy as np
import pytest

from scine_qcmaquis import QCMaquis
from scine_qcmaquis.aim_operator_guard import OperatorGuardError


def test_each_excited_root_gets_its_own_result_file(tmp_path):
    run = QCMaquis()
    run._parameters.set_result_path(str(tmp_path / "res.h5"))
    run._set_root_result_file(1)
    assert run._parameters.get_parameters_dict()["resultfile"] == str(tmp_path / "res.root1.h5")
    run._set_root_result_file(2)
    assert run._parameters.get_parameters_dict()["resultfile"] == str(tmp_path / "res.root2.h5")


def test_root_file_record_names_checkpoint_result_file_and_the_settings_that_decide_convergence(tmp_path):
    run = QCMaquis()
    run._parameters.set_result_path(str(tmp_path / "res.h5"))
    run._parameters.set("conv_thresh", 1e-9)
    record = run._root_file_record(0)
    assert record["root"] == 0
    assert record["resultfile"] == str(tmp_path / "res.h5")
    assert record["parameters"]["conv_thresh"] == 1e-9
    assert record["parameters"]["symmetry"] == "su2u1pg"


def test_a_run_after_a_multi_root_run_is_not_constrained_by_its_roots(tmp_path, monkeypatch):
    # H2 STO-3G at 0.7414 Angstrom; its two lowest singlets are -1.137026513 and -0.169688908 Eh.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fcidump").write_text(
        "&FCI NORB=2, NELEC=2, MS2=0,\n ORBSYM=1,1,\n ISYM=1,\n&END\n"
        " 0.674755926814 1 1 1 1\n 0.181257470000 2 1 2 1\n 0.663711401450 2 2 1 1\n"
        " 0.697393741675 2 2 2 2\n -1.252477495000 1 1 0 0\n -0.475934275000 2 2 0 0\n"
        " 0.713753990500 0 0 0 0\n")
    run = QCMaquis()
    run.set_parameter("nsweeps", 4)
    run.set_parameter("max_bond_dimension", 16)
    run._parameters.set_result_path(str(tmp_path / "res.h5"))
    run.set_fcidump(str(tmp_path / "fcidump"))
    singlets = [-1.137026513, -0.169688908]
    files = [str(tmp_path / "res.h5"), str(tmp_path / "res.root1.h5")]

    def energies():
        return [float(e.real) for e in np.atleast_1d(run.get_energy())]

    run.run(2, 2, 0, n_states=2)
    assert energies() == pytest.approx(singlets, abs=1e-8)
    run.run(2, 2, 0)  # gave the excited state as the ground state
    assert energies() == pytest.approx(singlets[:1], abs=1e-8)
    assert run._parameters.get_parameters_dict()["resultfile"] == files[0]
    run.run(2, 2, 0, n_states=2)  # ended the process
    assert energies() == pytest.approx(singlets, abs=1e-8)
    assert [r["resultfile"] for r in run._root_files] == files


def test_export_refuses_a_run_that_is_not_a_scalar_electronic_state(tmp_path):
    run = QCMaquis()
    run._parameters.set("MODEL", "fermi_hubbard")
    with pytest.raises(OperatorGuardError, match="Fermi-Hubbard"):
        run._aim_export_inputs(object(), object(), 0)
    run = QCMaquis()
    run._parameters.set("symmetry", "u1dg")
    with pytest.raises(OperatorGuardError, match="four-component"):
        run._aim_export_inputs(object(), object(), 0)
