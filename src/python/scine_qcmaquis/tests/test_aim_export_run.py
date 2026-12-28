# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Bookkeeping of a QCMaquis run that the AIM export relies on: files per root, energies, guards."""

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


def test_export_refuses_a_run_that_is_not_a_scalar_electronic_state(tmp_path):
    run = QCMaquis()
    run._parameters.set("MODEL", "fermi_hubbard")
    with pytest.raises(OperatorGuardError, match="Fermi-Hubbard"):
        run._aim_export_inputs(object(), object(), 0)
    run = QCMaquis()
    run._parameters.set("symmetry", "u1dg")
    with pytest.raises(OperatorGuardError, match="four-component"):
        run._aim_export_inputs(object(), object(), 0)
