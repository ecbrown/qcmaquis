# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Routes that wrote placeholder molecules, or guessed what a run does not know, are refused."""

import numpy as np
import pytest

from scine_qcmaquis import QCMaquis, aim_h5_exporter, aim_wfx_exporter
from scine_qcmaquis.aim_wfx_exporter import (
    export_prebo_sa_gasscf_to_wfx,
    prebo_species_payload,
)


def test_run_refuses_the_retired_export_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("QCMAQUIS_AIM_EXPORT_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="no longer writes AIM files"):
        QCMaquis().run(2, 2)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("method", ["export_aim_wfx", "export_aim_h5"])
def test_export_without_molecule_or_orbitals_is_refused(method, tmp_path):
    run = QCMaquis()
    with pytest.raises(ValueError, match="placeholder molecule is never written"):
        getattr(run, method)(str(tmp_path / "state"))
    with pytest.raises(ValueError, match="placeholder molecule is never written"):
        getattr(run, method)(str(tmp_path / "state"), mol=object(), mo_coeff=None)
    assert list(tmp_path.iterdir()) == []


def test_energy_of_a_multi_root_run_is_never_taken_from_root_one():
    run = QCMaquis()
    run._energy = [-1.0, -0.5]
    assert run._root_energies(2, None, None) == [-1.0, -0.5]
    with pytest.raises(ValueError, match="root_energies_hartree"):
        run._root_energies(2, -0.5, None)
    assert run._root_energies(2, None, [-1.0, -0.4]) == [-1.0, -0.4]
    with pytest.raises(ValueError, match="energies for"):
        run._root_energies(3, None, None)
    run._energy = -1.25
    assert run._root_energies(1, None, None) == [-1.25]
    assert run._root_energies(1, -1.5, None) == [-1.5]


def test_environment_driven_writers_are_gone():
    assert not hasattr(aim_wfx_exporter, "maybe_export_aim_wfx_from_env")
    assert not hasattr(aim_h5_exporter, "maybe_export_aim_h5_from_env")


def _species(**overrides):
    spec = {
        "symbol": "D+",
        "mass_me": 3670.482967,
        "charge": 1.0,
        "spin": 1.0,
        "is_fermion": False,
        "n_particles": 1,
        "n_mo": 2,
        "coords_bohr": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]),
        "lxyz": np.zeros((2, 3), dtype=np.int32),
        "exponents": np.array([3.0, 3.0]),
        "mo_prim_coeffs": np.eye(2),
    }
    spec.update(overrides)
    return spec


@pytest.mark.parametrize(
    "field",
    ["symbol", "mass_me", "charge", "spin", "is_fermion", "n_particles", "n_mo",
     "coords_bohr", "lxyz", "exponents", "mo_prim_coeffs"],
)
def test_prebo_species_data_is_never_guessed(field):
    spec = _species()
    del spec[field]
    with pytest.raises(ValueError, match=field):
        prebo_species_payload([spec], [np.eye(2)])


def test_prebo_species_values_are_written_as_given(tmp_path):
    path = export_prebo_sa_gasscf_to_wfx(tmp_path / "prebo.wfx", [_species()], sa_rdm1=[np.eye(2)])
    text = path.read_text()
    # the numbers as given (not a proton mass, not centres 100 bohr apart)
    assert _values(text, "Species Mass Me") == [3670.482967]
    assert _values(text, "Species Primitive Centers") == [0.0, 0.0, 0.0, 0.0, 0.0, 1.4]


def _values(text, tag):
    block = text.split("<%s>\n" % tag, 1)[1].split("</%s>" % tag, 1)[0]
    return [float(v) for v in block.split()]


def test_prebo_species_shape_mismatch_is_refused():
    with pytest.raises(ValueError, match="do not match"):
        prebo_species_payload([_species(exponents=np.array([3.0]))], [np.eye(2)])
