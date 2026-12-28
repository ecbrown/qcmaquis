# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Guards: Hamiltonians and operators the exported state cannot honestly be said to have."""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, scf  # noqa: E402

from scine_qcmaquis.aim_operator_guard import (  # noqa: E402
    OperatorGuardError,
    check_pyscf_operator,
    refuse_unsupported_run,
)
from scine_qcmaquis.aim_wfx_exporter import export_pyscf_dmrg_to_wfx  # noqa: E402


def test_operator_guard_refuses_what_changes_the_hamiltonian():
    plain = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mf = scf.RHF(plain)
    assert check_pyscf_operator(plain, mf)["hamiltonian"] == "nonrelativistic_coulomb"
    with pytest.raises(OperatorGuardError, match="effective core potentials"):
        check_pyscf_operator(gto.M(atom="Na 0 0 0; H 0 0 2.0", basis={"Na": "lanl2dz", "H": "sto-3g"}, ecp={"Na": "lanl2dz"}, verbose=0))
    with pytest.raises(OperatorGuardError, match="point nuclei"):
        check_pyscf_operator(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", nucmod="gaussian", verbose=0))
    with pytest.raises(OperatorGuardError, match="X2C"):
        check_pyscf_operator(plain, scf.RHF(plain).x2c())
    with pytest.raises(OperatorGuardError, match="density-fitted"):
        check_pyscf_operator(plain, scf.RHF(plain).density_fit())
    custom = scf.RHF(plain)
    custom.get_hcore = lambda *args: np.zeros((2, 2))
    with pytest.raises(OperatorGuardError, match="core Hamiltonian"):
        check_pyscf_operator(plain, custom)
    other = gto.M(atom="H 0 0 0; H 0 0 0.80", basis="sto-3g", verbose=0)
    with pytest.raises(OperatorGuardError, match="different molecule"):
        check_pyscf_operator(plain, scf.RHF(other))


def test_ecp_molecule_is_not_exported(tmp_path):
    mol = gto.M(atom="Na 0 0 0; H 0 0 2.0", basis={"Na": "lanl2dz", "H": "sto-3g"}, ecp={"Na": "lanl2dz"}, verbose=0)
    with pytest.raises(OperatorGuardError):
        export_pyscf_dmrg_to_wfx(tmp_path / "x.wfx", mol, np.eye(mol.nao), n_act=2,
                                 rdm1_act=np.eye(2), rdm2_act_chem=np.zeros((2,) * 4), energy_hartree=0.0)


@pytest.mark.parametrize(
    "parameters,reason",
    [
        ({"MODEL": "nmode"}, "vibrational"),
        ({"MODEL": "vibronic"}, "vibronic"),
        ({"MODEL": "fermi_hubbard"}, "Fermi-Hubbard"),
        ({"MODEL": "excitonic"}, "excitonic"),
        ({"transcorrelated_nsweeps_TI": 3}, "transcorrelated"),
        ({"feast_emin": -1.0}, "FEAST"),
        ({"imaginary_time": "yes"}, "time-dependent"),
        ({"symmetry": "u1dg"}, "four-component"),
        ({"symmetry": "nu1"}, "pre-Born-Oppenheimer"),
        ({"symmetry": "u1"}, "not a scalar electronic symmetry"),
    ],
)
def test_run_guard_refuses_non_electronic_hamiltonians(parameters, reason):
    with pytest.raises(OperatorGuardError, match=reason):
        refuse_unsupported_run(parameters)


@pytest.mark.parametrize("symmetry", ["su2u1pg", "su2u1", "2u1pg", "2u1"])
def test_run_guard_accepts_scalar_electronic_runs(symmetry):
    refuse_unsupported_run({"MODEL": "quantum_chemistry", "symmetry": symmetry, "imaginary_time": "no"})
