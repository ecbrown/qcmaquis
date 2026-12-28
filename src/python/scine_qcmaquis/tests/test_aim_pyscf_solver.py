# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""DMRGSolver as the state-averaged solver of PySCF's CASSCF, against PySCF's own FCI solver.

Each case runs in a child process: a second state-averaged solve used to end the process.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pyscf")

# Two singlet states of LiH, 6-31G, two active electrons in two orbitals: no degenerate active orbitals.
_SETUP = """
import copy, json, os, sys
import numpy as np
from pyscf import ao2mo, fci, gto, mcscf, scf
from scine_qcmaquis.pyscf_interface.pyscf_interface import DMRGSolver

weights = [float(w) for w in sys.argv[1].split(",")]
mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)

def dmrg_solver():
    solver = DMRGSolver(mol)
    solver.n_states, solver.weights = 2, weights
    solver.parameters.set("conv_thresh", 1e-10)
    return solver

def active_space(orbitals):
    cas = mcscf.CASCI(mf, 2, 2)
    h1, ecore = cas.get_h1eff(orbitals)
    return h1, ao2mo.restore(1, cas.get_h2eff(orbitals), 2), ecore

def fci_average(orbitals):
    h1, eri, ecore = active_space(orbitals)
    solver = fci.direct_spin0.FCI(mol)
    energies, vectors = solver.kernel(h1, eri, 2, (1, 1), ecore=ecore, nroots=2)
    dms = [solver.make_rdm12(c, 2, (1, 1)) for c in vectors]
    return [sum(w * x for w, x in zip(weights, column)) for column in (energies, *zip(*dms))]

def differences(solver, orbitals):
    h1, eri, ecore = active_space(orbitals)
    energy, fake = solver.kernel(h1, eri, 2, (1, 1), ecore=ecore)
    dm1, dm2 = solver.make_rdm12(fake, 2, (1, 1))
    ref_energy, ref_dm1, ref_dm2 = fci_average(orbitals)
    return [abs(energy - ref_energy), float(np.abs(dm1 - ref_dm1).max()), float(np.abs(dm2 - ref_dm2).max())]
"""

_DENSITIES = _SETUP + """
print("RESULT " + json.dumps(differences(dmrg_solver(), mf.mo_coeff)))
"""

_TWO_SOLVES = _SETUP + """
# the HF orbitals, then orbitals with the active ones mixed with the others: the solves of an optimiser
mixed = np.array(mf.mo_coeff)
for p, q, angle in ((1, 3, 0.3), (2, 5, -0.2)):
    c, s = np.cos(angle), np.sin(angle)
    mixed[:, [p, q]] = mixed[:, [p, q]] @ np.array([[c, -s], [s, c]])
solver = dmrg_solver()
result = {"hf": differences(solver, mf.mo_coeff), "mixed": differences(solver, mixed)}
last = solver._root_dir[1]
# a copy of the solver shares the record of the last folder but must not remove it
result["copy"] = differences(copy.copy(solver), mf.mo_coeff)
result["copy_kept_folder"] = os.path.isdir(last)
result["again"] = differences(solver, mf.mo_coeff)
result["own_folder_removed"] = not os.path.isdir(last)
print("RESULT " + json.dumps(result))
"""

_CASSCF = _SETUP + """
reference = mcscf.CASSCF(mf, 2, 2)
reference.fcisolver = fci.direct_spin0.FCI(mol)
reference = reference.state_average_(weights)
reference.conv_tol = 1e-10
reference.kernel()
mc = mcscf.CASSCF(mf, 2, 2)
mc.fcisolver = dmrg_solver()
mc.conv_tol = 1e-10
energy = mc.kernel()[0]
print("RESULT " + json.dumps(
    {"energy": float(energy), "reference": float(reference.e_tot), "converged": bool(mc.converged and reference.converged)}))
"""


def _run_child(script, weights, tmp_path):
    child = subprocess.run(
        [sys.executable, "-c", script, weights], cwd=tmp_path, capture_output=True, text=True, timeout=600,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), check=False,
    )
    lines = [line for line in child.stdout.splitlines() if line.startswith("RESULT ")]
    assert child.returncode == 0 and lines, (child.returncode, child.stdout[-3000:], child.stderr[-3000:])
    return json.loads(lines[-1][len("RESULT "):])


@pytest.mark.parametrize("weights", ["0.5,0.5", "0.7,0.3"])
def test_state_averaged_densities_are_those_of_fci(weights, tmp_path):
    energy, dm1, dm2 = _run_child(_DENSITIES, weights, tmp_path)
    assert energy < 1e-8 and dm1 < 1e-6 and dm2 < 1e-6, (energy, dm1, dm2)


def test_a_second_solve_of_the_same_solver_starts_from_new_files(tmp_path):
    result = _run_child(_TWO_SOLVES, "0.5,0.5", tmp_path)
    for case in ("hf", "mixed", "copy", "again"):
        energy, dm1, dm2 = result[case]
        assert energy < 1e-8 and dm1 < 1e-6 and dm2 < 1e-6, (case, result[case])
    assert result["copy_kept_folder"] and result["own_folder_removed"], result


@pytest.mark.parametrize("weights", ["0.5,0.5", "0.7,0.3"])
def test_state_averaged_casscf_matches_pyscf(weights, tmp_path):
    result = _run_child(_CASSCF, weights, tmp_path)
    assert result["converged"], result
    assert result["energy"] == pytest.approx(result["reference"], abs=1e-6)


def test_gas_settings_that_would_restrict_nothing_are_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # DMRGSolver makes its work folder in the current one
    from scine_qcmaquis.parameters_wrapper import GASRestrictionError
    from scine_qcmaquis.pyscf_interface.pyscf_interface import DMRGSolver

    class Mol:
        verbose = 0

    h1, eri = np.zeros((4, 4)), np.zeros((4, 4, 4, 4))
    for spaces, gmin, gmax, error, match in (
        ([2, 2], [3, 0], [4, 4], GASRestrictionError, "GAS occupation restrictions are refused"),
        ([2, 2], None, [4, 4], ValueError, "set together"),
        (None, [3, 0], [4, 4], ValueError, "set together"),
    ):
        solver = DMRGSolver(Mol())
        solver.gas_spaces, solver.gas_min, solver.gas_max = spaces, gmin, gmax
        with pytest.raises(error, match=match):
            solver.kernel(h1, eri, 4, (2, 2))
