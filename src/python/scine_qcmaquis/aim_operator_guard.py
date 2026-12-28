# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Refusals for what an exported QCMaquis state cannot honestly be said to be.

QCMaquis solves the Hamiltonian its integrals define and knows nothing about where the
integrals came from. AIM re-evaluates energies with the non-relativistic Coulomb operator
and point nuclei, so a state is exported only when the integrals can be shown to belong to
that operator. Two layers do this: the checks below refuse the settings that are known to
change the operator (effective core potentials, finite nuclei, X2C/DKH, density fitting,
solvent, external fields, a four-component or model Hamiltonian), and the contraction of the
exported RDMs with integrals rebuilt from the molecule (aim_rdm_checks) refuses whatever
else makes the energy differ.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

# Symmetries of a scalar non-relativistic electronic run whose 1-RDM and 2-RDM are spin summed.
SCALAR_SYMMETRIES = ("su2u1pg", "su2u1", "2u1pg", "2u1")

_MODEL_REASONS = {
    "fermi_hubbard": "a Fermi-Hubbard lattice, not a molecule",
    "nmode": "a vibrational (n-mode) Hamiltonian",
    "vibronic": "a vibronic Hamiltonian",
    "excitonic": "an excitonic Hamiltonian",
}


class OperatorGuardError(ValueError):
    """Raised when the Hamiltonian or operator of a run cannot be exported to AIM."""


def refuse_unsupported_run(parameters: Mapping[str, Any], *, run_option: Optional[str] = None,
                           transcorrelated: bool = False) -> None:
    """Refuse a QCMaquis run that is not a plain scalar electronic-structure ground or excited state.

    ``parameters`` is the dictionary of the run's QCMaquis parameters.
    """
    reasons: List[str] = []
    model = str(parameters.get("MODEL", "quantum_chemistry")).strip().lower()
    symmetry = str(parameters.get("symmetry", "su2u1pg")).strip().lower()
    if model != "quantum_chemistry":
        reasons.append("MODEL=%s is %s" % (model, _MODEL_REASONS.get(model, "not the electronic-structure Hamiltonian")))
    if transcorrelated or any(str(k).startswith("transcorrelated") for k in parameters):
        reasons.append("a transcorrelated Hamiltonian does not conserve the Coulomb operator AIM evaluates")
    if any(str(k).startswith("feast") for k in parameters) or (run_option or "").lower() == "feast":
        reasons.append("FEAST states are not eigenstates of a single optimised MPS")
    if (run_option or "").lower() in ("evolve", "evolution") or str(parameters.get("imaginary_time", "")).lower() == "yes":
        reasons.append("a time-dependent or imaginary-time propagation is not a stationary state")
    if symmetry == "u1dg":
        reasons.append(
            "symmetry u1dg is the four-component route; QCMaquis cannot know whether its integrals are "
            "Dirac-Coulomb, Gaunt, Breit, X2C or small-small-modelled, and that operator must be supplied "
            "and written with the state, which this release does not do"
        )
    elif symmetry == "nu1":
        reasons.append("symmetry nu1 is the pre-Born-Oppenheimer or vibrational route")
    elif symmetry not in SCALAR_SYMMETRIES:
        reasons.append("symmetry %s is not a scalar electronic symmetry" % symmetry)
    if reasons:
        raise OperatorGuardError(
            "QCMaquis state not exported to AIM: " + "; ".join(reasons)
        )


def check_pyscf_operator(mol: Any, mf: Optional[Any] = None) -> Dict[str, str]:
    """Refuse a PySCF setup whose one- or two-electron operator differs from the exported one.

    Returns the record of what was checked, for the state evidence. Settings only a mean-field
    object carries are checked when ``mf`` is given; the energy contraction of the RDMs against
    the molecule's own integrals covers the rest.
    """
    import numpy as np
    from pyscf.gto.mole import NUC_MOD_OF, NUC_POINT

    reasons: List[str] = []
    if mol.has_ecp():
        reasons.append("effective core potentials remove core electrons and change the nuclear charge AIM sees")
    if np.any(np.asarray(mol._atm)[:, NUC_MOD_OF] != NUC_POINT):
        reasons.append("only point nuclei are supported")
    if mf is not None:
        for attr, what in (
            ("with_x2c", "an X2C / scalar-relativistic one-electron operator"),
            ("with_df", "density-fitted integrals"),
            ("with_solvent", "an implicit solvent"),
            ("with_ext_field", "an external field"),
            ("with_qmmm", "embedding point charges"),
        ):
            if getattr(mf, attr, None) is not None:
                reasons.append("the mean-field object carries %s" % what)
        for name, what in (
            ("get_hcore", "a replaced core Hamiltonian"),
            ("energy_nuc", "a replaced nuclear repulsion"),
            ("get_ovlp", "a replaced overlap matrix"),
        ):
            if name in vars(mf):
                reasons.append("the mean-field object has %s" % what)
        mf_mol = getattr(mf, "mol", mol)
        if mf_mol is not mol and not (
            np.array_equal(np.asarray(mf_mol._atm), np.asarray(mol._atm))
            and np.array_equal(np.asarray(mf_mol._bas), np.asarray(mol._bas))
            and np.array_equal(np.asarray(mf_mol._env), np.asarray(mol._env))
        ):
            reasons.append("the mean-field object was built for a different molecule")
    if reasons:
        raise OperatorGuardError("QCMaquis state not exported to AIM: " + "; ".join(reasons))
    return {
        "hamiltonian": "nonrelativistic_coulomb",
        "nuclei": "point",
        "core_treatment": "all_electron",
    }
