import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import h5py

# pylint: disable=import-error
from .dmrg_wrapper import DmrgWrapper
from .dmrg_wrapper import RunOptions
from .entropy_builder import EntropyBuilder
from .integral_wrapper import (
    ComplexTCIntegralMap,
    IntegralMap,
    IntegralMapWrapper,
    IntegralType,
    TCIntegralMap,
)
from .parameters_wrapper import ExcitedStates, ParametersWrapper

from .utils.ci_coeffs import (
    make_doubles_aa,
    make_doubles_ab,
    make_doubles_bb,
    make_ref,
    make_singles_aa,
    make_singles_bb,
)

# pylint: enable=import-error


_AIM_EXPORT_ENV_REFUSAL = (
    "QCMAQUIS_AIM_EXPORT_DIR is set, but QCMaquis no longer writes AIM files from inside a run: it "
    "does not know the molecule or the orbitals, and the files it wrote described placeholder atoms. "
    "Unset the variable and export the finished state with QCMaquis.export_aim_wfx / export_aim_h5 or "
    "scine_qcmaquis.aim_wfx_exporter.export_pyscf_dmrg_to_wfx, passing the PySCF molecule and the "
    "orbitals the integrals were built from."
)


class QCMaquis:
    """Python Interface to QCMaquis.

    Attributes
    ----------
    _dmrg : DmrgWrapper
        handler for executing dmrg calculation
    _parameters : ParametersWrapper
        handler for parameters
    _integral_map : IntegralMapWrapper
        handler for integrals
    _transcorrelated : bool, default = False
        flag to enable transcorrelated calculations
    _orbital_optimization : bool, default = False
        flag to enable measurements of the 1 and 2 rdm
    _excited_states : bool, default = False
        flag to enable excited state calculations
    _energy : Union[float, List[float]]
        the energy of one or more states
    _elec_states : int
        number of electronic states for vibronic DMRG
    _vib_modes : int
        number of vibrational modes for vibronic and vibrational DMRG
    """

    __slots__ = (
        "_dmrg",
        "_parameters",
        "_integral_map",
        "_transcorrelated",
        "_orbital_optimization",
        "_excited_states",
        "_energy",
        "_entropy_builder",
        "_elec_states",
        "_vib_modes",
        "_num_basis",
        "_root_rdms",
        "_sa_weights",
        "_root_files",
        "_root_settings",
    )

    def __init__(self, model: str = "electronic", **kwargs) -> None:
        """Construct Wrapper.

        Note
        ----
        All attributes should be modified by the corresponding functions, to ensure the expected behavior.
        """
        self._dmrg = DmrgWrapper()
        """Handler for calculations."""
        
        if model == "electronic":
            self._parameters = ParametersWrapper()
            """Handler for parameters of an electronic calculation."""
            self._integral_map = IntegralMapWrapper()
            """Handler for integrals."""
            self._transcorrelated = False
            """Flag for transcorrelation."""
            self._orbital_optimization = False
            """Flag for orbital optimization."""
            self._excited_states = False
            """Flag for excited states."""
            self._energy: Union[float, List[float]] = 0.0
            """Final energy of the system."""
            self._entropy_builder: Optional[EntropyBuilder] = None
            """Assembly s1, s2 and mut inf from qcmaquis"""
            self._root_rdms: List[Tuple[Any, Any]] = []
            self._sa_weights: List[float] = [1.0]
            self._root_files: List[Dict[str, Any]] = []
            """Checkpoint, result file and settings of each root's run, for the evidence of an export."""
            self._root_settings: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
            """Settings before and after the last multi-root run, for the next run to undo."""

        elif model == "vibronic":
            self._elec_states = kwargs.get('elec_states', None)
            """Variable that stores number of electronic states for vibronic calculations."""
            self._vib_modes = kwargs.get('vib_modes', None)
            """Variable that stores number of vibrational states for vibronic calculations."""
            self._parameters = ParametersWrapper(
                model="vibronic",
                elec_states=self._elec_states,
                vib_modes=self._vib_modes
            )
            """Handler for parameters of a vibronic calculation."""
            self._parameters._set_vibronic()
            """Sets standard parameters needed for vibronic calculations."""

        elif model == "vibrational":
           self._vib_modes = kwargs.get('vib_modes', None)
           """Variable that stores number of vibrational modes for vDMRG."""
           self._num_basis = kwargs.get('num_basis', None)
           """Variable that stores local basis size for each vibrational mode."""
           self._parameters = ParametersWrapper(model = model, vib_modes = self._vib_modes, num_basis = self._num_basis)
           """Sets standard parameters needed for vDMRG calulations."""

    def replace_parameters(self, parameters_wrapper: ParametersWrapper):
        """Replace existing parameters wrapper with new parameters.

        Parameters
        ----------
        parameters_wrapper : ParametersWrapper
            parameter object
        """
        self._parameters = parameters_wrapper

    def set_parameter(self, parameter_name: str, parameter_value: Any):
        """Set any parameter in DmrgParameters.

        Parameters
        ----------
        parameter_name : str
            name of the parameter to set
        parameter_value : Any
            the value of the parameter to set

        Note
        ----
        The parameter names and value types are the same as defined by QcMaquis.
        """
        self._parameters.set(parameter_name, parameter_value)

    def set_bond_dimension(self, bond_dimension: int):
        """Set bond dimension.

        Parameters
        ----------
        bond_dimension : int
            the bond dimension
        """
        self._parameters.set("max_bond_dimension", bond_dimension)

    def set_excited_states(
        self,
        n_excited_states: int,
        method: ExcitedStates = ExcitedStates.ORTHO,
        feast_window: Optional[List[float]] = None,
    ):
        """Enable Excited States.

        This function acts as general interface to excited states, independent of the requested method.

        Parameters
        ----------
        method : ExcitedStates
            The enum value of the requested method
        n_excited_states : int
            number of excited states
        feast_window: List[float]
            energy window for feast calculations (only used for FEAST)
        """
        self._excited_states = True
        if method == ExcitedStates.ORTHO and n_excited_states is None:
            raise ValueError("Orthogonal excited states require 'n_excited_states'")
        if method == ExcitedStates.FEAST and feast_window is None:
            raise ValueError("Feast excited states require to set 'feast_window'")

        if method == ExcitedStates.ORTHO:
            self._parameters.set_excited_states_ortho(n_excited_states)
        elif method == ExcitedStates.FEAST:
            raise ValueError("Feast is not implemented yet")

    def set_entropies(self):
        """Enable entropy measurements."""
        self._parameters.set_entropies()

    def set_orbital_optimization(self):
        """Enable orbital optimization.

        Set flags and parameters required for orbital optimization
        with QcMaquis as FCI solver.
        """
        self._orbital_optimization = True
        self._parameters.set_orbital_optimization()

    def set_gas_subspaces(
        self,
        gas_spaces: List[int],
        gas_min: List[int],
        gas_max: List[int],
        gas_mode: str = "subspace",
        inter_gas_rotations: bool = True,
    ):
        """Configure the GAS subspace; more than one is refused (GASRestrictionError)."""
        self._parameters.set_gas_subspaces(
            gas_spaces,
            gas_min,
            gas_max,
            gas_mode=gas_mode,
            inter_gas_rotations=inter_gas_rotations,
        )

    def set_state_average(
        self, n_states: int, weights: Optional[List[float]] = None
    ):
        """Configure state-averaged multi-root optimization."""
        self._parameters.set_state_average(n_states, weights=weights)
        raw_w = str(self._parameters.get("sa_weights") or "")
        self._sa_weights = [float(x) for x in raw_w.split(",") if x.strip()] or [
            1.0 / max(1, int(n_states))
        ] * max(1, int(n_states))

    def get_root_rdms(self) -> List[Tuple[Any, Any]]:
        """Return root-resolved (onerdm, twordm) pairs from multi-root optimization."""
        if self._root_rdms:
            return list(self._root_rdms)
        return [self.get_1_and_2rdms()]

    def _state_average_weights(self, n_roots: int) -> List[float]:
        """Normalised weights of the roots: those in the parameters (where the PySCF solver sets them),
        else those of set_state_average, else equal ones."""
        raw = str(self._parameters.get_parameters_dict().get("sa_weights") or "")
        weights = [float(w) for w in raw.split(",") if w.strip()]
        if not weights:
            weights = list(self._sa_weights) if len(self._sa_weights) == n_roots else [1.0] * n_roots
        if len(weights) != n_roots or sum(weights) <= 0.0:
            raise ValueError("%d state-average weights for %d roots" % (len(weights), n_roots))
        return [w / sum(weights) for w in weights]

    def get_state_averaged_1_and_2rdms(
        self, n_orb: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute weighted state-averaged dense 1-RDM and chemist 2-RDM."""
        norb = int(n_orb or self._parameters.get("L"))
        sym = str(self._parameters.get("symmetry") or "")
        is_rel = sym == "u1dg"
        root_pairs = self.get_root_rdms()
        weights = self._state_average_weights(len(root_pairs))
        dtype = np.complex128 if is_rel else np.float64
        sa1 = np.zeros((norb, norb), dtype=dtype)
        sa2 = np.zeros((norb, norb, norb, norb), dtype=dtype)
        for w, (m1, m2) in zip(weights, root_pairs):
            sa1 += w * unpack_1rdm_dense(m1, norb, is_complex=is_rel)
            sa2 += w * unpack_2rdm_dense_chemist(m2, norb, is_relativistic=is_rel)
        return sa1, sa2

    def _root_file_record(self, root: int) -> Dict[str, Any]:
        params = self._parameters.get_parameters_dict()
        return {
            "root": root,
            "chkpfile": params.get("chkpfile"),
            "resultfile": params.get("resultfile"),
            "parameters": {k: params.get(k) for k in (
                "symmetry", "irrep", "spin", "nelec", "L", "max_bond_dimension", "nsweeps", "conv_thresh",
                "init_state", "optimization")},
        }

    def _root_state(self) -> Dict[str, Any]:
        """The settings a multi-root run rewrites, as they are now."""
        values = self._parameters.get_parameters_dict()
        state = {key: values.get(key) for key in ("chkpfile", "n_ortho_states", "ortho_states", "resultfile")}
        state["checkpoint_path"] = self._parameters.get_checkpoint_path()
        return state

    def _undo_root_settings(self) -> None:
        """Put back what the last multi-root run rewrote, except what the caller has changed since.

        Such a run leaves its last root configured: the list of checkpoints, the states to stay orthogonal
        to and that root's result file. Another run with these would be constrained against the earlier roots
        and would write into the last root's file.
        """
        if not getattr(self, "_root_settings", None):
            return
        before, after = self._root_settings
        self._root_settings = None
        now = self._root_state()
        for key, value in before.items():
            if now[key] != after[key] or now[key] == value:
                continue
            if key == "checkpoint_path":
                # set_checkpoint_path would set "chkpfile" as well, which is put back on its own.
                self._parameters._checkpoint_path = value
            elif value is None:
                self._parameters.erase(key, verbose=False)
            elif key == "resultfile":
                self._parameters.set_result_path(value)
            else:
                self._parameters.set(key, value, verbose=False)

    def _set_root_result_file(self, root: int) -> None:
        """Give each excited root its own result file, so one root's sweeps never mix with another's."""
        current = self._parameters.get_parameters_dict().get("resultfile")
        if current:
            stem = str(current)[:-3] if str(current).endswith(".h5") else str(current)
            stem = re.sub(r"\.root\d+$", "", stem)
            self._parameters.set_result_path("%s.root%d.h5" % (stem, root))

    def _root_energies(self, n_roots: int, energy_hartree: Optional[float],
                       root_energies_hartree: Optional[List[float]]) -> List[float]:
        """Total energy (inactive core included) of each root, never defaulting one root to another."""
        if root_energies_hartree is not None:
            energies = [float(e) for e in root_energies_hartree]
        elif energy_hartree is not None:
            if n_roots != 1:
                raise ValueError("this run holds %d roots: pass root_energies_hartree, one total energy each" % n_roots)
            energies = [float(energy_hartree)]
        elif isinstance(self._energy, list):
            energies = [float(np.real(e)) for e in self._energy]
        else:
            energies = [float(np.real(self._energy))]
        if len(energies) != n_roots:
            raise ValueError("%d energies for %d roots" % (len(energies), n_roots))
        return energies

    def _aim_export_inputs(
        self,
        mol: Any,
        mo_coeff: Any,
        n_core: int,
        energy_hartree: Optional[float] = None,
        root_energies_hartree: Optional[List[float]] = None,
        selected_root: Optional[int] = None,
        spin_sector: Optional[str] = None,
    ):
        """Roots of the finished run, with identities and run evidence, for an AIM export.

        The export needs the molecule and the orbitals the integrals were built from:
        a DMRG run knows neither, and exports without them described placeholder atoms.
        """
        if mol is None or mo_coeff is None:
            raise ValueError(
                "AIM export needs the PySCF molecule and the orbitals the integrals were built from; "
                "a run without them cannot be exported (a placeholder molecule is never written)"
            )
        from .aim_operator_guard import refuse_unsupported_run
        from .aim_run_evidence import lifecycle_from_run, run_record

        params = self._parameters.get_parameters_dict()
        run_option = getattr(getattr(self._dmrg, "_run_option", None), "value", None)
        refuse_unsupported_run(params, run_option=run_option, transcorrelated=bool(self._transcorrelated))
        norb = int(self._parameters.get("L"))
        root_pairs = self.get_root_rdms()
        n_roots = len(root_pairs)
        energies = self._root_energies(n_roots, energy_hartree, root_energies_hartree)
        selected = 0 if selected_root is None else int(selected_root)
        if n_roots > 1 and selected_root is None:
            raise ValueError("this run holds %d roots: name the one to analyse with selected_root" % n_roots)

        spin2 = int(params.get("spin") or 0)
        sym = str(params.get("symmetry") or "su2u1pg")
        irrep = params.get("irrep")
        symmetry_label = "%s irrep=%s" % (sym, irrep if irrep is not None else 0)
        n_states_sa = int(params.get("sa_nstates") or 1)
        ensemble = None
        if n_states_sa > 1:
            # the weights live in the parameters (the PySCF solver sets them there, not on this object)
            raw = str(params.get("sa_weights") or "")
            weights = [float(w) for w in raw.split(",") if w.strip()] or [float(w) for w in self._sa_weights]
            if len(weights) != n_roots:
                raise ValueError("%d state-average weights for %d roots" % (len(weights), n_roots))
            ensemble = {
                "id": 0,
                "label": "QCMaquis state average, weights " + ",".join("%.6g" % w for w in weights),
                "weights": weights,
            }
        states = []
        for k, (m1, m2) in enumerate(root_pairs):
            files = self._root_files[k] if k < len(self._root_files) else {}
            record = run_record(files, files.get("parameters", {}))
            identity = {
                "state_id": k,
                "native_root": k,
                "root_index_base": 0,
                "symmetry": symmetry_label,
                "spin_sector": spin_sector or ("S=%g" % (spin2 / 2.0)),
                "multiplicity": spin2 + 1,
                "method": "QCMaquis DMRG",
                "label": "QCMaquis root %d (0 is the ground state)" % k,
                "energy_hartree": energies[k],
            }
            identity.update(lifecycle_from_run(record))
            states.append({
                "rdm1_act": unpack_1rdm_dense(m1, norb),
                "rdm2_act_chem": unpack_2rdm_dense_chemist(m2, norb),
                "energy_hartree": energies[k],
                "identity": identity,
                "run_evidence": record,
            })
        return {
            "n_core": n_core,
            "n_act": norb,
            "states": states,
            "selected_state": selected,
            "ensemble": ensemble,
        }

    def export_aim_wfx(
        self,
        path: str,
        mol: Optional[Any] = None,
        mo_coeff: Optional[np.ndarray] = None,
        *,
        n_core: int = 0,
        energy_hartree: Optional[float] = None,
        root_energies_hartree: Optional[List[float]] = None,
        selected_root: Optional[int] = None,
        mf: Optional[Any] = None,
        reconstruct_full_pair: bool = False,
        title: str = "QCMaquis AIM-WFX-3.0",
        model: Optional[str] = None,
    ):
        """Export the roots of the finished run to AIM-WFX-3.0 (molecule and orbitals required).

        Energies are total energies of the electronic problem the integrals defined, inactive core
        included; the RDMs of every root must reproduce them (see aim_pyscf_state).
        """
        from .aim_wfx_exporter import export_pyscf_dmrg_to_wfx

        inputs = self._aim_export_inputs(
            mol, mo_coeff, n_core, energy_hartree, root_energies_hartree, selected_root)
        return export_pyscf_dmrg_to_wfx(
            path, mol, mo_coeff, mf=mf, reconstruct_full_pair=reconstruct_full_pair, title=title, model=model,
            **inputs)

    def export_aim_h5(
        self,
        path: str,
        mol: Optional[Any] = None,
        mo_coeff: Optional[np.ndarray] = None,
        *,
        n_core: int = 0,
        energy_hartree: Optional[float] = None,
        root_energies_hartree: Optional[List[float]] = None,
        selected_root: Optional[int] = None,
        mf: Optional[Any] = None,
        reconstruct_full_pair: bool = False,
        title: str = "QCMaquis AIM HDF5",
        model: Optional[str] = None,
    ):
        """Export the roots of the finished run to AIM-H5 (molecule and orbitals required)."""
        from .aim_h5_exporter import export_pyscf_dmrg_to_aimh5

        inputs = self._aim_export_inputs(
            mol, mo_coeff, n_core, energy_hartree, root_energies_hartree, selected_root)
        return export_pyscf_dmrg_to_aimh5(
            path, mol, mo_coeff, mf=mf, reconstruct_full_pair=reconstruct_full_pair, title=title, model=model,
            **inputs)

    def set_transcorrelation(self):
        """Enable transcorrelation.

        Set flags and parameters required for transcorrelated DMRG
        calculations with QcMaquis.
        """
        self._transcorrelated = True
        self._parameters.set_transcorrelation_values()
        self._integral_map.set_type(IntegralType.TRANSCORRLEATED)

    def get_entropies(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Getter for entropies.

        Return
        ------
        s1 : np.ndarray
            The s1 entropies
        s2 : np.ndarray
            The s2 entropies
        ipq : np.ndarray
            The mutual information
        """
        self._dmrg.measure()
        if self._entropy_builder is None:
            raise AssertionError(
                "Initialize entropy builder before extracting entropies"
            )
        self._entropy_builder.make_diagnostics(self._dmrg.get_dmrg())
        return (
            self._entropy_builder.s1_entropy,
            self._entropy_builder.s2_entropy,
            self._entropy_builder.mutual_information,
        )

    def get_1_and_2rdms(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get 1 and 2 RDM.

        Run measurements after a succesful DMRG calculation.
        This is required for DMRGSCF calculations.

        Return
        ------
        onerdm : np.ndarray
            the one particle reduced density matrix
        twordm : np.ndarray
            the two particle reduced density matrix
        """
        self._dmrg.measure()
        onerdm = self._dmrg.onerdm()
        twordm = self._dmrg.twordm()
        return onerdm, twordm

    def get_one_rdm(self) -> np.ndarray:
        """Get 1 rdm

        Run measurements after a succesful DMRG calculation.
        This is required for DMRGSCF calculations.

        Return
        This is required for DMRGSCF calculations.
        ------
        onerdm : np.ndarray
            the three particle reduced density matrix
        """
        self._dmrg.measure()
        onerdm = self._dmrg.onerdm()
        return onerdm

    def get_two_rdm(self) -> np.ndarray:
        """Get 2 rdm

        Run measurements after a succesful DMRG calculation.
        This is required for DMRGSCF calculations.

        Return
        This is required for DMRGSCF calculations.
        ------
        twordm : np.ndarray
            the three particle reduced density matrix
        """
        self._dmrg.measure()
        twordm = self._dmrg.twordm()
        return twordm

    def get_three_rdm(self) -> np.ndarray:
        """Get 3 rdm

        Run measurements after a succesful DMRG calculation.
        This is required for NEVPT2

        Return
        ------
        threerdm : np.ndarray
            the three particle reduced density matrix
        """
        self._dmrg.measure()
        threerdm = self._dmrg.threerdm()
        return threerdm

    def get_four_rdm(self) -> np.ndarray:
        """Get 4 rdm

        Run measurements after a succesful DMRG calculation.
        This is required for NEVPT2

        Return
        ------
        fourrdm : np.ndarray
            the three particle reduced density matrix
        """
        self._dmrg.measure()
        fourrdm = self._dmrg.fourrdm()
        return fourrdm

    def get_energy(self) -> Union[float, List[float]]:
        """Get energy.

        The type of energy depends on the type of calculation.
        If multiple states were requested, e.g. excited states,
        it will return a list with these energies.

        Return
        ------
        energy : Union[float, List[float]]
            the final energies
        """
        # try:
        self._dmrg._run_flag = True
        # A multi-root run() leaves one energy per root. The engine holds only that of the last
        # root it optimised, which must not replace them.
        if not (isinstance(self._energy, list) and len(self._energy) > 1):
            self._energy = self._dmrg.get_energy()
        # except:

        if self._energy == 0.0:
            raise RuntimeWarning("Run DMRG before requesting energies")

        return self._energy

    def set_feast(self, window: Tuple[float, float], n_states: int):
        """Enable FEAST calculations.

        Parameters
        ----------
        window : Tuple[float, float]
            the energy window with [e_min, e_max]
        n_states : int
            number of states in dmrg feast
        """
        self._parameters.set_excited_states_feast(window, n_states)

    def set_fcidump(self, fcidump: str):
        """Read integrals from fcidump.

        Parameters
        ----------
        fcidump : str
            Path to the fcidump
        """
        self._parameters.set_integral_file(fcidump)

    def run(
        self,
        n_orbitals: int,
        n_electrons: int,
        spin: int = 0,
        n_states: Optional[int] = None,
        fiedler: bool = False,
    ):
        """Run Dmrg.

        Note
        ----
        This function is responsible for ALL dmrg calculations, independent
        of the type of calculation, e.g. transcorrelation, ortho, feast,
        groundstate, ...

        Parameteters
        ------------
        n_orbitals : int
            the number of orbitals in the active space
        n_electrons : int
            the number of electrons in the active space
        spin : int, default = 0
            the total spin in the active space, e.g. 2S
        n_states : int, default = None
            number of orthogonal states
        fiedler : int, default = False
            Flag to enable Fiedler ordering
        """

        if os.environ.get("QCMAQUIS_AIM_EXPORT_DIR", "").strip():
            raise RuntimeError(_AIM_EXPORT_ENV_REFUSAL)

        self._undo_root_settings()
        before_roots = self._root_state()

        # excited states
        if n_states is not None:
            # start with ground state
            self._parameters.set_excited_states_ortho(0)

        self._parameters.set_system(n_orbitals, n_electrons, spin)

        if (
            fiedler is True
            and "orbital_order" not in self._parameters.get_parameters_dict()
        ):
            # don't dump anything for fiedler
            try:
                tmp_chkpfile = self._parameters.get_parameters_dict()["chkpfile"]
            except KeyError:
                tmp_chkpfile = ""
            try:
                tmp_result_file = self._parameters.get_parameters_dict()["resultfile"]
            except KeyError:
                tmp_result_file = ""

            self._parameters.erase("chkpfile", verbose=False)
            self._parameters.erase("resultfile", verbose=False)

            fiedler_orderer = DmrgWrapper()
            fiedler_orderer.set_parameters(self._parameters)
            if "integral_file" not in self._parameters.get_parameters_dict():
                fiedler_orderer.set_integrals(self._integral_map)
            orbital_order = fiedler_orderer.get_fiedler()
            self._parameters.set("orbital_order", orbital_order)
            self._entropy_builder = EntropyBuilder(n_orbitals, orbital_order)

            # but enable dumping for real calc
            if tmp_chkpfile:
                self._parameters.set_checkpoint_path(tmp_chkpfile)
            if tmp_result_file:
                self._parameters.set_result_path(tmp_result_file)

        elif "orbital_order" in self._parameters.get_parameters_dict():
            orbital_order = self._parameters.get("orbital_order")
            self._entropy_builder = EntropyBuilder(n_orbitals, orbital_order)

        else:
            self._entropy_builder = EntropyBuilder(n_orbitals)

        self._dmrg.set_parameters(self._parameters)

        if "integral_file" not in self._parameters.get_parameters_dict():
            self._dmrg.set_integrals(self._integral_map)

        for i in self._parameters.get_parameters_dict():
            print(i, self._parameters.get_parameters_dict()[i])

        self._dmrg.run()
        self._root_rdms = []
        self._root_files = [self._root_file_record(0)]
        collect_rdms = bool(
            self._orbital_optimization
            or self._parameters.get("MEASURE[1rdm]")
            or self._parameters.get("MEASURE[2rdm]")
        )
        # excited states / state-averaged multi-root optimization
        if n_states is not None:
            self._energy = []
            self._energy.append(self._dmrg.get_energy())
            if collect_rdms:
                r1 = self._dmrg.onerdm() if self._parameters.get("MEASURE[1rdm]") else ([[0, 0]], [0.0])
                r2 = self._dmrg.twordm() if self._parameters.get("MEASURE[2rdm]") else ([[0, 0, 0, 0]], [0.0])
                self._root_rdms.append((r1, r2))
            for state in range(1, n_states):
                self._parameters.set_system(n_orbitals, n_electrons, spin)
                self._parameters.set_excited_states_ortho(state)
                self._set_root_result_file(state)
                self._root_settings = (before_roots, self._root_state())
                self._dmrg.set_parameters(self._parameters)
                if "integral_file" not in self._parameters.get_parameters_dict():
                    self._dmrg.set_integrals(self._integral_map)
                self._dmrg.run()
                self._root_files.append(self._root_file_record(state))
                self._energy.append(self._dmrg.get_energy())
                if collect_rdms:
                    r1 = self._dmrg.onerdm() if self._parameters.get("MEASURE[1rdm]") else ([[0, 0]], [0.0])
                    r2 = self._dmrg.twordm() if self._parameters.get("MEASURE[2rdm]") else ([[0, 0, 0, 0]], [0.0])
                    self._root_rdms.append((r1, r2))
        else:
            self._energy = self._dmrg.get_energy()

    def evolve(self, t_step = 1, n_steps = 25, t_units = "fs", bond_dimension=20):
        """Evolve.

        Note
        ----
        This function is responsible for (real time) time evolution
        """
        self._energy = 0.0
        self._dmrg._run_option = RunOptions.EVOLVE
        self._parameters.set("max_bond_dimension", bond_dimension) #where to put this?
        self._parameters.set("resultfile", "res.h5") #check this functionality also
        results_file = self._parameters.get_parameters_dict()["resultfile"]
        self._parameters.set_result_path(results_file)
        self._dmrg.set_evolve(self._parameters, t_step, n_steps, t_units) #cant we set this here directly
        for i in self._parameters.get_parameters_dict():
            print(i, self._parameters.get_parameters_dict()[i])
        self._dmrg.run()

    def run_vibrational(self, bond_dimension=20, nsweeps=15):
        self._parameters.set("max_bond_dimension", bond_dimension) #agian: is there a better place to put this?
        self._parameters.set("nsweeps", nsweeps) #same here
        self._energy = 0.0
        self._dmrg.set_parameters_vibrational(self._parameters)
        self._dmrg.run()

    def init_mps(self, init_type, init_string = "", **kwargs):
        """Set inital MPS.
        Parameters
        ----------
        init_type : string
            initial MPS type, eg. basis_state_generic, random, coherent,...
        init_string : string
            string defining the initial MPS. Needed for basis_state_generic, basis_state_generic_const and coherent.
        kwargs: init_coeffs : string
            commas separated list of MPS coefficient for a coherent superposition of MPSs. 
        """ 
        self._parameters.set("init_type", init_type)
        self._parameters.set("init_basis_state", init_string)
        if kwargs:
            init_coeffs = kwargs.get("init_coeffs", None)
            self._parameters.set("init_coeffs", init_coeffs)

    def measure_population(self):
        """Measure Populatioons
        Note
        ---- 
        Enable measuring electronic state populations in TDDMRG
        """
        self._parameters.set("MEASURE[Population]", 1)
        n_states = self._elec_states
        measure_string = ",".join(f"PopulationState{i}" for i in range(n_states)) + ",Autocorrelation"
        self._parameters.set("ALWAYS_MEASURE", measure_string)      

    def update_integrals(
        self, integral_map: Union[IntegralMap, TCIntegralMap, ComplexTCIntegralMap]
    ):
        """Update integrals.

        Parameters
        ----------
        integral_map : Union[IntegralMap, TCIntegralMap, ComplexTCIntegralMap]
            the integral map in corresponding symmetry, e.g.
            8-fold for conventional (4 indices)
            2-fold for transcorrelated (6 indices)
        """
        self._integral_map.set(integral_map)

    def set_integrals(
        self, core_value: float, one_body: np.ndarray, two_body: np.ndarray, norb: int
    ):
        """Set integrals from PySCF.

        Parameters
        ----------
        core_value : float
            the core integral
        one_body : np.ndarray
            the one body integrals
        two_body : np.ndarray
            the two body integrals
        norb : int
            number of orbitals, e.g. the shape of one and two body integrals
        """
        self._integral_map.fill_from_pyscf(core_value, one_body, two_body, norb)

    def init_dmrg(self, checkpoint: str, norb: int, nelec: int, spin: int):
        """Initialize DMRG object.

        Parameters
        ----------
        checkpoint : str
            Path to the checkpoint file
        norb : int
            number of orbitals
        nelec : int
            number of electrons
        spin : int
            Total spin of the system (2S)
        """
        self._energy = 0.0
        self._parameters.set_system(norb, nelec, spin)
        print(checkpoint)
        self._parameters.set_checkpoint_path(checkpoint)
        self._dmrg.set_parameters(self._parameters)
        self._dmrg.set_integrals(self._integral_map)
        # self._dmrg.run()

    def get_ci_coefficient(self, determinant_string: str) -> float:
        """Get CI coefficient from determinant string.

        Parameters
        ----------
        determinant_string : str
            a qcmaquis compatible determinant string

        Returns
        -------
        ci_coeff : float
            The corresponding ci coefficient
        """
        return self._dmrg.get_ci_coefficient(determinant_string)

    def get_singles_and_doubles(
        self, nocc: int, norb: int
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Get all singles and doubles coefficients in spinorbital basis with
        alpha and beta orbitals interleaved.
        TODO: Signs are not used and thus phase factor don't match PySCF ones

        Parameters
        ----------
        nocc : int
            number of occupied orbitals
        norb : int
            number of orbitals

        Returns
        -------
        coeff_hf : float
            coefficient of mean field determinant
        singles : np.ndarray
            coefficients of singly excited determinants
        doubles : np.ndarray
            coefficients of doubly excited determinants
        """

        nvir = norb - nocc
        hf_string, sign = make_ref(nocc, norb)
        coeff_hf = self._dmrg.get_ci_coefficient(hf_string).real
        print(hf_string, coeff_hf)
        singles = np.zeros((nocc * 2, nvir * 2))
        for i in range(nocc):
            for a in range(nvir):
                singles_aa_string, sign_aa = make_singles_aa(nocc, norb, i, a)
                coeff_aa = self._dmrg.get_ci_coefficient(singles_aa_string)
                singles_bb_string, sign_bb = make_singles_bb(nocc, norb, i, a)
                coeff_bb = self._dmrg.get_ci_coefficient(singles_bb_string)
                singles[i * 2, a * 2] = coeff_aa.real
                singles[i * 2 + 1, a * 2 + 1] = coeff_bb.real

        doubles = np.zeros((nocc * 2, nocc * 2, nvir * 2, nvir * 2))
        for i in range(nocc):
            for j in range(nocc):
                for a in range(nvir):
                    for b in range(nvir):
                        if nocc > 1 and nvir > 1 and i != j and a != b:
                            doubles_aa_string, sign_aa = make_doubles_aa(
                                nocc, norb, i, j, a, b
                            )
                            coeff_aa = self._dmrg.get_ci_coefficient(doubles_aa_string)
                            doubles_bb_string, sign_bb = make_doubles_bb(
                                nocc, norb, i, j, a, b
                            )
                            coeff_bb = self._dmrg.get_ci_coefficient(doubles_bb_string)
                            doubles[i * 2, j * 2, a * 2, b * 2] = coeff_aa.real
                            doubles[i * 2 + 1, j * 2 + 1, a * 2 + 1, b * 2 + 1] = (
                                coeff_bb.real
                            )
                        doubles_ab_string, sign_ab = make_doubles_ab(
                            nocc, norb, i, j, a, b
                        )
                        coeff_ab = self._dmrg.get_ci_coefficient(doubles_ab_string)
                        doubles[i * 2, j * 2 + 1, a * 2, b * 2 + 1] = coeff_ab.real
                        doubles[i * 2 + 1, j * 2, a * 2 + 1, b * 2] = coeff_ab.real
        return coeff_hf, singles, doubles
    
    def analyze_results(self, measurements):
            """ Analyze Results
            Note
            ----
            Analyze autocorrelation and spectrum data based on the measurements specified.
            """
            import matplotlib.pyplot as plt
            resultsfile = self._parameters.get_result_path()
            h5pyfile = h5py.File(resultsfile)
            nsweeps = self._parameters.get("nsweeps")
            time_units = self._parameters.get("time_units")
            time_step = self._parameters.get("time_step")
            
            if "Autocorrelation" in self._parameters.get("ALWAYS_MEASURE"):
                autocorrelation = np.zeros((nsweeps, 2), dtype=float)
                for idx in range(nsweeps):
                    autocorrelation[idx] = h5pyfile['spectrum']['iteration'][str(idx)]['results']['Autocorrelation']['mean']['value'][0]
                autocorrelation_complex = autocorrelation[:, 0] + 1j * autocorrelation[:, 1]
                time_axis = np.linspace(0, nsweeps, nsweeps) * time_step
                fig, ax = plt.subplots(figsize=(12, 6), dpi=200)
                ax.plot(time_axis, autocorrelation[:,0], linewidth=2, label='Real part')
                ax.plot(time_axis, autocorrelation[:,1], linewidth=2, label='Imaginary part')
                ax.set_xlabel(f'Time / {time_units}', fontsize=20)
                ax.set_ylabel('C(t)', fontsize=20)
                ax.tick_params(axis='both', labelsize=15)
                ax.set_ylim(-1, 1)
                ax.legend(fontsize=15)
                fig.savefig("autocorrelation.png", dpi=200)
                """
                Calculate spectrum for autocorrelation function
                """
                data_pts = 10_000  # Points for FFT
                delta_t = time_step * (1.0E-15 if time_units == "fs" else 1.0E-18 if time_units == "as" else 1.0)
                # Compute spectrum
                spectrum = np.fft.hfft(autocorrelation_complex, n=data_pts)
                frequencies = np.fft.fftshift(np.fft.fftfreq(data_pts, d=time_step * delta_t)) / 3e10
                spectrum = np.fft.fftshift(spectrum)
                # Plot spectrum
                fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
                ax.set_title("Absorption Spectrum", fontsize=15)
                ax.plot(frequencies, np.abs(spectrum) / np.max(np.abs(spectrum)))
                ax.set_xlabel(r'Energy / $\text{cm}^{-1}$', fontsize=20)
                ax.set_ylabel('Intensity / Arbitrary units', fontsize=20)
                ax.tick_params(axis='both', labelsize=15)
                fig.savefig("spectrum.png", dpi=200)
            
            if ("PopulationState" in self._parameters.get("ALWAYS_MEASURE")):
                if self._parameters.get("MODEL") == "excitonic":
                    nstates = self._parameters.get("vibronic_num_molecules")
                elif self._parameters.get("MODEL") == "vibronic":
                    nstates = self._parameters.get("vibronic_num_elestates")
                pop = np.zeros((nstates, nsweeps), dtype=float)
                for sweep_idx in range(nsweeps):
                    for ele_idx in range(nstates):
                        a = h5pyfile['spectrum']['iteration'][str(sweep_idx)]['results']['PopulationState'+str(ele_idx)]['mean']['value'][0]
                        pop[ele_idx, sweep_idx] = a[0,0]
                fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
                ax.set_title("Population Dynamics")
                for ele_idx in range(nstates):
                    ax.plot(time_axis, pop[ele_idx,:], linewidth=2, label= f"{ele_idx}")
                ax.set_xlabel(f'Time / {time_units}', fontsize=20)
                ax.set_ylabel('Population', fontsize=20)
                ax.tick_params(axis='both', labelsize=15)
                ax.set_ylim(0, 1)
                ax.tick_params(axis='both', labelsize=15)
                ax.legend(title="Electronic State", title_fontsize=15,fontsize=15)
                fig.savefig("populations.png")

            else:
                raise ValueError("Invalid Measurements List")


def unpack_1rdm_dense(
    maquis_rdm1: Tuple[Any, Any], norb: int, is_complex: bool = False
) -> np.ndarray:
    """Convert QCMaquis sparse 1-RDM tuple (indices, values) to dense matrix."""
    dtype = np.complex128 if is_complex else np.float64
    dm1 = np.zeros((norb, norb), dtype=dtype)
    for idx, val in zip(maquis_rdm1[0], maquis_rdm1[1]):
        p, q = int(idx[0]), int(idx[1])
        if 0 <= p < norb and 0 <= q < norb:
            dm1[p, q] = val
            if p != q:
                dm1[q, p] = np.conjugate(val) if is_complex else val
    return dm1


def unpack_2rdm_dense_chemist(
    maquis_rdm2: Tuple[Any, Any], norb: int, is_relativistic: bool = False
) -> np.ndarray:
    """Convert QCMaquis sparse 2-RDM tuple to dense chemist (p,q|r,s) tensor."""
    dtype = np.complex128 if is_relativistic else np.float64
    dm2 = np.zeros((norb, norb, norb, norb), dtype=dtype)
    for idx, val in zip(maquis_rdm2[0], maquis_rdm2[1]):
        p, q, r, s = int(idx[0]), int(idx[1]), int(idx[2]), int(idx[3])
        if not (0 <= p < norb and 0 <= q < norb and 0 <= r < norb and 0 <= s < norb):
            continue
        if is_relativistic:
            vc = np.conjugate(val)
            dm2[p, q, r, s] = val
            dm2[r, s, p, q] = val
            dm2[r, q, p, s] = -val
            dm2[p, s, r, q] = -val
            dm2[q, p, s, r] = vc
            dm2[s, r, q, p] = vc
            dm2[s, p, q, r] = -vc
            dm2[q, r, s, p] = -vc
        else:
            # QCMaquis measures one representative of the four equal elements
            # <p+ q+ r s> = <q+ p+ s r> = <r+ s+ p q> = <s+ r+ q p> of the
            # spin-summed 2-RDM; <p+ q+ r s> belongs to chemist (p,s|q,r). Nothing
            # else is implied: the pair that also swaps r and s only agrees for
            # two-electron singlets.
            dm2[p, s, q, r] = val
            dm2[q, r, p, s] = val
            dm2[s, p, r, q] = val
            dm2[r, q, s, p] = val
    return dm2
