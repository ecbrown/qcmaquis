from enum import Enum
from typing import Any, Dict, Tuple

# pylint: disable=import-error
from _dmrg import DmrgParameters

# pylint: enable=import-error


class GASRestrictionError(NotImplementedError):
    """A GAS occupation restriction was asked for, which QCMaquis does not apply."""


GAS_REFUSAL = (
    "GAS occupation restrictions are refused: the sweeps do not apply them, so a run with more than one "
    "GAS subspace gave the result of the unrestricted active space. Use one subspace."
)


def refuse_gas_restriction(n_gas: int) -> None:
    """Raise GASRestrictionError for more than one GAS subspace."""
    if n_gas > 1:
        raise GASRestrictionError(GAS_REFUSAL)


class ExcitedStates(Enum):
    """Store excited state methods.

    Attributes
    ----------
    NO
    ORTHO
    FEAST
    """
    NO = "no"
    """Disable excited states"""
    ORTHO = "ortho"
    """Optimize excited states with ortho"""
    FEAST = "feast"
    """Optimize excited states with FEAST"""


class ParametersWrapper:
    """Wrapper for DmrgParameters Python Interface.

    Attributes
    ----------
    _parameters : DmrgParameters
        dmrg parameters map
    _parameter_dict: Dict[str, Any]
        for reference, same as dmrg parameters but native python
    _checkpoint_path : str, default = "checkpoint_gs"
        name and path to store the checkpoint file.
    _results_path : str, default = "results_file.h5"
        name and path to store the results file.
    _excited_state_name : str
        name for excited states checkpoint files.
    _elec_states : int
        number of electronic states. Needed for vibronic calculations.
    _vib_modes : int
        number of vibrational modes. Needed for vibrational and vibronic calculations.
    _num_basis : str
        number of basis functions per vibrational mode. Needed for vibrational calculations.
    """

    __slots__ = (
        "_parameters",
        "_parameter_dict",
        "_checkpoint_path",
        "_results_path",
        "_excited_state_name",
        "_storage_dir",
        "_TimeEvolution",
        "_elec_states",
        "_vib_modes",
        "_num_basis",
    )

    def __init__(self, set_defaults: bool = True, model: str = "elec", **kwargs) -> None:
        """Constructor.

        Parameters
        ----------
        set_defaults : bool, default = True
            disable default parameters and use empty parameters
        """
        self._parameters = DmrgParameters()
        """dmrg parameters map"""
        self._parameter_dict: Dict[str, Any] = {}
        """for reference, same as dmrg parameters but native python"""
        self._checkpoint_path: str = "checkpoint_gs.h5"
        """name and path to store the checkpoint file."""
        self._results_path: str = "results_file.h5"
        """name and path to store the results file."""
        self._storage_dir: str = "qcmaquis_storage_dir"
        """name and path to store the results file."""
        self._excited_state_name: str = self._checkpoint_path[:-3] + "ex0"
        """name for excited states checkpoint files."""
        self._TimeEvolution = False
        """boolean for enabling time evolution"""

        if model == "elec" and set_defaults:
            """sets defaults for electronic DMRG."""
            self._set_electronic()

        if model == "vibronic" and set_defaults:
            """sets parameters for vibronic calculations."""
            self._elec_states = kwargs.get('elec_states', None)
            self._vib_modes = kwargs.get('vib_modes', None)
            self._set_vibronic()

        if model == "vibrational" and set_defaults:
            """sets parameters for vDMRG with the n-mode model."""
            self._vib_modes = kwargs.get("vib_modes")
            self._num_basis = kwargs.get("num_basis")
            self._set_vibrational()

    def set_storage_dir(self, path: str):
        """Set path and name of storagedir.

        Parameters
        ----------
        path : str
            the path
        """
        self._storage_dir = path
        self.set("storagedir", path)

    def get_result_path(self) -> str:
        """Return current result path.

        Returns
        -------
        self.result_path : str
            Path to the result file
        """
        return self._results_path

    def set_result_path(self, path: str):
        """Set path and name to checkpoint file.

        Parameters
        ----------
        path : str
            the path
        """
        if not path.endswith(".h5"):
            path += ".h5"
            # raise ValueError("result_path has to point to <.h5> file")
        self._results_path = path
        self.set("resultfile", path, verbose=False)

    def get_checkpoint_path(self) -> str:
        """Return current checkpoint path.

        Returns
        -------
        self.checkpoint_path : str
            Path to the checkpoint file
        """
        return self._checkpoint_path

    def set_checkpoint_path(self, path: str):
        """Set path and name to checkpoint file.

        Parameters
        ----------
        path : str
            the path
        """
        if not path.endswith(".h5"):
            path += ".h5"
        self._checkpoint_path = path
        self.set("chkpfile", self._checkpoint_path, verbose=False)

    def _set_electronic(self):
        """Set default parameters.

        Note
        ----
        "MODEL" = "quantum_chemistry"
        "init_type" = "default"
        "irrep" = 0
        "nsweeps" = 100
        "max_bond_dimension" = 250
        "optimization" = "twosite"
        "conv_thresh" = 1e-6
        "symmetry" = "su2u1pg"
        "CONSERVED_QUANTUMNUMBERS" = "Nup,Ndown"
        "lattice_library" = "coded"
        "model_library" = "coded"
        "LATTICE" = "orbitals"

        "integrals" are set one arbitrary entry, since QcMaquis requires this keyword to be set.
        However it's not used anywhere, since we update the integral map later anyways.
        """
        self.set("MODEL", "quantum_chemistry")
        self.set("init_type", "default")
        self.set("irrep", 0)
        self.set("nsweeps", 100)
        self.set("max_bond_dimension", 250)
        self.set("optimization", "twosite")
        self.set("conv_thresh", 1e-6)
        self.set("symmetry", "su2u1pg")
        self.set("CONSERVED_QUANTUMNUMBERS", "Nup,Ndown")
        self.set("lattice_library", "coded")
        self.set("model_library", "coded")
        self.set("LATTICE", "orbitals")

        # dummy parameters for qcmaquis
        # dmrg requires integrals, integrals_binary or integrals_file to be set
        # already in constructor
        # Here we update the integrals later anyways with a new integral map
        self.set("integrals", "   0.00000000000              1     1     1     1")

    def _set_evolve(self, t_tstep, n_steps, t_units):
        """Set default TD parameters"""

        self.set("time_step", t_tstep)
        self.set("nsweeps", n_steps)
        self.set("time_units", t_units)
        self.set("optimization", "twosite")
        self.set("imaginary_time", "no")
        self.set("TD_backpropagation", "yes")
        self.set("TD_noise", "no")
        self.set("measure_each", 1)
        self.set("conv_thresh", -1)
        self.set("COMPLEX", 1)
        self.set("propagator_maxiter", 40)
        self.set("propagator_accuracy", 1.0e-10)
        self.set("MEASURE[Autocorrelation]", 1)
        if "ALWAYS_MEASURE" not in self.get_parameters_dict():
            self.set("ALWAYS_MEASURE", "Autocorrelation")



    def _set_defaults_vibrational(self):
        """Set default parameters for vibrational optimizations
        
        Note
        ----
        "conv_thresh" is set lower, as the integral files for vibrational calculations
        we use are most often in units of cm-1. Therefore, for vibrational structure 
        calculations an accurace of 1e-3 cm-1 is satisfactory most of the time.
        """

        self.set("conv_thresh", "1e-3")
        self.set("optimization", "twosite")
        self.set("lattice_library", "coded")
        self.set("model_library", "coded")
        self.set("ngrowsweeps", 2)
        self.set("nmainsweeps", 3)
        self.set("alpha_initial", 1.0e-9)
        self.set("alpha_main", 1.0e-10)
        self.set("alpha_final", 0)
        self.set("truncation_initial", 1.0e-8)
        self.set("truncation_final", 1.0e-10)
        self.set("eigensolver", "IETL_JCD")
        self.set("integral_cutoff", 1.0e-8)

    def _set_vibronic(self):
        """Set parameters for vibronic calculations
        
        Note
        ----
        Sets parameters needed for vibronic DMRG calculations.
        """
        self.set("vibronic_num_elestates", self._elec_states)
        self.set("vibronic_num_vibmodes", self._vib_modes)
        self.set("L", self._elec_states+self._vib_modes)
        self.set("Nmax", 6)
        self.set("symmetry", "u1")
        self.set("MODEL", "vibronic")
        self.set("LATTICE", "vibronic lattice")
        self.set("hamiltonian_units", "cm-1")
        self.set_result_path("results_vibronic.h5")

    def _set_vibrational(self):
        """

        Note
        ----
        Sets the parameters for a vDMRG calculation with the n-mode
        vibrational model.
        """
        self.set("nmode_num_basis", self._num_basis)
        self.set("nmode_num_modes", self._vib_modes)
        self.set("L", sum(int(idx) for idx in self._num_basis.split(",")))
        self.set("symmetry", "nu1")
        self.set("MODEL", "nmode")
        self.set("LATTICE", "nmode lattice")
        self.set("hamiltonian_units", "cm-1")
        self.set_result_path("results_vibrational.h5")
        
    def _make_site_types(self, n_orbitals: int):
        """Generate the string for site types.

        Parameters
        ----------
        n_orbitals : int
            the number of orbitals

        Note
        ----
        Only implemented for C1 symmetry yet.
        """
        if self._parameter_dict["irrep"] != 0:
            raise ValueError("irrep was changed, and this function is only implemented for irrep = 0")

        site_types = ""
        for _ in range(n_orbitals):
            site_types += "0,"
        self.set("site_types", site_types[:-1])

    def set_transcorrelation_values(self):
        """Defaults to transcorrelated Hamiltonian.

        Note
        ----
        "simulation_type" = "TD"
        "transcorrelated_hamiltonian" = "yes"
        "propagator_accuracy" = 1.0E-10
        "propagator_maxiter" = 10
        "hamiltonian_units" = "Hartree"
        "time_units" = "fs"
        "imaginary_time" = "yes"
        "TD_backpropagation" = "no"
        "symmetry" = "2u1"
        "nsweeps" = 10
        "time_step" = 0.2
        """

        self.set("simulation_type", "TD")
        self.set("transcorrelated_hamiltonian", "yes")
        self.set("propagator_accuracy", 1.0E-10)
        self.set("propagator_maxiter", 10)
        self.set("hamiltonian_units", "Hartree")
        self.set("time_units", "fs")
        self.set("imaginary_time", "yes")
        self.set("TD_backpropagation", "no")
        self.set("symmetry", "2u1")
        self.set("nsweeps", 10)
        self.set("time_step", 0.2)
        # self.set("delta_t", 0.02)
        # self.set("COMPLEX", True)

    def set_excited_states_feast(self, energy_window: Tuple[float, float], n_states: int = 2):
        """Set FEAST parameters.

        Parameters
        ----------
        energy_window: Tuple[float, float]
            the energy window
        n_states: int, default = 2
            the number of states within this window

        Note
        ----
        The number of states should always be larger than the required number of states.
        "feast_emin" = energy_window[0]
        "feast_emax" = energy_window[1]
        "feast_num_states" = n_states
        "feast_num_points" = 8
        """
        if energy_window[0] > energy_window[1]:
            raise ValueError("The energy window must be set as (<e_min>, <e_max>)")

        self.set("COMPLEX", True)
        self.set("feast_emin", energy_window[0])
        self.set("feast_emax", energy_window[1])
        self.set("feast_num_states", n_states)
        self.set("feast_max_iter", 0)
        self.set("feast_num_points", 8)

    def set_excited_states_ortho(self, n_excited_states: int):
        """Set Ortho States.

        Parameters
        ----------
        n_excited_states : int
            the number of states to be evaluated with ortho

        Note
        ----
        this funciton update the _checkpoint_path to the checkpoint file of the current state.
        "chkpfile" = self._checkpoint_path
        "chkpfile" = self._excited_state_name[:-1] + n_excited_states
        "n_ortho_states" = n_excited_states
        "ortho_states" = self._checkpoint_path
        """
        if n_excited_states == 0:
            self.set("chkpfile", self._checkpoint_path)
        else:
            self.set("chkpfile", self._excited_state_name[:-1] + str(n_excited_states))
            self.set("n_ortho_states", n_excited_states, verbose=False)
            self.set("ortho_states", self._checkpoint_path, verbose=False)
            self._checkpoint_path =\
                self._checkpoint_path + "," + self._excited_state_name[:-1] + str(n_excited_states)

    def set_orbital_optimization(self):
        """Set Orbital optimization parameters.

        Note
        ----
        Even though the parameters are set to measure the 1 and 2rdm,
        qcmaquis still has to perform the measurement.
        "MEASURE[1rdm]" = True
        "MEASURE[2rdm]" = True
        """
        self.set("MEASURE[1rdm]", True)
        self.set("MEASURE[2rdm]", True)

    def set_entropies(self):
        """Set Entropy parameters.

        Note
        ----
        Even though the parameters are set to measure the entropies
        qcmaquis still has to perform the measurement.
        "MEASURE[ChemEntropy]" = True
        """
        self.set("MEASURE[ChemEntropy]", True)

    def set_gas_subspaces(
        self,
        gas_spaces: Any,
        gas_min: Any,
        gas_max: Any,
        gas_mode: str = "subspace",
        inter_gas_rotations: bool = True,
    ):
        """Configure the GAS subspace of the active space.

        Only one subspace is accepted: the sweeps apply no occupation restrictions, so more than one
        raises GASRestrictionError.
        """
        spaces = [int(x) for x in gas_spaces]
        gmin = [int(x) for x in gas_min]
        gmax = [int(x) for x in gas_max]
        n_gas = len(spaces)
        if n_gas < 1 or n_gas > 8:
            raise ValueError(f"N_GAS must be in [1, 8], got {n_gas}")
        refuse_gas_restriction(n_gas)
        if len(gmin) != n_gas or len(gmax) != n_gas:
            raise ValueError("gas_min and gas_max lengths must match gas_spaces")
        if gas_mode not in ("subspace", "cumulative"):
            raise ValueError(f"Unsupported gas_mode: {gas_mode}")
        for idx, (ns, lo, hi) in enumerate(zip(spaces, gmin, gmax)):
            if ns <= 0:
                raise ValueError(f"GAS subspace {idx} must have >= 1 orbital")
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid bounds ({lo}, {hi}) in GAS subspace {idx}")
        self.set("n_gas", n_gas)
        self.set("gas_spaces", ",".join(str(x) for x in spaces))
        self.set("gas_min", ",".join(str(x) for x in gmin))
        self.set("gas_max", ",".join(str(x) for x in gmax))
        self.set("gas_mode", gas_mode)
        self.set("gas_inter_rotations", bool(inter_gas_rotations))

    def set_state_average(self, n_states: int, weights: Any = None):
        """Configure state-averaged multi-root optimization."""
        n_st = int(n_states)
        if n_st < 1:
            raise ValueError("n_states must be >= 1")
        if weights is None:
            w = [1.0 / n_st] * n_st
        else:
            w = [float(x) for x in weights]
            if len(w) != n_st:
                raise ValueError("weights length must equal n_states")
            wsum = sum(w)
            if wsum <= 0.0:
                raise ValueError("Sum of state-average weights must be > 0")
            w = [x / wsum for x in w]
        self.set("sa_nstates", n_st)
        self.set("sa_weights", ",".join(f"{x:.16g}" for x in w))

    def set_prebo_species(
        self,
        particles: Any,
        fermion_or_boson: Any,
        orbitals: Any,
        initial_state: Any,
        symbols: Any = None,
    ):
        """Configure PreBO multicomponent species vectors (e-, H+, D+, T+, e+, mu-)."""
        p_vec = [int(x) for x in particles]
        fb_vec = [int(x) for x in fermion_or_boson]
        orb_vec = [int(x) for x in orbitals]
        ini_vec = [int(x) for x in initial_state]
        if not (len(p_vec) == len(fb_vec) == len(orb_vec) >= 1):
            raise ValueError("PreBO species vectors must share identical non-empty length")
        self.set("MODEL", "PreBO")
        self.set("symmetry", "nu1")
        self.set("PreBO_ParticleTypeVector", " ".join(str(x) for x in p_vec))
        self.set("PreBO_FermionOrBosonVector", " ".join(str(x) for x in fb_vec))
        self.set("PreBO_OrbitalVector", " ".join(str(x) for x in orb_vec))
        self.set("PreBO_InitialStateVector", " ".join(str(x) for x in ini_vec))
        if symbols is not None:
            sym_list = [str(s).strip() for s in symbols]
            if len(sym_list) != len(p_vec):
                raise ValueError("PreBO_SpeciesSymbols length must match species count")
            self.set("PreBO_SpeciesSymbols", ",".join(sym_list))

    def set_prebo_gas_subspaces(
        self,
        species_gas_spaces: Any,
        species_gas_min: Any,
        species_gas_max: Any,
        *,
        gas_mode: str = "subspace",
        inter_gas_rotations: bool = True,
    ):
        """Configure the GAS subspace of each species for PreBO-DMRG.

        Only one subspace per species is accepted: more raises GASRestrictionError.
        """
        n_sp = len(species_gas_spaces)
        if not (n_sp == len(species_gas_min) == len(species_gas_max) >= 1):
            raise ValueError("Per-species GAS lists must share identical non-empty length")
        if gas_mode not in ("subspace", "cumulative"):
            raise ValueError(f"Unsupported PreBO_GAS_mode: {gas_mode}")
        ngas_list = []
        sp_strs = []
        min_strs = []
        max_strs = []
        for s_idx, (sp_s, lo_s, hi_s) in enumerate(
            zip(species_gas_spaces, species_gas_min, species_gas_max)
        ):
            sp_i = [int(x) for x in sp_s]
            lo_i = [int(x) for x in lo_s]
            hi_i = [int(x) for x in hi_s]
            ng = len(sp_i)
            if ng < 1 or ng > 8:
                raise ValueError(f"Species {s_idx}: N_GAS must be in [1, 8], got {ng}")
            refuse_gas_restriction(ng)
            if len(lo_i) != ng or len(hi_i) != ng:
                raise ValueError(f"Species {s_idx}: min/max length must equal N_GAS")
            for g, (ns, lo, hi) in enumerate(zip(sp_i, lo_i, hi_i)):
                if ns <= 0 or lo < 0 or hi < lo:
                    raise ValueError(
                        f"Species {s_idx} GAS {g}: invalid (ns={ns}, lo={lo}, hi={hi})"
                    )
            ngas_list.append(str(ng))
            sp_strs.append(",".join(str(x) for x in sp_i))
            min_strs.append(",".join(str(x) for x in lo_i))
            max_strs.append(",".join(str(x) for x in hi_i))
        self.set("PreBO_GAS_n_gas", ",".join(ngas_list))
        self.set("PreBO_GAS_spaces", ";".join(sp_strs))
        self.set("PreBO_GAS_min", ";".join(min_strs))
        self.set("PreBO_GAS_max", ";".join(max_strs))
        self.set("PreBO_GAS_mode", gas_mode)
        self.set("PreBO_GAS_inter_rotations", bool(inter_gas_rotations))

    def set_system(self, n_orbitals: int, n_electrons: int, spin: int = 0):
        """Set system specifics.

        Parameters
        ----------
        n_orbitals : int
            number of orbitals
        n_electrons : int
            number of electrons
        spin : int, default = 0
            spin of the system
        """
        # number of "3"s in det string
        self.set("u1_total_charge1", int((n_electrons - spin) / 2) + int(spin))
        # number of "2"s in det string
        self.set("u1_total_charge2", int((n_electrons - spin) / 2))
        self.set("spin", spin)
        self.set("nelec", n_electrons)
        self.set("L", n_orbitals)

        if n_orbitals > 50 and self._storage_dir:
            print("More than 50 orbitals detected")
            print(f"Dumping boundaries to {self._storage_dir}")
            print("If you want to disable automatic dumping, call <dmrg_object>.parameter.disable_storage_dir()")
            self.set("storagedir", self._storage_dir, verbose=False)

        self._make_hf_occupation(n_orbitals, n_electrons, spin)
        self._make_site_types(n_orbitals)

    def set_integral_file(self, integral_file: str):
        """Set integral_file.

        Parameters
        ----------
        integral_file : str
            path to fcidump
        """
        self.erase("integrals", verbose=False)
        self.set("integral_file", integral_file)

    def _make_hf_occupation(self, n_orbitals: int, n_electrons: int, spin: int = 0):
        """Make Hf occupation (honoring GAS constraints when n_gas > 1)."""
        n_gas = int(self._parameter_dict.get("n_gas", 1) or 1)
        if n_gas > 1 and "gas_spaces" in self._parameter_dict:
            spaces = [int(x) for x in str(self._parameter_dict["gas_spaces"]).split(",") if x.strip()]
            gmin = [int(x) for x in str(self._parameter_dict["gas_min"]).split(",") if x.strip()]
            gmax = [int(x) for x in str(self._parameter_dict["gas_max"]).split(",") if x.strip()]
            mode = str(self._parameter_dict.get("gas_mode", "subspace"))
            is_rel = str(self._parameter_dict.get("symmetry", "")) == "u1dg"
            max_site = 1 if is_rel else 2
            if sum(spaces) != n_orbitals:
                raise ValueError(f"Sum of gas_spaces ({sum(spaces)}) != n_orbitals ({n_orbitals})")
            sub_min = []
            sub_max = []
            for idx, (ns, lo, hi) in enumerate(zip(spaces, gmin, gmax)):
                if mode == "cumulative":
                    p_lo = gmin[idx - 1] if idx > 0 else 0
                    p_hi = gmax[idx - 1] if idx > 0 else 0
                    sub_min.append(max(0, lo - p_hi))
                    sub_max.append(min(max_site * ns, hi - p_lo))
                else:
                    sub_min.append(lo)
                    sub_max.append(min(max_site * ns, hi))
            sub_n = list(sub_min)
            rem = n_electrons - sum(sub_n)
            if rem < 0:
                raise ValueError("Total electrons below sum of GAS minima")
            for idx in range(len(spaces)):
                add = min(rem, sub_max[idx] - sub_n[idx])
                sub_n[idx] += add
                rem -= add
            if rem != 0:
                raise ValueError("Total electrons exceed GAS maxima")
            occ_e = []
            for ns, cnt in zip(spaces, sub_n):
                left = cnt
                for _ in range(ns):
                    put = min(max_site, left)
                    occ_e.append(put)
                    left -= put
            if is_rel:
                codes = ["2" if e > 0 else "1" for e in occ_e]
                self.set("hf_occ", ",".join(codes))
                return
            up_rem = int((n_electrons + spin) // 2)
            dn_rem = int((n_electrons - spin) // 2)
            codes = ["1"] * n_orbitals
            for i, e in enumerate(occ_e):
                if e == 2:
                    codes[i] = "4"
                    up_rem -= 1
                    dn_rem -= 1
            for i, e in enumerate(occ_e):
                if e == 1:
                    if up_rem > 0:
                        codes[i] = "3"
                        up_rem -= 1
                    else:
                        codes[i] = "2"
                        dn_rem -= 1
            self.set("hf_occ", ",".join(codes))
            return

        doubly_occupied_electrons = n_electrons - spin
        singly_occupied_electrons = spin
        assert doubly_occupied_electrons % 2 == 0

        occupation = ""
        for _ in range(n_orbitals):
            if doubly_occupied_electrons > 0:
                occupation += "4,"
                doubly_occupied_electrons -= 2
            elif singly_occupied_electrons > 0:
                occupation += "3,"
                singly_occupied_electrons -= 1
            else:
                occupation += "1,"
        self.set("hf_occ", occupation[:-1])

    def get(self, parameter_name: str) -> Any:
        """Set any parameter in DmrgParameters.

        Parameters
        ----------
        parameter_name : str
            name of the parameter
        verbose : bool, default = True
            verbosity option

        Returns
        -------
        prameter_val : Any
            value of the parameter
        """
        if parameter_name in self._parameter_dict:
            return self._parameter_dict[parameter_name]
        return None

    def set(self, parameter_name: str, parameter_value: Any, verbose: bool = True):
        """Set any parameter in DmrgParameters.

        Parameters
        ----------
        parameter_name : str
            name of the parameter
        parameter_value : Any
            value of the parameter
        verbose : bool, default = True
            verbosity option
        """
        if parameter_name in self._parameter_dict and verbose is True:
            if self._parameter_dict[parameter_name] != parameter_value:
                message = f"{parameter_name} already set with value"
                message += f" {self._parameter_dict[parameter_name]}; new value {parameter_value}"
                print(message)

        self._parameter_dict[parameter_name] = parameter_value
        self._parameters.set(parameter_name, parameter_value)

    def erase(self, parameter_name: str, verbose: bool = True):
        """Erase any parameter from DmrgParameters.

        Parameters
        ----------
        parameter_name : str
            name of the parameter
        verbose : bool, default = True
            verbosity option
        """
        if verbose is True:
            message = f"{parameter_name} will be removed"
            print(message)

        if parameter_name in self._parameter_dict:
            del self._parameter_dict[parameter_name]

        self._parameters.erase(parameter_name)

    def copy(self) -> "ParametersWrapper":
        """A wrapper with the same settings that can be changed without changing this one."""
        other = ParametersWrapper(set_defaults=False)
        for name, value in self._parameter_dict.items():
            other.set(name, value, verbose=False)
        for name in self.__slots__:
            if name not in ("_parameters", "_parameter_dict") and hasattr(self, name):
                setattr(other, name, getattr(self, name))
        return other

    def get_parameters(self) -> DmrgParameters:
        """Get DmrgParameters  object.

        Return
        ------
        prameters : DmrgParameters
            the qcmaquis parameters binding
        """
        return self._parameters

    def get_parameters_dict(self) -> Dict[str, Any]:
        """Get dict with parameters.

        Return
        ------
        prameters : Dict[str, Any]
            all set parameters
        """
        return self._parameter_dict
