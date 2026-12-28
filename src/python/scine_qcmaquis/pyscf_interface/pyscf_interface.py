import os
import shutil
from sys import prefix
import tempfile

from typing import Any, List, Optional, Tuple, Union
from itertools import permutations

import numpy as np
import scipy.linalg
import pyscf

from scine_qcmaquis import QCMaquis
from scine_qcmaquis.dmrg_wrapper import ParametersWrapper
from scine_qcmaquis.maquis_dmrg import unpack_1rdm_dense, unpack_2rdm_dense_chemist


class DMRGSolver:
    """QCMaquis interface for pyscf.

    This interface allows qcmaquis to act as a fcisolver in pyscf.mcscf methods.

    TODO
    ----
    For MRPT higher order rdms are required, and the corresponding functions have
    to be implemented here, in order to work automatically by injection of this
    interface into pyscf.

    Attributes
    ----------
    mol : Any
    verbose : int
    orbsym : List[int]
    method : str
    n_states : Optional[int]
    fiedler : bool, default = False
    log : Any
    dmrg : Optional[QCMaquis]
    file_path : str
    measure_entropies : bool
    checkpoint_name : str
    results_name : str
    energy_threshold : float
    nsweeps : int
    bond_dim : int
    initial_truncation_thresh : float
    final_truncation_thresh : float
    """

    # pylint: disable=W0613
    def __init__(
        self,
        mol: Any,
        verbose: Optional[int] = None,
        fiedler: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize interface.

        Parameters
        ----------
        mol : Any
            pyscf molecule
        **kwargs : Any
            other potential arguments, but unused
        """
        # Pyscf stuff
        self.mol: Any = mol
        """Pyscf molecule"""
        self.verbose = verbose if verbose is not None else mol.verbose
        """Output verbosity"""
        self.orbsym: List[int] = []
        """Orbital symmetries"""
        self.log: Any = None
        """Pyscf logger."""

        # DMRG stuff
        self.method: str = "conventional"
        """DMRG method, e.g. conventional, ..."""
        self.n_states: Optional[int] = None
        """Number of states."""
        self.weights: Optional[List[float]] = None
        """State-average weights."""
        self.gas_spaces: Optional[List[int]] = None
        self.gas_min: Optional[List[int]] = None
        self.gas_max: Optional[List[int]] = None
        self.gas_mode: str = "subspace"
        self.inter_gas_rotations: bool = True
        self.root_energies: List[float] = []
        self.root_rdm1: List[np.ndarray] = []
        self.root_rdm2: List[np.ndarray] = []
        self.sa_rdm1: Optional[np.ndarray] = None
        self.sa_rdm2: Optional[np.ndarray] = None
        self.fiedler: bool = fiedler
        """Enable fiedler ordering"""

        # QCMaquis related stuff
        self.dmrg: Optional[QCMaquis] = None
        """QCMaquis python interface, will be set automatically."""
        self.file_path: str = tempfile.mkdtemp(prefix="QCM-", dir=os.getcwd())
        print(f"Workdir for calculation is {self.file_path}")
        """Path for qcmaquis dumps."""
        self.parameters = ParametersWrapper()
        """QCMaquis parameter handler"""

        # dont change this
        self._dmrgscf = False
        """Flag to indicate DMRGSCF, important for checkpoint files"""
        self._dmrgscf_checkpoint_name = "checkpoint_DMRGSCF.h5"
        """Name of DMRGSCF checkpoint file"""
        self._dmrgscf_results_name = "results_DMRGSCF.h5"
        """Name of DMRGSCF results file"""

        # self.measure_entropies: bool = False
        # """Enable measurements for s1, s2 and mut inf."""
        # self.orbital_optimization: bool = True
        # """Enable measurements for 1rdm and 2rdm"""
        # self.checkpoint_name: str = "qcmaquis_checkpoint.h5"
        # """Name of qcmaquis checkpoint."""
        # self.results_name: str = "qcmaquis_result_file.h5"
        # """Name of qcmaquis results file."""

        # DMRG parameters
        # self.energy_threshold: float = 1e-6
        # """Energy threshold."""
        # self.nsweeps: int = 100
        # """Max number of sweeps."""
        # self.bond_dim: int = 250
        # """Bond dimension."""
        # self.initial_truncation_thresh: float = 1e-16  # 1e-6
        # """Truncation threshold for first sweeps"""
        # self.final_truncation_thresh: float = 1e-16  # 1e-10
        # """Truncation threshold for final sweeps"""

        # Set other parameters directly through qcmaquis parameters
        # self.feast_window = None
        # self.feast_states = None
        # self.nroots = 1
        # self.stdout = mol.stdout

        # Do I need this?
        # self._keys = set(self.__dict__.keys())

    # pylint: enable =W0613

    def dump_flags(self, verbose: Optional[int] = None):
        """Log settings for pyscf logger.

        Parameters
        ----------
        verbose : Optional[int]
            pyscf verbosity
        """
        self.log = pyscf.lib.logger.new_logger(self, verbose)
        self.log.info("************** DMRGSolver flags **************")
        self.log.info("method           = %s", str(self.method))
        self.log.info("fiedler ordering = %s", str(self.fiedler))
        if self.file_path:
            self.log.info("checkpoint path  = %s", str(self.file_path))
            self.log.info(
                "checkpoint name  = %s", str(self.parameters._checkpoint_path)
            )
            self.log.info("results name     = %s", str(self.parameters._results_path))
            self.log.info("storage dir      = %s", str(self.parameters._storage_dir))
        else:
            self.log.info("skipping checkpoints")

        if self.n_states:
            self.log.info("Number of state  = %s", str(self.n_states))

    def _gen_rdm_permutations(self, n_particles: int, is_hermitian=True):
        """Generate all equivalent elements for n_particle-RDMs"""
        indices = []
        creators_original = [i for i in range(n_particles)]
        for creators in permutations(creators_original, n_particles):
            annhilators = tuple(
                [(i + n_particles) % (2 * n_particles) for i in creators]
            )
            indices.append(creators + annhilators)
            if is_hermitian:
                indices.append(annhilators + creators)

        return indices

    def _get_rdm1(self, norb: int) -> np.ndarray:
        """Getter for 1 rdm.

        Transforms qcmaquis 1 particle dm into pyscf compatible format.

        QCMaquis format: dm[p,q] = < p^+ q >
        PySCF format:    dm[p,q] = < q^+ p>

        Parameters
        ----------
        norb : int
            number of orbitals

        Returns
        -------
        rdm1 : np.ndarray
            1-particle reduced density matrix
        """
        # in case of feast there is no rdm
        try:
            if self.dmrg is not None:
                if self.verbose > 4:
                    # 2rdm
                    maquis_rdm1 = self.dmrg.get_one_rdm()
                else:
                    with pyscf.lib.capture_stdout() as stdout:
                        # 2rdm
                        maquis_rdm1 = self.dmrg.get_one_rdm()
            else:
                maquis_rdm1 = ([[0 for _ in range(2)]], [0])

        except RuntimeError:
            maquis_rdm1 = ([[0 for _ in range(2)]], [0])

        # convert 1 rdm from qcmaquis to pyscf format
        rdm2 = np.zeros((norb,) * 2)
        for i, vec in enumerate(maquis_rdm1[0]):
            for permutation in self._gen_rdm_permutations(1, True):
                rdm2[tuple(vec[i] for i in permutation)] = maquis_rdm1[1][i]
        rdm2 = rdm2.T
        return rdm2

    def _get_rdm2(self, norb: int) -> np.ndarray:
        """Getter for 2 rdm.

        Transforms qcmaquis 2 particle dm into pyscf compatible format.

        QCMaquis format: dm[p,r,...,s,q] = < p^+ r^+ ... s q >
        PySCF format:    dm[p,q,r,s,...] = < p^+ r^+ ... s q >

        Parameters
        ----------
        norb : int
            number of orbitals

        Returns
        -------
        rdm2 : np.ndarray
            2-particle reduced density matrix
        """
        # in case of feast there is no rdm
        try:
            if self.dmrg is not None:
                if self.verbose > 4:
                    # 2rdm
                    maquis_rdm2 = self.dmrg.get_two_rdm()
                else:
                    with pyscf.lib.capture_stdout() as stdout:
                        # 2rdm
                        maquis_rdm2 = self.dmrg.get_two_rdm()
            else:
                maquis_rdm2 = ([[0 for _ in range(4)]], [0])

        except RuntimeError:
            maquis_rdm2 = ([[0 for _ in range(4)]], [0])

        # convert 2 rdm from qcmaquis to pyscf format
        rdm2 = np.zeros((norb,) * 4)
        for i, vec in enumerate(maquis_rdm2[0]):
            for permutation in self._gen_rdm_permutations(2, True):
                rdm2[tuple(vec[i] for i in permutation)] = maquis_rdm2[1][i]
        rdm2 = rdm2.transpose(0, 3, 1, 2)
        return rdm2

    def _get_rdm3(self, norb: int) -> np.ndarray:
        """Getter for 3 rdm.

        Transforms qcmaquis 3 particle dm into pyscf compatible format.

        QCMaquis format: dm[p,r,...,s,q] = < p^+ r^+ ... s q >
        PySCF format:    dm[p,q,r,s,...] = < p^+ r^+ ... s q >

        Parameters
        ----------
        norb : int
            number of orbitals

        Returns
        -------
        rdm3 : np.ndarray
            3-particle reduced density matrix
        """
        # in case of feast there is no rdm
        try:
            if self.dmrg is not None:
                if self.verbose > 4:
                    # 3rdm
                    maquis_rdm3 = self.dmrg.get_three_rdm()
                else:
                    with pyscf.lib.capture_stdout() as stdout:
                        # 3rdm
                        maquis_rdm3 = self.dmrg.get_three_rdm()
            else:
                maquis_rdm3 = ([[0 for _ in range(6)]], [0])

        except RuntimeError:
            maquis_rdm3 = ([[0 for _ in range(6)]], [0])

        # convert 3 rdm from qcmaquis to pyscf format
        rdm3 = np.zeros((norb,) * 6)
        for i, vec in enumerate(maquis_rdm3[0]):
            for permutation in self._gen_rdm_permutations(3, True):
                rdm3[tuple(vec[i] for i in permutation)] = maquis_rdm3[1][i]

        rdm3 = rdm3.transpose(0, 5, 1, 4, 2, 3)
        return rdm3

    def _get_rdm4(self, norb: int) -> np.ndarray:
        """Getter for 4 rdm.

        Transforms qcmaquis 4 particle dm into pyscf compatible format.

        QCMaquis format: dm[p,r,...,s,q] = < p^+ r^+ ... s q >
        PySCF format:    dm[p,q,r,s,...] = < p^+ r^+ ... s q >

        Parameters
        ----------
        norb : int
            number of orbitals

        Returns
        -------
        rdm4 : np.ndarray
            4-particle reduced density matrix
        """
        # in case of feast there is no rdm
        try:
            if self.dmrg is not None:
                if self.verbose > 4:
                    # 4rdm
                    maquis_rdm4 = self.dmrg.get_four_rdm()
                else:
                    with pyscf.lib.capture_stdout() as stdout:
                        # 4rdm
                        maquis_rdm4 = self.dmrg.get_four_rdm()
            else:
                maquis_rdm4 = ([[0 for _ in range(8)]], [0])

        except RuntimeError:
            maquis_rdm4 = ([[0 for _ in range(8)]], [0])

        # convert 4 rdm from qcmaquis to pyscf format
        rdm4 = np.zeros((norb,) * 8)
        for i, vec in enumerate(maquis_rdm4[0]):
            for permutation in self._gen_rdm_permutations(4, True):
                rdm4[tuple(vec[i] for i in permutation)] = maquis_rdm4[1][i]

        rdm4 = rdm4.transpose(0, 7, 1, 6, 2, 5, 3, 4)
        return rdm4

    def _make_dm1234(
        self, norb: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dm1 = self._get_rdm1(norb)
        dm2 = self._get_rdm2(norb)
        dm3 = self._get_rdm3(norb)
        dm4 = self._get_rdm4(norb)
        return dm1, dm2, dm3, dm4

    # TODO: enable excited states
    def _set_excited_state_options(self):
        """Set excited state settings."""
        pass
        # Consistency with excited states
        # if self.n_states is None:
        #     pass
        # elif self.n_states >= 1:
        #     self.n_states = None

        # FEAST
        # if self.method.lower() == "feast":
        #     if self.feast_states is not None and self.feast_window is not None:
        #         self.dmrg.set_feast(self.feast_window, self.feast_states)
        #     else:
        #         raise ValueError("For a feast calculation a feast_window and feast_states")

        # ORTHO
        # if self.method.lower() == "ortho":
        #     if self.n_states is None:
        #         raise ValueError("For a feast calculation a feast_window and feast_states")

    def _check_spin(self, nelec: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
        """Check spin based on numpy electron definition.

        Parameters
        ----------
        nelec : Union[int, Tuple[int]]
            either number of electrons or number of alpha and beta electrons

        Returns
        -------
        nelec : int
            total number of electrons
        spin2 : int
            number of unpaired electrons (2S)
        """
        # check spin
        if isinstance(nelec, (int, np.integer)):
            spin2 = 0
        else:
            spin2 = nelec[0] - nelec[1]
            nelec = sum(nelec)

        return nelec, spin2

    def _get_energy(self) -> Union[float, List[float]]:
        """Get energy from interface.

        Returns
        -------
        energy: Union[float, List[float]]
            dmrg energy for each state
        """
        if self.dmrg is not None:
            energy = self.dmrg.get_energy()
            # convert complex to float
            # if self.method.lower() == "feast":
            #     for i, ener in enumerate(energy):
            #         energy[i] = ener.real
            return energy
        raise ValueError("Run DMRG before requesting energies")

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        """Kernel function for pyscf.

        Create the interface(at the moment integrals are required in order to
        initialize the interface) and run qcmaquis calculation.
        """

        # orbsym is unused
        self.orbsym = np.zeros(norb, np.int32)
        eri = pyscf.ao2mo.restore(1, eri, norb)

        # initialize qcmaquis
        self.dmrg = QCMaquis()
        # onerdm is required for pyscf
        self.parameters.set_orbital_optimization()
        if self.gas_spaces is not None and self.gas_min is not None and self.gas_max is not None:
            self.parameters.set_gas_subspaces(
                self.gas_spaces,
                self.gas_min,
                self.gas_max,
                gas_mode=self.gas_mode,
                inter_gas_rotations=self.inter_gas_rotations,
            )
        if self.n_states is not None and int(self.n_states) > 1:
            self.parameters.set_state_average(self.n_states, weights=self.weights)
        self.dmrg.replace_parameters(self.parameters)
        self.dmrg.set_integrals(ecore, h1e, eri, norb)
        # TODO: excited states are not supported yet
        self._set_excited_state_options()
        nelec, spin2 = self._check_spin(nelec)

        # Always run DMRG if no file path is set
        if not self.file_path:
            # make sure no chkpfile and result file is set
            self.parameters.erase("chkpfile", verbose=False)
            self.parameters.erase("resultfile", verbose=False)
            if self.verbose > 4:
                self.dmrg.run(
                    norb, nelec, spin2, n_states=self.n_states, fiedler=self.fiedler
                )
            else:
                with pyscf.lib.capture_stdout() as stdout:
                    self.dmrg.run(
                        norb, nelec, spin2, n_states=self.n_states, fiedler=self.fiedler
                    )

        else:
            self._check_file_path()
            cases = self.check_checkpoint_and_results_file()

            #
            if self._dmrgscf:
                self.dmrg.replace_parameters(self.parameters)
                if self.verbose > 4:
                    self.dmrg.run(
                        norb, nelec, spin2, n_states=self.n_states, fiedler=self.fiedler
                    )
                else:
                    with pyscf.lib.capture_stdout() as stdout:
                        self.dmrg.run(
                            norb,
                            nelec,
                            spin2,
                            n_states=self.n_states,
                            fiedler=self.fiedler,
                        )

            # load from checkpoint (but only DMRGCI)
            elif cases == "DMRGCI":
                self.parameters.erase("integrals")
                self.dmrg.replace_parameters(self.parameters)
                print(
                    f"""No DMRG calculation required. MPS is loaded from: {self.parameters.get_checkpoint_path()}"""
                )
                if self.verbose > 4:
                    self.dmrg.init_dmrg(
                        self.parameters.get_checkpoint_path(), norb, nelec, spin2
                    )

                else:
                    with pyscf.lib.capture_stdout() as stdout:
                        self.dmrg.init_dmrg(
                            self.parameters.get_checkpoint_path(), norb, nelec, spin2
                        )

            # cannot load DMRGSCF from checkpoint yet, so we just run dmrgscf from scratch
            elif cases == "DMRGSCF":
                self._dmrgscf = True
                self._check_file_path()
                cases = self.check_checkpoint_and_results_file()
                self.dmrg.replace_parameters(self.parameters)
                if self.verbose > 4:
                    self.dmrg.run(
                        norb, nelec, spin2, n_states=self.n_states, fiedler=self.fiedler
                    )
                else:
                    with pyscf.lib.capture_stdout() as stdout:
                        self.dmrg.run(
                            norb,
                            nelec,
                            spin2,
                            n_states=self.n_states,
                            fiedler=self.fiedler,
                        )
            else:
                raise RuntimeError("How did we get here")

        energy = self._get_energy()
        if self.n_states is not None and int(self.n_states) > 1 and self.dmrg is not None:
            is_rel = str(self.parameters.get("symmetry") or "") == "u1dg"
            root_pairs = self.dmrg.get_root_rdms()
            self.root_rdm1 = [
                unpack_1rdm_dense(r1, norb, is_complex=is_rel) for r1, _ in root_pairs
            ]
            self.root_rdm2 = [
                unpack_2rdm_dense_chemist(r2, norb, is_relativistic=is_rel)
                for _, r2 in root_pairs
            ]
            weights = list(self.weights) if self.weights else [1.0 / len(root_pairs)] * len(root_pairs)
            wsum = sum(weights) or 1.0
            weights = [w / wsum for w in weights]
            self.root_energies = list(energy) if isinstance(energy, list) else [float(energy)]
            self.sa_rdm1, self.sa_rdm2 = self.dmrg.get_state_averaged_1_and_2rdms(norb)
            sa_energy = sum(w * e for w, e in zip(weights, self.root_energies))
            return sa_energy, self.sa_rdm2

        fakewfn_by_rdm2 = self._get_rdm2(norb)
        self.root_energies = [float(energy)] if not isinstance(energy, list) else list(energy)
        self.root_rdm2 = [fakewfn_by_rdm2]
        self.sa_rdm2 = fakewfn_by_rdm2

        return energy, fakewfn_by_rdm2

    def make_root_rdm12(
        self, state: int, ncas: int, nelec: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return root-resolved (rdm1, rdm2) for state index `state`."""
        if not self.root_rdm2:
            raise ValueError("Run DMRGSolver.kernel before requesting root RDMs")
        rdm2 = self.root_rdm2[state]
        if state < len(self.root_rdm1):
            return self.root_rdm1[state], rdm2
        return self.make_rdm12(rdm2, ncas, nelec)

    def make_rdm12(
        self, fakewfn_by_rdm2: np.ndarray, ncas: int, nelec: int, **kwargs: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Make 1rdm and 2rdm.

        TODO
        ----
        Check if this function is required for pyscf, but I think so.
        """
        if not isinstance(nelec, (int, np.integer)):
            nelec = sum(nelec)
        rdm2 = fakewfn_by_rdm2
        rdm1 = np.einsum("ijkk->ij", rdm2) / (nelec - 1)
        return rdm1, rdm2

    def make_rdm1(
        self, fcivec: Any, norb: int, nelec: int, link_index: Any = None, **kwargs: Any
    ) -> np.ndarray:
        """Make 1rdm.

        TODO
        ----
        Check if this function is required for pyscf, but I think so.
        """
        return DMRGSolver.make_rdm12(self, fcivec, norb, nelec, **kwargs)[0]

    def get_entropies(self):
        """Getter for chementropies from qcmaquis.

        NOTE
        ----
        Not working yet, since the function in cpp interface is not working yet.
        """
        return self.dmrg.get_entropies()

    def _check_file_path(self):
        """Check if file path is valid and check if checkpoint, result files are in that path."""
        # check filepath
        if self.file_path:
            if not self.file_path.endswith("/"):
                self.file_path += "/"
            if not self.parameters.get_checkpoint_path().startswith(self.file_path):
                self.parameters.set_checkpoint_path(
                    self.file_path + self.parameters.get_checkpoint_path()
                )

            if not self.parameters.get_result_path().startswith(self.file_path):
                self.parameters.set_result_path(
                    self.file_path + self.parameters.get_result_path()
                )

    def check_checkpoint_and_results_file(self):
        """Check if checkpoint and results file exist.

        TODO: rewrite this!
        In case they exist, create new checkpoint/resultsfile.
        If these files exists, they get deleted and newly created.
        Due to this, DMRGSCF works without reading the checkpoint/results from the previous iteration.
        And we can analyze DMRG for the initial orbitals, as well as the optimized orbitals.
        """
        dmrgscf_checkpoint = ""
        for i in self.parameters.get_checkpoint_path().split("/")[:-1]:
            dmrgscf_checkpoint += f"{i}/"
        dmrgscf_checkpoint += self._dmrgscf_checkpoint_name

        dmrgscf_results = ""
        for i in self.parameters.get_result_path().split("/")[:-1]:
            dmrgscf_results += f"{i}/"
        dmrgscf_results += self._dmrgscf_results_name

        # Already did dmrgscf. Read from checkpoint
        if not self._dmrgscf and os.path.exists(dmrgscf_checkpoint):
            self.parameters.set_checkpoint_path(dmrgscf_checkpoint)
            self.parameters.set_result_path(dmrgscf_results)
            return "DMRGSCF"

        if not self._dmrgscf and os.path.exists(self.parameters.get_checkpoint_path()):
            self.parameters.set_checkpoint_path(self.parameters.get_checkpoint_path())
            self.parameters.set_result_path(self.parameters.get_result_path())
            return "DMRGCI"

        self._dmrgscf = True
        # check checkpoint path first dmrgscf iteration this is false
        if os.path.exists(self.parameters.get_checkpoint_path()):
            # erase dmrgscf checkpoint files for new dmrgscf iteration
            if self.parameters.get_checkpoint_path().endswith(
                self._dmrgscf_checkpoint_name
            ):
                shutil.rmtree(self.parameters.get_checkpoint_path())
            # replace dmrgci checkpioint name with dmrgscf checkpoint
            else:
                self.parameters.set_checkpoint_path(dmrgscf_checkpoint)

        # check result path (same logic as for checkpoint)
        if os.path.exists(self.parameters.get_result_path()):
            if self.parameters.get_result_path().endswith(self._dmrgscf_results_name):
                os.remove(self.parameters.get_result_path())
            else:
                self.parameters.set_result_path(dmrgscf_results)


def gas_rotation_pairs(
    n_inact: int,
    n_mo: int,
    gas_spaces: List[int],
    inter_gas_rotations: bool = True,
) -> List[Tuple[int, int]]:
    """Return non-redundant orbital rotation pairs (p, q) for DMRG-SA-GASSCF.

    Includes inactive-active, inactive-virtual, active-virtual, and
    non-redundant inter-GAS active-active pairs (GAS_I <-> GAS_J for I != J)
    when `inter_gas_rotations` is True. Intra-GAS rotations are omitted.
    """
    n_gas = len(gas_spaces)
    if n_gas < 1 or n_gas > 8:
        raise ValueError(f"N_GAS must be in [1, 8], got {n_gas}")
    n_act = sum(int(x) for x in gas_spaces)
    act_begin = int(n_inact)
    act_end = act_begin + n_act
    if act_end > n_mo:
        raise ValueError("n_inact + sum(gas_spaces) exceeds total MOs")

    gas_of_act: List[int] = []
    for g_idx, ns in enumerate(gas_spaces):
        gas_of_act.extend([g_idx] * int(ns))

    pairs: List[Tuple[int, int]] = []
    for p in range(n_mo):
        for q in range(p + 1, n_mo):
            p_in, q_in = p < act_begin, q < act_begin
            p_act = act_begin <= p < act_end
            q_act = act_begin <= q < act_end
            p_vir, q_vir = p >= act_end, q >= act_end
            if (p_in and q_in) or (p_vir and q_vir):
                continue
            if p_act and q_act:
                if not inter_gas_rotations:
                    continue
                if gas_of_act[p - act_begin] == gas_of_act[q - act_begin]:
                    continue
            pairs.append((p, q))
    return pairs


class DMRGSAGASSCF:
    """State-averaged DMRG-SA-GASSCF macro-iteration orbital optimizer.

    Supports N_GAS = 1..8 occupation bounds, state-averaged multi-root
    optimization, non-redundant inter-GAS active-active rotations, and
    state-averaged + root-resolved 1-RDM & 2-RDM extraction.
    """

    def __init__(
        self,
        mf: Any,
        gas_spaces: List[int],
        gas_min: List[int],
        gas_max: List[int],
        n_elec_cas: int,
        spin2: int = 0,
        n_states: int = 1,
        weights: Optional[List[float]] = None,
        gas_mode: str = "subspace",
        inter_gas_rotations: bool = True,
        max_cycle_macro: int = 20,
        conv_tol: float = 1e-7,
        conv_tol_grad: float = 1e-4,
        relativistic: bool = False,
    ) -> None:
        self.mf = mf
        self.mol = mf.mol
        self.gas_spaces = [int(x) for x in gas_spaces]
        self.gas_min = [int(x) for x in gas_min]
        self.gas_max = [int(x) for x in gas_max]
        if not (1 <= len(self.gas_spaces) <= 8):
            raise ValueError("N_GAS must be in 1..8")
        self.ncas = sum(self.gas_spaces)
        self.nelecas = int(n_elec_cas)
        self.spin2 = int(spin2)
        self.n_states = int(n_states)
        if weights is None:
            self.weights = [1.0 / self.n_states] * self.n_states
        else:
            w = [float(x) for x in weights]
            wsum = sum(w)
            self.weights = [x / wsum for x in w]
        self.gas_mode = gas_mode
        self.inter_gas_rotations = bool(inter_gas_rotations)
        self.max_cycle_macro = int(max_cycle_macro)
        self.conv_tol = float(conv_tol)
        self.conv_tol_grad = float(conv_tol_grad)
        self.relativistic = bool(relativistic)

        n_tot_elec = int(sum(self.mol.nelec)) if hasattr(self.mol, "nelec") else int(self.mol.tot_electrons())
        self.ncore = (n_tot_elec - self.nelecas) if self.relativistic else ((n_tot_elec - self.nelecas) // 2)
        self.mo_coeff = np.array(mf.mo_coeff, copy=True)
        self.fcisolver = DMRGSolver(self.mol)
        self.fcisolver.n_states = self.n_states if self.n_states > 1 else None
        self.fcisolver.weights = list(self.weights)
        self.fcisolver.parameters.set_gas_subspaces(
            self.gas_spaces,
            self.gas_min,
            self.gas_max,
            gas_mode=self.gas_mode,
            inter_gas_rotations=self.inter_gas_rotations,
        )
        self.fcisolver.parameters.set_state_average(self.n_states, self.weights)
        if self.relativistic:
            self.fcisolver.parameters.set("symmetry", "u1dg")
            self.fcisolver.parameters.set("COMPLEX", True)
        self.e_tot = 0.0
        self.e_states: List[float] = []
        self.sa_rdm1: Optional[np.ndarray] = None
        self.sa_rdm2: Optional[np.ndarray] = None
        self.root_rdm1: List[np.ndarray] = []
        self.root_rdm2: List[np.ndarray] = []
        self.converged: bool = False
        """True only when the macro-iterations met conv_tol and conv_tol_grad."""
        self.n_macro_iterations: int = 0
        self.energy_change: Optional[float] = None
        """Change of the state-averaged energy in the last macro-iteration."""
        self.gradient_norm: Optional[float] = None
        """Norm of the orbital gradient of the last macro-iteration."""
        self.mo_coeff_solved: Optional[np.ndarray] = None
        """Orbitals the energies and RDMs of the last solve belong to."""

    def non_redundant_rotations(self) -> List[Tuple[int, int]]:
        n_mo = self.mo_coeff.shape[1]
        return gas_rotation_pairs(
            self.ncore, n_mo, self.gas_spaces, self.inter_gas_rotations
        )

    def _compute_generalized_fock_gradient(
        self,
        h1_mo: np.ndarray,
        eri_mo: np.ndarray,
        dm1_cas: np.ndarray,
        dm2_cas: np.ndarray,
    ) -> np.ndarray:
        """Compute orbital gradient g_pq = 2 (F_pq - F_qp) masked to GAS pairs."""
        n_mo = h1_mo.shape[0]
        nc = self.ncore
        na = self.ncas
        occ_factor = 1.0 if self.relativistic else 2.0

        dm1_full = np.zeros((n_mo, n_mo), dtype=dm1_cas.dtype)
        for i in range(nc):
            dm1_full[i, i] = occ_factor
        dm1_full[nc : nc + na, nc : nc + na] = dm1_cas

        fock = dm1_full @ h1_mo
        # Core-core & core-active Coulomb/exchange + active-active 2-RDM contribution
        if nc > 0:
            j_core = np.einsum("pqkk->pq", eri_mo[:, :, :nc, :nc])
            k_core = np.einsum("pkkq->pq", eri_mo[:, :nc, :nc, :])
            v_core = occ_factor * j_core - (0.0 if self.relativistic else 1.0) * k_core
            fock += dm1_full @ v_core
        act = slice(nc, nc + na)
        fock[act, :] += np.einsum("prst,qrst->pq", dm2_cas, eri_mo[:, act, act, act])

        grad = 2.0 * (fock - fock.T.conj())
        masked = np.zeros_like(grad)
        for p, q in self.non_redundant_rotations():
            masked[p, q] = grad[p, q]
            masked[q, p] = grad[q, p]
        return masked

    def kernel(self) -> Tuple[float, List[float], np.ndarray, np.ndarray]:
        """Run macro-iteration DMRG-SA-GASSCF orbital + MPS optimization."""
        from pyscf import ao2mo

        e_nuc = float(self.mol.energy_nuc())
        h1_ao = self.mf.get_hcore()
        e_prev = 0.0
        for it in range(self.max_cycle_macro):
            c_act = self.mo_coeff[:, self.ncore : self.ncore + self.ncas]
            c_core = self.mo_coeff[:, : self.ncore]
            h1_mo = self.mo_coeff.T.conj() @ h1_ao @ self.mo_coeff
            eri_mo = ao2mo.kernel(self.mol, self.mo_coeff, compact=False).reshape(
                (self.mo_coeff.shape[1],) * 4
            )
            dm_core_ao = (
                (1.0 if self.relativistic else 2.0) * (c_core @ c_core.T.conj())
                if self.ncore > 0
                else np.zeros_like(h1_ao)
            )
            vj, vk = self.mf.get_jk(self.mol, dm_core_ao)
            vhf_core = vj - (vk if self.relativistic else 0.5 * vk)
            e_core = e_nuc + float(
                np.real(np.einsum("ij,ji->", dm_core_ao, h1_ao + 0.5 * vhf_core))
            )
            h1_eff = c_act.T.conj() @ (h1_ao + vhf_core) @ c_act
            eri_cas = eri_mo[
                self.ncore : self.ncore + self.ncas,
                self.ncore : self.ncore + self.ncas,
                self.ncore : self.ncore + self.ncas,
                self.ncore : self.ncore + self.ncas,
            ]

            e_sa, dm2_sa = self.fcisolver.kernel(
                h1_eff, eri_cas, self.ncas, self.nelecas, ecore=e_core
            )
            self.mo_coeff_solved = np.array(self.mo_coeff, copy=True)
            self.n_macro_iterations = it + 1
            self.e_tot = float(np.real(e_sa))
            self.e_states = list(self.fcisolver.root_energies)
            self.root_rdm1 = list(self.fcisolver.root_rdm1)
            self.root_rdm2 = list(self.fcisolver.root_rdm2)
            dm1_sa = (
                self.fcisolver.sa_rdm1
                if self.fcisolver.sa_rdm1 is not None
                else self.fcisolver.make_rdm1(dm2_sa, self.ncas, self.nelecas)
            )
            self.sa_rdm1 = dm1_sa
            self.sa_rdm2 = dm2_sa

            grad = self._compute_generalized_fock_gradient(
                h1_mo, eri_mo, dm1_sa, dm2_sa
            )
            gnorm = float(np.linalg.norm(grad))
            self.gradient_norm = gnorm
            self.energy_change = abs(self.e_tot - e_prev) if it > 0 else None
            if it > 0 and abs(self.e_tot - e_prev) < self.conv_tol and gnorm < self.conv_tol_grad:
                self.converged = True
                break
            self.converged = False
            e_prev = self.e_tot

            # Damped anti-Hermitian orbital update including inter-GAS rotations
            kappa = -0.25 * grad
            kappa = 0.5 * (kappa - kappa.T.conj())
            u_rot = scipy.linalg.expm(kappa)
            self.mo_coeff = self.mo_coeff @ u_rot

        return self.e_tot, self.e_states, self.sa_rdm1, self.sa_rdm2


def prebo_species_rotation_pairs(
    species_specs: List[Dict[str, Any]],
    inter_gas_rotations: bool = True,
) -> List[List[Tuple[int, int]]]:
    """Build per-species non-redundant orbital rotation pairs for PreBO-DMRG-SA-GASSCF.

    Each entry in `species_specs` holds `n_inact` (optional, default 0), `n_mo`,
    and `gas_spaces` (list of 1..8 integer subspace sizes).
    """
    per_species: List[List[Tuple[int, int]]] = []
    for spec in species_specs:
        n_inact = int(spec.get("n_inact", 0))
        n_mo = int(spec["n_mo"])
        gas_spaces = [int(x) for x in spec["gas_spaces"]]
        per_species.append(
            gas_rotation_pairs(
                n_inact,
                n_mo,
                gas_spaces,
                inter_gas_rotations=inter_gas_rotations,
            )
        )
    return per_species


class PreBODMRGSAGASSCF:
    """Multi-Component x SA-GASSCF (PreBO-DMRG-SA-GASSCF) orbital optimizer.

    Supports arbitrary combinations of electrons (e-), protons (H+),
    deuterons (D+), tritons (T+), positrons (e+), and muons (mu-) with
    per-species N_GAS = 1..8 occupation bounds, state-averaged multi-root
    per-species orbital rotations, intra-species 1/2-RDMs, and inter-species
    pair 2-RDMs Gamma^{e alpha}_{pq,rs}.
    """

    def __init__(
        self,
        species_specs: List[Dict[str, Any]],
        n_states: int = 1,
        weights: Optional[List[float]] = None,
        gas_mode: str = "subspace",
        inter_gas_rotations: bool = True,
        max_cycle_macro: int = 20,
        conv_tol: float = 1e-7,
        conv_tol_grad: float = 1e-4,
    ) -> None:
        self.species_specs = list(species_specs)
        self.n_species = len(self.species_specs)
        if self.n_species < 1:
            raise ValueError("PreBODMRGSAGASSCF requires at least 1 quantum species")
        self.n_states = int(n_states)
        if weights is None:
            self.weights = [1.0 / self.n_states] * self.n_states
        else:
            w = [float(x) for x in weights]
            wsum = sum(w)
            self.weights = [x / wsum for x in w]
        self.gas_mode = gas_mode
        self.inter_gas_rotations = bool(inter_gas_rotations)
        self.max_cycle_macro = int(max_cycle_macro)
        self.conv_tol = float(conv_tol)
        self.conv_tol_grad = float(conv_tol_grad)

        self.e_tot: float = 0.0
        self.e_states: List[float] = []
        self.species_coeffs: List[np.ndarray] = [
            np.array(sp["mo_coeff"], dtype=np.float64, copy=True)
            if "mo_coeff" in sp
            else np.eye(int(sp["n_mo"]), dtype=np.float64)
            for sp in self.species_specs
        ]
        self.sa_rdm1: List[np.ndarray] = []
        self.sa_rdm2: List[np.ndarray] = []
        self.sa_ea_2rdm: Dict[int, np.ndarray] = {}

    def non_redundant_rotations(self) -> List[List[Tuple[int, int]]]:
        return prebo_species_rotation_pairs(
            self.species_specs, inter_gas_rotations=self.inter_gas_rotations
        )

    def configure_parameters(self, parms: Any) -> Any:
        """Populate a ParametersWrapper with PreBO-DMRG-SA-GASSCF settings."""
        particles = [int(sp["n_particles"]) for sp in self.species_specs]
        fermions = [1 if bool(sp.get("is_fermion", True)) else 0 for sp in self.species_specs]
        orbitals = [sum(int(x) for x in sp["gas_spaces"]) for sp in self.species_specs]
        ini_state: List[int] = []
        for sp, fb, np_tot in zip(self.species_specs, fermions, particles):
            if "initial_state" in sp:
                ini_state.extend(int(x) for x in sp["initial_state"])
            elif fb == 1:
                na = (np_tot + int(sp.get("spin2", 0))) // 2
                nb = np_tot - na
                ini_state.extend([na, nb])
            else:
                ini_state.append(np_tot)
        symbols = [str(sp.get("symbol", f"sp_{idx}")) for idx, sp in enumerate(self.species_specs)]
        parms.set_prebo_species(particles, fermions, orbitals, ini_state, symbols=symbols)
        parms.set_prebo_gas_subspaces(
            [sp["gas_spaces"] for sp in self.species_specs],
            [sp["gas_min"] for sp in self.species_specs],
            [sp["gas_max"] for sp in self.species_specs],
            gas_mode=self.gas_mode,
            inter_gas_rotations=self.inter_gas_rotations,
        )
        parms.set_state_average(self.n_states, self.weights)
        parms.set("MEASURE[1rdm]", 1)
        parms.set("MEASURE[2rdm]", 1)
        parms.set("MEASURE[ea_2rdm]", 1)
        return parms

    def accumulate_state_averaged_densities(
        self,
        root_energies: List[float],
        root_rdm1: List[List[np.ndarray]],
        root_rdm2: List[List[np.ndarray]],
        root_ea_2rdm: Optional[List[Dict[int, np.ndarray]]] = None,
    ) -> None:
        """Accumulate state-averaged intra-species 1/2-RDMs and inter-species Gamma^{e alpha}."""
        if len(root_energies) != self.n_states:
            raise ValueError("root_energies length mismatch with n_states")
        self.e_states = [float(e) for e in root_energies]
        self.e_tot = float(sum(w * e for w, e in zip(self.weights, self.e_states)))
        self.sa_rdm1 = [
            sum(
                w * np.asarray(root_rdm1[r][s], dtype=np.float64)
                for r, w in enumerate(self.weights)
            )
            for s in range(self.n_species)
        ]
        self.sa_rdm2 = [
            sum(
                w * np.asarray(root_rdm2[r][s], dtype=np.float64)
                for r, w in enumerate(self.weights)
            )
            for s in range(self.n_species)
        ]
        self.sa_ea_2rdm = {}
        if root_ea_2rdm:
            for sp_idx in range(1, self.n_species):
                if all(sp_idx in root_ea_2rdm[r] for r in range(self.n_states)):
                    self.sa_ea_2rdm[sp_idx] = sum(
                        w * np.asarray(root_ea_2rdm[r][sp_idx], dtype=np.float64)
                        for r, w in enumerate(self.weights)
                    )

    def apply_species_orbital_gradients(
        self,
        species_gradients: List[np.ndarray],
        step_scale: float = -0.25,
    ) -> List[np.ndarray]:
        """Apply damped anti-Hermitian orbital rotations per species honoring GAS masks."""
        import scipy.linalg

        masks = self.non_redundant_rotations()
        updated: List[np.ndarray] = []
        for s_idx, (c_mat, grad, pairs) in enumerate(
            zip(self.species_coeffs, species_gradients, masks)
        ):
            n_mo = c_mat.shape[1]
            kappa = np.zeros((n_mo, n_mo), dtype=np.float64)
            for p, q in pairs:
                gval = float(grad[p, q])
                kappa[p, q] = step_scale * gval
                kappa[q, p] = -step_scale * gval
            c_new = c_mat @ scipy.linalg.expm(kappa)
            self.species_coeffs[s_idx] = c_new
            updated.append(c_new)
        return updated
