import os
import shutil
from sys import prefix
import tempfile
import weakref

from typing import Any, Dict, List, Optional, Tuple, Union
from itertools import permutations

import numpy as np
import pyscf

from scine_qcmaquis import QCMaquis
from scine_qcmaquis.dmrg_wrapper import ParametersWrapper
from scine_qcmaquis.parameters_wrapper import refuse_gas_restriction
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
        self._root_dir: Optional[Tuple[Any, str]] = None
        """Folder holding the files of the last state-averaged solve, with a weak reference to its maker."""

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
        gas = (self.gas_spaces, self.gas_min, self.gas_max)
        if any(value is not None for value in gas):
            if any(value is None for value in gas):
                raise ValueError("DMRGSolver: gas_spaces, gas_min and gas_max are set together")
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

        if self.n_states is not None and int(self.n_states) > 1:
            # run() points the parameters at one root after another, and it would resume a checkpoint left
            # by an earlier solve with the integrals of this one, which an orbital optimizer changes each
            # time. So every state-averaged solve gets a copy of the parameters and files of its own.
            self.dmrg.replace_parameters(self._fresh_root_parameters())
            if self.verbose > 4:
                self.dmrg.run(
                    norb, nelec, spin2, n_states=self.n_states, fiedler=self.fiedler
                )
            else:
                with pyscf.lib.capture_stdout() as stdout:
                    self.dmrg.run(
                        norb, nelec, spin2, n_states=self.n_states, fiedler=self.fiedler
                    )

        # Always run DMRG if no file path is set
        elif not self.file_path:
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
            # the energy and the densities take their weights from one place
            weights = self.dmrg._state_average_weights(len(root_pairs))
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

    def _fresh_root_parameters(self) -> ParametersWrapper:
        """A copy of the parameters with every root's files in a new, empty folder.

        The folder of the previous solve is removed if this object made it (a copy of the solver shares
        the record, not the folder); the one made here stays, with the last solve's files.
        """
        if self._root_dir is not None and self._root_dir[0]() is self:
            shutil.rmtree(self._root_dir[1], ignore_errors=True)
        parent = os.path.abspath(self.file_path or os.getcwd())
        os.makedirs(parent, exist_ok=True)
        folder = tempfile.mkdtemp(prefix="roots-", dir=parent)
        self._root_dir = (weakref.ref(self), folder)
        parameters = self.parameters.copy()
        parameters.set_checkpoint_path(os.path.join(folder, "checkpoint_gs.h5"))
        parameters._excited_state_name = os.path.join(folder, "checkpoint_gsex0")
        parameters.set_result_path(os.path.join(folder, "results_file.h5"))
        return parameters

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


class DMRGSAGASSCFRefusedError(NotImplementedError):
    """DMRGSAGASSCF was asked to run."""


DRIVER_REFUSAL = (
    "DMRGSAGASSCF is refused: in the public aim branch its orbital optimiser went uphill and left the active "
    "potential out of the inactive rows of its gradient, so do not use energies or orbitals it produced. "
    "For (SA-)CASSCF use PySCF's optimiser with the DMRG solver: "
    "mc = pyscf.mcscf.CASSCF(mf, ncas, nelecas); mc.fcisolver = DMRGSolver(mf.mol); mc.kernel()"
)


class DMRGSAGASSCF:
    """Refused: kernel() raises DMRGSAGASSCFRefusedError.

    This was a state-averaged DMRG-SA-GASSCF orbital optimiser.  In the public aim branch its GAS
    restrictions were never applied, its step went uphill and its gradient was wrong for the inactive
    orbitals: do not use energies or orbitals it produced.  For (SA-)CASSCF use PySCF's optimiser with the
    DMRG solver::

        mc = pyscf.mcscf.CASSCF(mf, ncas, nelecas); mc.fcisolver = DMRGSolver(mf.mol)
        mc.fcisolver.n_states, mc.fcisolver.weights = 2, [0.5, 0.5]; mc.kernel()  # state average

    As any CASSCF optimiser, PySCF's can stop at a saddle point when the starting orbitals are symmetric.
    """

    def __init__(self, mf: Any, gas_spaces: List[int], *args: Any, **kwargs: Any) -> None:
        refuse_gas_restriction(len(gas_spaces))

    def kernel(self) -> None:
        raise DMRGSAGASSCFRefusedError(DRIVER_REFUSAL)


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
    """Configuration and bookkeeping for state-averaged PreBO-DMRG orbital optimisation.

    Supports arbitrary combinations of electrons (e-), protons (H+),
    deuterons (D+), tritons (T+), positrons (e+), and muons (mu-), one
    orbital subspace per species (more are refused, the DMRG sweeps apply no
    occupation restrictions), state-averaged intra-species 1/2-RDMs and
    inter-species pair 2-RDMs Gamma^{e alpha}_{pq,rs}.  There is no
    optimisation loop here: the caller computes energies and gradients.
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
        """Rotate each species' orbitals, C <- C exp(K) with K[p, q] = step_scale * g[p, q] = -K[q, p].

        With g[p, q] = dE/dx for C exp(x (|p><q| - |q><p|)) a negative step_scale goes downhill.  The
        energy is not evaluated and nothing checks that it falls.
        """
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
