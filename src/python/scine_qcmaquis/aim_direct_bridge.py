"""Optional Python ctypes bridge to libaim_qcmaquis_direct (AIM 0.0.2 or newer)."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


MIN_AIM_VERSION = (0, 0, 2)

_LIB_CANDIDATES = (
    "libaim_qcmaquis_direct.so",
    "libaim.so",
)


def _find_library(explicit_path: Optional[str] = None) -> Optional[ctypes.CDLL]:
    paths = []
    if explicit_path:
        paths.append(explicit_path)
    env_lib = os.environ.get("QCMAQUIS_AIM_DIRECT_LIB", "").strip()
    if env_lib:
        paths.append(env_lib)
    repo_root = Path(__file__).resolve().parents[3]
    for cand in _LIB_CANDIDATES:
        paths.append(str(repo_root / "build" / "src" / "aim" / cand))
        paths.append(str(repo_root / "build" / cand))
        paths.append(cand)
    for path in paths:
        try:
            if path.endswith(".so") and "/" in path and not os.path.isfile(path):
                continue
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def is_direct_bridge_available(lib_path: Optional[str] = None) -> bool:
    """Return True if libaim_qcmaquis_direct.so or libaim.so can be loaded."""
    return _find_library(lib_path) is not None


class DirectAimBridge:
    """Thin ctypes wrapper for optional in-process AIM execution via libaim."""

    AIM_EXEC_SERIAL = 0
    AIM_EXEC_OPENMP = 1
    AIM_H5_BIE_OFF = 0
    AIM_H5_BIE_ON = 1
    AIM_H5_BIE_AUTO = 2

    def __init__(self, lib_path: Optional[str] = None) -> None:
        lib = _find_library(lib_path)
        if lib is None:
            raise RuntimeError(
                "libaim_qcmaquis_direct.so / libaim.so not found; configure with "
                "-DQCMAQUIS_ENABLE_AIM_DIRECT=ON or set QCMAQUIS_AIM_DIRECT_LIB"
            )
        self._lib = lib
        self._configure_signatures()
        found = self.version()
        if found < MIN_AIM_VERSION:
            raise RuntimeError(
                "loaded AIM library is version %d.%d.%d but the bridge needs %d.%d.%d or newer; "
                "set QCMAQUIS_AIM_DIRECT_LIB to a library built from the selected AIM bundle"
                % (found + MIN_AIM_VERSION)
            )

    def _configure_signatures(self) -> None:
        lib = self._lib
        for fn in ("aim_version_major", "aim_version_minor", "aim_version_patch"):
            if hasattr(lib, fn):
                getattr(lib, fn).restype = ctypes.c_int32
        if hasattr(lib, "aim_ctx_create"):
            lib.aim_ctx_create.argtypes = [ctypes.c_int32, ctypes.c_int32]
            lib.aim_ctx_create.restype = ctypes.c_void_p
        if hasattr(lib, "aim_ctx_destroy"):
            lib.aim_ctx_destroy.argtypes = [ctypes.c_void_p]
            lib.aim_ctx_destroy.restype = None
        if hasattr(lib, "aim_h5_run_project"):
            lib.aim_h5_run_project.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.aim_h5_run_project.restype = ctypes.c_int32
        if hasattr(lib, "aim_ctx_set_param_f64"):
            lib.aim_ctx_set_param_f64.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_double,
            ]
            lib.aim_ctx_set_param_f64.restype = ctypes.c_int32
        if hasattr(lib, "aim_wfx_augment_from_h5"):
            lib.aim_wfx_augment_from_h5.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            lib.aim_wfx_augment_from_h5.restype = ctypes.c_int32
        if hasattr(lib, "aim_mc_state_create"):
            lib.aim_mc_state_create.argtypes = [
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.aim_mc_state_create.restype = ctypes.c_void_p
        if hasattr(lib, "aim_mc_state_destroy"):
            lib.aim_mc_state_destroy.argtypes = [ctypes.c_void_p]
            lib.aim_mc_state_destroy.restype = None
        if hasattr(lib, "aim_mc_state_set_species_ea_2rdm"):
            lib.aim_mc_state_set_species_ea_2rdm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.aim_mc_state_set_species_ea_2rdm.restype = ctypes.c_int32

    def version(self) -> Tuple[int, int, int]:
        return (
            int(self._lib.aim_version_major()),
            int(self._lib.aim_version_minor()),
            int(self._lib.aim_version_patch()),
        )

    def run_h5_project(
        self,
        h5_path: str,
        *,
        out_wfx_path: Optional[str] = None,
        n_threads: int = 0,
        bie_mode: int = AIM_H5_BIE_AUTO,
        populate_integrals: int = 1,
        tol_energy_hartree: Optional[float] = None,
    ) -> Dict[str, int]:
        if tol_energy_hartree is not None and (
            not math.isfinite(float(tol_energy_hartree)) or float(tol_energy_hartree) <= 0.0
        ):
            raise ValueError("tol_energy_hartree must be positive and finite when provided")
        ctx = self._lib.aim_ctx_create(self.AIM_EXEC_OPENMP, int(n_threads))
        if not ctx:
            raise RuntimeError("aim_ctx_create returned NULL")
        try:
            n_cps = ctypes.c_int32(0)
            n_atoms = ctypes.c_int32(0)
            if tol_energy_hartree is not None:
                if not hasattr(self._lib, "aim_ctx_set_param_f64"):
                    raise RuntimeError(
                        "loaded libaim does not provide aim_ctx_set_param_f64, so the "
                        "per-basin energy tolerance basin.energy_tol cannot be set"
                    )
                prc = int(
                    self._lib.aim_ctx_set_param_f64(
                        ctx, b"basin.energy_tol", float(tol_energy_hartree)
                    )
                )
                if prc != 0:
                    raise RuntimeError(
                        f"aim_ctx_set_param_f64(basin.energy_tol) failed with status {prc}"
                    )
            st = int(
                self._lib.aim_h5_run_project(
                    ctx,
                    os.fsencode(h5_path),
                    int(bie_mode),
                    int(populate_integrals),
                    ctypes.byref(n_cps),
                    ctypes.byref(n_atoms),
                )
            )
            if out_wfx_path and hasattr(self._lib, "aim_wfx_augment_from_h5"):
                wfx_b = os.fsencode(out_wfx_path)
                h5_b = os.fsencode(h5_path)
                self._lib.aim_wfx_augment_from_h5(wfx_b, h5_b, wfx_b)
            return {
                "status": st,
                "n_cps": int(n_cps.value),
                "n_atoms": int(n_atoms.value),
            }
        finally:
            self._lib.aim_ctx_destroy(ctx)

    def set_prebo_species_ea_2rdm(
        self,
        mc_state: int,
        quantum_species_idx: int,
        n_e_orb: int,
        n_sp_orb: int,
        gamma_ea: Any,
    ) -> int:
        """Attach PreBO-DMRG-SA-GASSCF electron-species pair 2-RDM via aim_mc_state_set_species_ea_2rdm."""
        import numpy as np

        arr = np.ascontiguousarray(gamma_ea, dtype=np.float64).ravel()
        expected = (int(n_e_orb) ** 2) * (int(n_sp_orb) ** 2)
        if arr.size != expected:
            raise ValueError(f"gamma_ea size {arr.size} != expected {expected}")
        return int(
            self._lib.aim_mc_state_set_species_ea_2rdm(
                ctypes.c_void_p(mc_state),
                int(quantum_species_idx),
                int(n_e_orb),
                int(n_sp_orb),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )


__all__ = ["DirectAimBridge", "is_direct_bridge_available"]
