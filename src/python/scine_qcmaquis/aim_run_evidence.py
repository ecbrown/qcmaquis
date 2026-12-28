# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Evidence about a finished DMRG run: how it converged, how much it truncated, what it used.

The record travels with the exported state so that a reader of the AIM file can tell a
converged, barely truncated state from an unconverged one, and can bind the file to the
checkpoint, result file and arrays it came from by digest. Nothing here is inferred when it
is absent: a missing result file leaves the convergence of the state unknown, never converged.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

EVIDENCE_SCHEMA = "qcmaquis.aim.run_evidence.v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: str | Path) -> str:
    """Digest of a file, or of a directory: sorted relative names and file contents."""
    root = Path(path)
    if root.is_file():
        return sha256_file(root)
    digest = hashlib.sha256()
    for entry in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(entry.relative_to(root)).encode("utf-8") + b"\0")
        digest.update(sha256_file(entry).encode("ascii") + b"\0")
    return digest.hexdigest()


def sha256_array(values: Any) -> str:
    """Digest of the values of an array as little-endian float64 in C order."""
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("ascii") + b"\0")
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _series(handle: Any, path: str) -> Optional[np.ndarray]:
    """All values a sweep recorded for one result (one per site optimisation), or None."""
    if path not in handle:
        return None
    data = np.asarray(handle[path][()], dtype=np.float64).reshape(-1)
    return data if data.size else None


def read_dmrg_results(result_file: Optional[str | Path], conv_thresh: Optional[float] = None,
                      max_sweeps: Optional[int] = None) -> Dict[str, Any]:
    """Convergence and truncation data of one DMRG run from its result file.

    Every sweep stores, per result, the values of all its site optimisations
    (``/spectrum/iteration/<sweep>/results/<name>/mean/value``): the local energy including the
    core, the bond dimension, the discarded weight and the smallest kept eigenvalue.
    ``/summary/Energies`` holds the energy after each sweep. ``converged`` follows the rule the
    sweep loop applies: the energy changed by less than ``conv_thresh`` in the last sweep. It is
    None, not False, when the file does not decide it.
    """
    import h5py

    out: Dict[str, Any] = {"available": False}
    if not result_file or not os.path.isfile(result_file):
        out["unavailable_reason"] = "no DMRG result file was written for this run"
        return out
    try:
        handle = h5py.File(result_file, "r")
    except OSError as error:
        out["unavailable_reason"] = "the DMRG result file could not be opened for reading: %s" % error
        return out
    with handle:
        sweeps: List[Dict[str, Any]] = []
        if "spectrum/iteration" in handle:
            group = handle["spectrum/iteration"]
            for key in sorted(group.keys(), key=lambda k: int(k)):
                base = "%s/results/" % key
                energy = _series(group, base + "Energy/mean/value")
                bond = _series(group, base + "BondDimension/mean/value")
                weight = _series(group, base + "TruncatedWeight/mean/value")
                smallest = _series(group, base + "SmallestEV/mean/value")
                sweeps.append({
                    "sweep": int(key),
                    "n_site_steps": int(energy.size) if energy is not None else None,
                    "energy_last_step_hartree": float(energy[-1]) if energy is not None else None,
                    "bond_dimension_max": float(bond.max()) if bond is not None else None,
                    "truncated_weight_max": float(weight.max()) if weight is not None else None,
                    "truncated_weight_sum": float(weight.sum()) if weight is not None else None,
                    "smallest_kept_eigenvalue_min": float(smallest.min()) if smallest is not None else None,
                })
        energies: Optional[List[float]] = None
        if "summary/Energies" in handle:
            energies = [float(x) for x in np.asarray(handle["summary/Energies"][()], dtype=np.float64).reshape(-1)]
    if not sweeps and not energies:
        out["unavailable_reason"] = "the DMRG result file holds no sweep data"
        return out
    out["available"] = True
    out["n_sweeps"] = len(energies) if energies else len(sweeps)
    out["sweeps"] = sweeps
    if energies:
        out["energies_per_sweep_hartree"] = energies
        out["final_energy_hartree"] = energies[-1]
        out["final_energy_change_hartree"] = abs(energies[-1] - energies[-2]) if len(energies) > 1 else None
    last = sweeps[-1] if sweeps else {}
    out["bond_dimension_final_sweep_max"] = last.get("bond_dimension_max")
    out["truncated_weight_final_sweep_max"] = last.get("truncated_weight_max")
    out["truncated_weight_final_sweep_sum"] = last.get("truncated_weight_sum")
    out["bond_dimension_max"] = max((s["bond_dimension_max"] for s in sweeps if s["bond_dimension_max"] is not None), default=None)
    out["truncated_weight_max"] = max((s["truncated_weight_max"] for s in sweeps if s["truncated_weight_max"] is not None), default=None)
    out["conv_thresh"] = conv_thresh
    change = out.get("final_energy_change_hartree")
    out["converged"] = bool(change < conv_thresh) if (conv_thresh is not None and change is not None) else None
    out["max_sweeps"] = max_sweeps
    out["extrapolation"] = "not performed"
    return out


def evidence_json(evidence: Dict[str, Any]) -> str:
    """Compact, ASCII, key-sorted JSON of the evidence record, safe inside a tagged WFX block."""
    text = json.dumps(evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=float)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def run_record(files: Dict[str, Any], parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Evidence of one root's DMRG run: parameters, convergence and truncation, digests.

    ``files`` holds the checkpoint and result paths of the run; ``parameters`` the QCMaquis
    parameters that decide convergence and truncation.
    """
    conv = parameters.get("conv_thresh")
    nsweeps = parameters.get("nsweeps")
    record: Dict[str, Any] = {
        "parameters": {
            key: parameters.get(key)
            for key in ("symmetry", "irrep", "spin", "nelec", "L", "max_bond_dimension", "nsweeps",
                        "conv_thresh", "init_state", "optimization")
            if parameters.get(key) is not None
        },
    }
    conv_f = float(conv) if conv is not None else None
    record["dmrg"] = read_dmrg_results(files.get("resultfile"), conv_f, int(nsweeps) if nsweeps is not None else None)
    digests: Dict[str, Any] = {}
    for key in ("chkpfile", "resultfile"):
        path = files.get(key)
        if path and os.path.exists(str(path)):
            digests[key] = {"path": str(path), "sha256": sha256_tree(str(path))}
        elif path:
            digests[key] = {"path": str(path), "sha256": None}
    record["digests"] = digests
    return record


def lifecycle_from_run(record: Dict[str, Any]) -> Dict[str, Any]:
    """Catalog lifecycle fields (solved, converged and their reasons) that the run evidence supports."""
    dmrg = record.get("dmrg", {})
    updates: Dict[str, Any] = {
        "solved": True,
        "solved_reason": "the QCMaquis DMRG run returned the energy of this root and its measured RDMs",
    }
    if dmrg.get("converged") is True:
        updates.update(
            converged=True,
            convergence_reason=(
                "the energy changed by %.3e hartree in the last of %d sweeps, below conv_thresh %.3e"
                % (dmrg["final_energy_change_hartree"], dmrg["n_sweeps"], dmrg["conv_thresh"])
            ),
        )
    elif dmrg.get("converged") is False:
        updates.update(
            converged=False,
            convergence_reason=(
                "the energy still changed by %.3e hartree in the last of %d sweeps (conv_thresh %.3e)"
                % (dmrg["final_energy_change_hartree"], dmrg["n_sweeps"], dmrg["conv_thresh"])
            ),
        )
    return updates
