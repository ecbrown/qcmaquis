# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Evidence about a DMRG run: convergence and truncation from the result file, digests, lifecycle."""

import json

import h5py
import numpy as np
import pytest

from scine_qcmaquis.aim_run_evidence import (
    evidence_json,
    lifecycle_from_run,
    read_dmrg_results,
    run_record,
    sha256_array,
    sha256_tree,
)


def _write_results(path, sweeps, summary):
    """A result file with the layout QCMaquis writes: one value per site optimisation of each sweep."""
    with h5py.File(path, "w") as handle:
        for index, sweep in enumerate(sweeps):
            for name, values in sweep.items():
                handle["spectrum/iteration/%d/results/%s/mean/value" % (index, name)] = np.asarray(values, dtype=float)
        if summary is not None:
            handle["summary/Energies"] = np.asarray(summary, dtype=float)


SWEEPS = [
    {"Energy": [-1.10, -1.13, -1.136], "BondDimension": [1, 4, 8], "TruncatedWeight": [1e-6, 3e-7, 0.0],
     "SmallestEV": [1e-9, 1e-11, 1e-13]},
    {"Energy": [-1.137, -1.1372701, -1.13727017466], "BondDimension": [2, 8, 16], "TruncatedWeight": [0.0, 1e-9, 2e-10],
     "SmallestEV": [1e-12, 1e-14, 1e-15]},
]


def test_truncation_and_convergence_come_from_the_result_file(tmp_path):
    result = tmp_path / "results.h5"
    _write_results(result, SWEEPS, [-1.1363, -1.13727017466])
    record = read_dmrg_results(result, conv_thresh=1e-12, max_sweeps=8)
    assert record["available"] and record["n_sweeps"] == 2
    assert record["bond_dimension_max"] == 16 and record["bond_dimension_final_sweep_max"] == 16
    assert record["truncated_weight_max"] == pytest.approx(1e-6)
    assert record["truncated_weight_final_sweep_max"] == pytest.approx(1e-9)
    assert record["truncated_weight_final_sweep_sum"] == pytest.approx(1.2e-9)
    assert record["final_energy_change_hartree"] == pytest.approx(abs(-1.13727017466 + 1.1363))
    assert record["converged"] is False
    assert record["extrapolation"] == "not performed"
    loose = read_dmrg_results(result, conv_thresh=1.0)
    assert loose["converged"] is True


def test_missing_or_empty_results_leave_convergence_unknown(tmp_path):
    assert read_dmrg_results(None)["available"] is False
    assert read_dmrg_results(tmp_path / "absent.h5")["available"] is False
    one = tmp_path / "one.h5"
    _write_results(one, SWEEPS[:1], [-1.136])
    record = read_dmrg_results(one, conv_thresh=1e-6)
    assert record["available"] and record["converged"] is None
    assert lifecycle_from_run({"dmrg": record}) == {
        "solved": True,
        "solved_reason": "the QCMaquis DMRG run returned the energy of this root and its measured RDMs",
    }
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w") as handle:
        handle.create_group("misc")
    assert read_dmrg_results(empty)["available"] is False


def test_lifecycle_never_calls_an_unconverged_run_converged(tmp_path):
    result = tmp_path / "results.h5"
    _write_results(result, SWEEPS, [-1.1363, -1.13727017466])
    files = {"resultfile": str(result), "chkpfile": None}
    params = {"conv_thresh": 1e-12, "nsweeps": 8, "symmetry": "su2u1pg", "max_bond_dimension": 16}
    failed = lifecycle_from_run(run_record(files, params))
    assert failed["solved"] is True and failed["converged"] is False
    assert "conv_thresh" in failed["convergence_reason"]
    _write_results(result, SWEEPS, [-1.1372701746605, -1.13727017466])
    passed = lifecycle_from_run(run_record(files, params))
    assert passed["converged"] is True


def test_digests_bind_files_trees_and_arrays(tmp_path):
    (tmp_path / "chk").mkdir()
    (tmp_path / "chk" / "a.h5").write_bytes(b"alpha")
    (tmp_path / "chk" / "b.h5").write_bytes(b"beta")
    first = sha256_tree(tmp_path / "chk")
    assert sha256_tree(tmp_path / "chk") == first
    (tmp_path / "chk" / "b.h5").write_bytes(b"beta!")
    assert sha256_tree(tmp_path / "chk") != first
    assert sha256_tree(tmp_path / "chk" / "a.h5") == sha256_tree(tmp_path / "chk" / "a.h5")
    assert sha256_array(np.eye(2)) == sha256_array(np.eye(2).tolist())
    assert sha256_array(np.eye(2)) != sha256_array(np.eye(2) + 1e-12)
    record = run_record({"chkpfile": str(tmp_path / "chk"), "resultfile": str(tmp_path / "gone.h5")},
                        {"conv_thresh": 1e-6})
    assert record["digests"]["chkpfile"]["sha256"] == sha256_tree(tmp_path / "chk")
    assert record["digests"]["resultfile"]["sha256"] is None


def test_evidence_json_is_one_ascii_line_without_angle_brackets():
    text = evidence_json({"reason": "a < b & c > d", "values": [1.5, 2]})
    assert "<" not in text and ">" not in text and "&" not in text and "\n" not in text
    assert json.loads(text)["reason"] == "a < b & c > d"
