# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
"""Offline controls for state lifecycle evidence in the AIM RDM catalog."""

import importlib.util
from pathlib import Path
import unittest

import h5py
import numpy as np

_MODULE_PATH = Path(__file__).resolve().parents[1] / "aim_rdm_catalog.py"
_SPEC = importlib.util.spec_from_file_location("aim_rdm_catalog_under_test", _MODULE_PATH)
_CATALOG = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CATALOG)


def _archive(identity):
    return _CATALOG.build_scalar_state_archive(
        identity,
        mo_primitive_coeffs=np.eye(2),
        rdm1_full=np.diag([1.0, 1.0]),
        rdm2_active_chemist=np.zeros((2, 2, 2, 2)),
        active_mo_indices_0based=[0, 1],
        n_electrons=2.0,
    )


def _identity():
    return {
        "state_id": 0,
        "native_root": 1,
        "root_index_base": 1,
        "symmetry": "su2u1pg",
        "spin_sector": "S=0",
    }


class TestAimRdmCatalogLifecycle(unittest.TestCase):
    def test_missing_lifecycle_metadata_is_unknown_and_false(self):
        archive = _archive(_identity())
        state = archive["states"][0]

        for name, has_name, status_name, reason_name in (
            ("solved", "has_solved", "solved_status", "solved_reason"),
            ("converged", "has_converged", "convergence_status", "convergence_reason"),
            ("selected", "has_selected", "selection_status", "selection_reason"),
        ):
            self.assertEqual(state[name], 0)
            self.assertEqual(state[has_name], 0)
            self.assertEqual(state[status_name], "unknown")
            self.assertIn("did not provide", state[reason_name])

        wfx = _CATALOG.state_archive_wfx_text(archive)
        self.assertIn("<AIM State Convergence Status>\n unknown\n", wfx)
        self.assertIn("<AIM Has State Convergence Evidence>\n 0\n", wfx)

        with h5py.File("lifecycle-control", "w", driver="core", backing_store=False) as handle:
            _CATALOG.write_state_archive_h5(handle.create_group("rdm"), archive)
            state_h5 = handle["rdm/state_catalog/state_00000000000000000000"]
            self.assertEqual(int(state_h5["converged"][()]), 0)
            self.assertEqual(int(state_h5["has_converged"][()]), 0)
            self.assertEqual(state_h5["convergence_status"][()].decode("ascii"), "unknown")
            self.assertIn("did not provide", state_h5["convergence_reason"][()].decode("ascii"))


    def test_explicit_native_lifecycle_metadata_is_preserved(self):
        identity = _identity()
        identity.update({
            "solved": True,
            "solved_reason": "Native call returned energy and root RDMs.",
            "converged": True,
            "convergence_status": "converged",
            "convergence_reason": "Native QCMaquis emitted its convergence marker.",
            "selected": True,
            "selection_reason": "The requested native root was exported.",
        })
        state = _archive(identity)["states"][0]

        self.assertEqual((state["solved"], state["has_solved"]), (1, 1))
        self.assertEqual((state["converged"], state["has_converged"]), (1, 1))
        self.assertEqual((state["selected"], state["has_selected"]), (1, 1))
        self.assertEqual(state["convergence_status"], "converged")
        self.assertEqual(state["convergence_reason"], identity["convergence_reason"])


if __name__ == "__main__":
    unittest.main()
