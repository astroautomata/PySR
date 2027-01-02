from __future__ import annotations

import os
import unittest
import warnings
from unittest.mock import patch

from pysr.sr import _map_parallelism_params


class TestMapParallelismParams(unittest.TestCase):
    def test_default_and_explicit_modes(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(
                _map_parallelism_params(None, None, None), ("multithreading", None)
            )
        self.assertEqual(len(caught), 0)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(
                _map_parallelism_params("serial", None, None), ("serial", None)
            )
            self.assertEqual(
                _map_parallelism_params("multithreading", None, None),
                ("multithreading", None),
            )
            self.assertEqual(
                _map_parallelism_params("multiprocessing", 4, None),
                ("multiprocessing", 4),
            )
        self.assertEqual(len(caught), 0)

    def test_multiprocessing_none_procs_defaults_to_cpu_count(self):
        with patch("pysr.sr.cpu_count", return_value=8):
            self.assertEqual(
                _map_parallelism_params("multiprocessing", None, None),
                ("multiprocessing", 8),
            )

    def test_procs_without_parallelism_emits_warning_referencing_procs(self):
        for mode in (None, "multithreading"):
            with self.subTest(parallelism=mode):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res = _map_parallelism_params(mode, 4, None)  # type: ignore[arg-type]
                self.assertEqual(res, ("multithreading", None))
                self.assertEqual(len(caught), 1)
                self.assertIn("`procs`", str(caught[0].message))
                self.assertNotIn("numprocs", str(caught[0].message))

    def test_serial_with_procs_warns_referencing_procs(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _map_parallelism_params("serial", 4, None)
        self.assertEqual(res, ("serial", None))
        self.assertEqual(len(caught), 1)
        self.assertIn("`procs`", str(caught[0].message))
        self.assertNotIn("numprocs", str(caught[0].message))

    def test_invalid_procs_and_parallelism_raise_value_error(self):
        for bad_procs in (0, -1, -4, True, False):
            with self.subTest(bad_procs=bad_procs):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    _map_parallelism_params("multiprocessing", bad_procs, None)

        for bad_procs in (-1, -2, True, False):
            with self.subTest(legacy_bad_procs=bad_procs):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with self.assertRaisesRegex(ValueError, "non-negative integer"):
                        _map_parallelism_params(None, bad_procs, False)

        with self.assertRaisesRegex(ValueError, "`parallelism` and `procs`"):
            _map_parallelism_params("serial", None, False)

        with self.assertRaisesRegex(ValueError, "`parallelism` must be one of"):
            _map_parallelism_params("invalid", None, None)  # type: ignore[arg-type]

    def test_legacy_multithreading_mapping(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(_map_parallelism_params(None, 0, True), ("serial", None))
            self.assertEqual(_map_parallelism_params(None, 0, False), ("serial", None))
            self.assertEqual(
                _map_parallelism_params(None, None, False), ("serial", None)
            )
            self.assertEqual(
                _map_parallelism_params(None, 4, False), ("multiprocessing", 4)
            )
            self.assertEqual(
                _map_parallelism_params(None, None, True), ("multithreading", None)
            )
            self.assertEqual(
                _map_parallelism_params(None, 4, True), ("multithreading", None)
            )
        self.assertEqual(len(caught), 6)
        for w in caught:
            msg = str(w.message)
            self.assertIn("multithreading=False, procs={int}", msg)
            self.assertNotIn("multithreading=True, procs={int}", msg)

    def test_constructor_passing_procs_alone_warns_during_mapping(self):
        from pysr import PySRRegressor

        model = PySRRegressor(procs=os.cpu_count() or 1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parallelism, procs = _map_parallelism_params(
                model.parallelism, model.procs, getattr(model, "multithreading", None)
            )
        self.assertEqual(parallelism, "multithreading")
        self.assertIsNone(procs)
        self.assertTrue(any("`procs`" in str(w.message) for w in caught))
