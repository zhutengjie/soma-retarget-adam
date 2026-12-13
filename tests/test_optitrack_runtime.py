"""Unavailable CUDA should produce an actionable startup error."""

import contextlib
import io
import unittest
from unittest.mock import patch

from app.optitrack_converter import _require_runtime_device, main


class OptiTrackRuntimeTests(unittest.TestCase):
    def test_unavailable_cuda_exits_with_diagnostic(self):
        for device in ("cuda", "cuda:0"):
            with self.subTest(device=device):
                output = io.StringIO()
                with patch("app.optitrack_converter.wp.is_cuda_available", return_value=False):
                    with contextlib.redirect_stdout(output):
                        with self.assertRaises(SystemExit) as error:
                            _require_runtime_device(device)
                self.assertEqual(error.exception.code, 1)
                self.assertIn("driver initialization", output.getvalue())
                self.assertIn("nvidia-smi", output.getvalue())
                self.assertIn(".venv/bin/python", output.getvalue())
                self.assertIn("OpenGL", output.getvalue())

    def test_cpu_does_not_require_cuda(self):
        with patch("app.optitrack_converter.wp.is_cuda_available", return_value=False) as available:
            _require_runtime_device("cpu")
        available.assert_not_called()

    def test_available_cuda_continues(self):
        with patch("app.optitrack_converter.wp.is_cuda_available", return_value=True):
            _require_runtime_device("cuda:0")

    def test_cuda_validation_precedes_viewer_and_cli_device_initialization(self):
        cases = (
            ({"runtime_device": "cuda"}, []),
            ({"runtime_device": "cpu", "execution_mode": "cpu_serial"}, ["--device", "cuda:0"]),
        )
        for config, options in cases:
            with self.subTest(config=config, options=options):
                with (
                    patch("sys.argv", ["optitrack_converter.py", "--viewer", "gl", *options]),
                    patch("app.optitrack_converter.pathlib.Path.exists", return_value=True),
                    patch("app.optitrack_converter.io_utils.load_json", return_value=config),
                    patch("app.optitrack_converter.wp.is_cuda_available", return_value=False),
                    patch("newton.examples.init") as initialize_viewer,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as error:
                        main()
                self.assertEqual(error.exception.code, 1)
                initialize_viewer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
