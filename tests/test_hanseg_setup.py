"""Check deps must never install the HaN-Seg stack into Slicer's Python."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import setup_hanseg


class HaNSegSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.root = home / ".med3d" / "hanseg-2.9.2"
        home_patch = patch.object(Path, "home", return_value=home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def invoke(self, *args):
        with patch.object(sys, "argv", ["setup_hanseg.py", "--slicer", *args]):
            setup_hanseg.main()

    def mark_installed(self):
        self.root.mkdir(parents=True)
        (self.root / "pyvenv.cfg").write_text("include-system-site-packages = false")

    def test_missing_check_does_not_install_or_download(self):
        with patch.object(subprocess, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.invoke("--check")
            run.assert_not_called()
            self.assertFalse(self.root.exists())

    def test_check_runs_offline_in_private_environment(self):
        self.mark_installed()
        with patch.object(subprocess, "run") as run:
            self.invoke("--check")
            for call in run.call_args_list:
                command = call.args[0]
                self.assertIn(self.root, Path(command[0]).parents)
                self.assertNotIn("install", command)
                self.assertNotIn("--prepare", command)
            self.assertEqual(run.call_args.args[0][-1], "--check")
            self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")

    def test_bootstrap_then_install_into_private_python(self):
        for args, variant in (([], "cpu"), (["--cuda"], "cu128")):
            with self.subTest(variant=variant), patch.object(setup_hanseg, "create_runtime") as create, \
                    patch.object(subprocess, "run") as run:
                self.invoke(*args)
                create.assert_called_once_with(self.root, True)
                commands = [call.args[0] for call in run.call_args_list]
                for command in commands:
                    self.assertIn(self.root, Path(command[0]).parents)
                self.assertIn("torch==2.11.0+" + variant, commands[1])
                self.assertIn("nnunetv2==2.9.2", commands[2])
                self.assertEqual(commands[-1][-1], "--prepare")

    def test_failed_prefix_check_stops_before_pip(self):
        self.mark_installed()
        with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "probe")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                self.invoke("--cuda")
            self.assertEqual(run.call_count, 1)
            self.assertNotIn("install", run.call_args.args[0])
