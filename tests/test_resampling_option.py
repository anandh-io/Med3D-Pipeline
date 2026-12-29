"""Verify CLI option construction and settings without inference."""

import ast
from pathlib import Path
import unittest


class ResamplingOptionTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "solidbody_pipeline" / "totalsegmentator.py"
        self.tree = ast.parse(path.read_text(encoding="utf-8"))

    def test_cli_flags_match_requested_resampling_and_quality(self):
        function = next(n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == "_task_command")
        statements = []
        for node in function.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "command" for t in node.targets):
                statements.append(node)
            elif isinstance(node, ast.If) and isinstance(node.test, (ast.Compare, ast.Name)):
                if (isinstance(node.test, ast.Name) and node.test.id == "higher_order_resampling"
                    or isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "quality"):
                    statements.append(node)
        code = compile(ast.Module(body=statements, type_ignores=[]), "cli_flags", "exec")
        for enabled in (False, True):
            for quality, flag in (("normal", None), ("fast", "--fast"), ("faster", "--fastest")):
                ns = dict(python_slicer="PythonSlicer", total_segmentator="TotalSegmentator", input_path="input.nii.gz",
                          task_output_dir="output", task_name="total", _THREADS_RESAMPLE=1, _THREADS_SAVING=1,
                          cpu=False, quality=quality, higher_order_resampling=enabled)
                exec(code, ns)
                self.assertEqual("--higher_order_resampling" in ns["command"], enabled)
                if flag:
                    self.assertIn(flag, ns["command"])

    def test_task_audit_records_configuration_identity(self):
        # Also check the real CLI settings construction includes the identity.
        runner = next(n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_cli_task")
        identity_if = next(n for n in runner.body if isinstance(n, ast.If)
                           and "CONFIGURATION_IDENTITY" in ast.unparse(n.test))
        setting_code = compile(ast.Module(body=[identity_if], type_ignores=[]), "audit-identity", "exec")
        for identity in (None, "first", "changed"):
            scope = {"CONFIGURATION_IDENTITY": identity, "settings": {}}
            exec(setting_code, scope)
            self.assertEqual(scope["settings"], {} if identity is None else {"configuration_identity": identity})


if __name__ == "__main__":
    unittest.main()
