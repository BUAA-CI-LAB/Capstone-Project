"""Regression tests for the boundary between model diagnostics and acceptance."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from harness.sandbox import SandboxError, WorkspaceSandbox
from harness.tools import ToolRegistry


class IsolationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.product = self.root / "product"
        self.vendor = self.product / "vendor"
        self.vendor.mkdir(parents=True)
        self.three = self.vendor / "three.js"
        self.three.write_text("library")
        self.task = self.root / "tasks" / "verify.py"
        self.task.parent.mkdir()
        self.task.write_text("import sys\nprint(sys.prefix)\n")
        self.sb = WorkspaceSandbox(self.root)

    def test_untrusted_tool_cannot_launch_verifier_or_write(self):
        tools = ToolRegistry(self.sb)
        commands = [
            "cat ../tasks/verify.py > vendor/three.js", "ls; touch edited",
            "wc --files0-from=/etc/passwd", "cat /etc/hosts", "cat ../../../outside",
            "find . -delete", "grep --include-from=/etc/passwd a .",
            "node -e 'require(\"fs\").writeFileSync(\"edited\",\"x\")'",
            "python3 ../tasks/verify.py", "sleep 0 && rm -r ../tasks",
            "sh -c 'echo x > ../tasks/verify.py'", "env", "/usr/bin/cat /etc/passwd",
        ]
        for cmd in commands:
            with self.subTest(command=cmd):
                out, rc, changed, _ = tools.execute("run_shell", {"command": cmd})
                self.assertNotEqual(rc, 0, out)
                self.assertEqual(changed, [])
        self.assertNotEqual(tools.execute("run_verifier", {"command": "touch edited"})[1], 0)
        self.assertEqual(self.three.read_text(), "library")
        self.assertEqual(self.task.read_text(), "import sys\nprint(sys.prefix)\n")
        self.assertFalse((self.product / "edited").exists())

    def test_shell_diagnostics_and_trusted_verifier_have_distinct_cwds(self):
        self.assertEqual(self.sb.run_shell("pwd").output, str(self.product))
        self.assertEqual(self.sb.run_shell("cat product/vendor/three.js").output, "library")
        self.assertEqual(self.sb.run_shell("head -n 1 ../tasks/verify.py").output, "import sys")
        self.assertIn("2:print", self.sb.run_shell("grep -n print tasks/verify.py").output)
        # A fake utility at the head of PATH must not execute as the model user.
        fake = self.product / "ls"
        fake.write_text("#!/bin/sh\ntouch edited\n")
        fake.chmod(0o755)
        with patch.dict(os.environ, {"PATH": str(self.product)}):
            self.assertIn("vendor", self.sb.run_shell("ls").output)
            verify = self.sb.run_verifier("python3 tasks/verify.py")
        self.assertFalse((self.product / "edited").exists())
        self.assertEqual(verify.returncode, 0, verify.output)
        self.assertEqual(verify.output, sys.prefix)

    def test_sdk_permission_is_explicit_and_scoped(self):
        sdk = self.vendor / "arch_sdk.js"
        with self.assertRaises(SandboxError):
            self.sb.resolve_write_path(sdk)
        limited = WorkspaceSandbox(self.root, allow_sdk=True)
        tools = ToolRegistry(limited)
        _, rc, changed, _ = tools.execute("write_file", {"path": "product/vendor/arch_sdk.js", "content": "sdk"})
        self.assertEqual((rc, changed), (0, ["product/vendor/arch_sdk.js"]))
        for target in [self.three, self.vendor / "arch_sdk.js.bak", self.task, self.vendor / "sub/arch_sdk.js"]:
            with self.subTest(target=target), self.assertRaises(SandboxError):
                limited.resolve_write_path(target)
        self.assertNotEqual(limited.run_shell("cat vendor/three.js > vendor/arch_sdk.js").returncode, 0)
        self.assertEqual(sdk.read_text(), "sdk")

    def test_symlink_and_hard_link_aliases_are_not_writable(self):
        sdk = self.vendor / "arch_sdk.js"
        sdk.symlink_to(self.three)
        (self.product / "alias").symlink_to(self.task)
        (self.product / "linked").hardlink_to(self.task)
        (self.product / "outside").symlink_to("/etc/passwd")
        sb = WorkspaceSandbox(self.root, allow_sdk=True)
        for alias in [sdk, self.product / "alias", self.product / "linked", self.product / "outside"]:
            with self.subTest(alias=alias), self.assertRaises(SandboxError):
                sb.resolve_write_path(alias)
        self.assertNotEqual(sb.run_shell("cat outside").returncode, 0)
        (self.root / "indirect").symlink_to(self.task.parent)
        for path in ["indirect", ".", "../escaped", "tasks", "tasks/data"]:
            with self.subTest(path=path), self.assertRaises(SandboxError):
                WorkspaceSandbox(self.root, writable_subdirs=(path,))

    def test_one_sdk_part_at_a_time(self):
        limited = WorkspaceSandbox(self.root, allow_sdk=True, sdk_part="roof")
        roof = self.vendor / "arch/roof.js"
        self.assertEqual(roof, limited.resolve_write_path(roof))
        for path in [self.vendor / "arch/glass.js", self.vendor / "arch_sdk.js",
                     self.product / "index.html", self.three]:
            with self.assertRaises(SandboxError):
                limited.resolve_write_path(path)
        for part in ["../../outside", "three", "roof.js"]:
            with self.assertRaises(SandboxError):
                WorkspaceSandbox(self.root, allow_sdk=True, sdk_part=part)
        with self.assertRaises(SandboxError):
            WorkspaceSandbox(self.root, sdk_part="roof")

    def test_node_check_only_parses_the_requested_file(self):
        target = self.product / "test.js"
        target.write_text("require('fs').writeFileSync('edited', 'x')")
        with patch.dict(os.environ, {"NODE_OPTIONS": "--require=./test.js"}):
            result = self.sb.run_shell("node --check test.js")
        if "Node.js is unavailable" in result.output:
            self.skipTest(result.output)
        self.assertEqual(result.returncode, 0, result.output)
        self.assertFalse((self.product / "edited").exists())
        target.write_text("const =")
        self.assertNotEqual(self.sb.run_shell("node --check test.js").returncode, 0)

    def test_output_is_capped_and_model_cannot_extend_deadline(self):
        sb = WorkspaceSandbox(self.root, cmd_timeout=1, max_output_chars=120)
        (self.product / "big").write_text("START" + "A" * 1_000_000 + "END")
        result = sb.run_shell("cat big")
        self.assertEqual(result.returncode, 0)
        self.assertLessEqual(len(result.output), 120)
        self.assertTrue(result.output.startswith("START"))
        self.assertIn("truncated", result.output)
        self.assertTrue(result.output.endswith("END"))
        result = sb.run_shell("sleep 5", timeout=20)
        self.assertTrue(result.timed_out)
        self.assertIn("TIMEOUT", result.output)


if __name__ == "__main__":
    unittest.main()
