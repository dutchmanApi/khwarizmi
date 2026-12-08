import os
import unittest

from config.settings import SandboxConfig, ValidationConfig
from models.loader import ModelRoleHandle, StubCausalModel
from verification.sandbox_runner import SandboxRunner
from verification.validator import CodeValidator


class TestSandboxAndValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.sbx_cfg = SandboxConfig(timeout_seconds=3.0)
        self.runner = SandboxRunner(self.sbx_cfg)
        self.val_cfg = ValidationConfig()

    def test_passing_execution_and_unit_tests(self) -> None:
        code = (
            "def add(a: int, b: int) -> int:\n"
            "    \"\"\"Add two integers.\"\"\"\n"
            "    return a + b\n"
        )
        tests = (
            "def test_add_pos():\n"
            "    assert add(2, 3) == 5\n"
            "def test_add_neg():\n"
            "    assert add(-1, 1) == 0\n"
        )
        res = self.runner.run(code, tests=tests)
        self.assertTrue(res.passed)
        self.assertEqual(res.tests_total, 2)
        self.assertEqual(res.tests_passed, 2)
        self.assertEqual(res.fault_category, "none")

    def test_assertion_failure_capture(self) -> None:
        code = "def add(a, b):\n    return a - b\n"
        tests = "def test_add():\n    assert add(2, 3) == 5\n"
        res = self.runner.run(code, tests=tests)
        self.assertFalse(res.passed)
        self.assertEqual(res.fault_category, "assertion_failure")
        self.assertEqual(res.tests_passed, 0)
        self.assertEqual(res.tests_total, 1)

    def test_timeout_enforcement(self) -> None:
        code = "while True:\n    pass\n"
        res = self.runner.run(code, timeout_seconds=0.5)
        self.assertFalse(res.passed)
        self.assertTrue(res.timed_out)
        self.assertEqual(res.fault_category, "timeout")

    def test_boundary_violation_and_env_scrubbing(self) -> None:
        blocked = "import socket\ns = socket.socket()\n"
        res = self.runner.run(blocked)
        self.assertFalse(res.passed)
        self.assertEqual(res.fault_category, "boundary_violation")
        self.assertTrue(len(res.boundary_violations) > 0)

        os.environ["WANDB_API_KEY"] = "secret-should-not-leak"
        try:
            leak_check = "import os\nassert 'WANDB_API_KEY' not in os.environ\n"
            res_env = self.runner.run(leak_check)
            self.assertTrue(res_env.passed)
        finally:
            os.environ.pop("WANDB_API_KEY", None)

    def test_validator_with_optional_validator_model(self) -> None:
        validator_handle = ModelRoleHandle(
            role="validator",
            model_id="stub/validator",
            model=StubCausalModel("stub/validator"),
            is_stub=True,
        )
        validator = CodeValidator(self.val_cfg, self.runner, validator_model=validator_handle)
        code = (
            "def factorial(n: int) -> int:\n"
            "    \"\"\"Compute n!\"\"\"\n"
            "    return 1 if n <= 1 else n * factorial(n - 1)\n"
        )
        report = validator.validate(
            prompt="Write a factorial function",
            code=code,
            tests="assert factorial(5) == 120\n",
        )
        self.assertTrue(report.passed)
        self.assertGreater(report.semantic_score, 0.0)
        self.assertGreater(report.overall_score, 0.7)


if __name__ == "__main__":
    unittest.main()
