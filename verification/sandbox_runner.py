"""Isolated sandbox execution harness with AST boundaries, resource limits, and telemetry."""

from __future__ import annotations

import ast
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import SandboxConfig


class BoundaryViolationError(Exception):
    """Raised when generated code attempts to cross configured sandbox boundaries."""


@dataclass
class SandboxResult:
    """Structured telemetry and execution outcome from a sandboxed run."""

    execution_id: str
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float
    peak_memory_kb: int = 0
    tests_passed: int = 0
    tests_total: int = 0
    fault_category: str = "none"
    boundary_violations: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_RUNNER_HARNESS_TEMPLATE = '''
import json
import resource
import sys
import traceback
import unittest

# Load candidate solution module
solution_path = sys.argv[1]
tests_path = sys.argv[2] if len(sys.argv) > 2 else ""

result = {
    "tests_passed": 0,
    "tests_total": 0,
    "error_trace": "",
    "fault_category": "none",
}

namespace = {"__name__": "__sandbox_solution__"}
try:
    with open(solution_path, "r", encoding="utf-8") as fh:
        code_src = fh.read()
    exec(compile(code_src, solution_path, "exec"), namespace)
except SyntaxError as exc:
    result["fault_category"] = "syntax_error"
    result["error_trace"] = traceback.format_exc()
    print("__SANDBOX_TELEMETRY__:" + json.dumps(result))
    sys.exit(2)
except Exception:
    result["fault_category"] = "runtime_error"
    result["error_trace"] = traceback.format_exc()
    print("__SANDBOX_TELEMETRY__:" + json.dumps(result))
    sys.exit(1)

if tests_path:
    try:
        with open(tests_path, "r", encoding="utf-8") as tfh:
            test_src = tfh.read()
        test_ns = dict(namespace)
        test_ns["__name__"] = "__sandbox_tests__"
        exec(compile(test_src, tests_path, "exec"), test_ns)

        # Collect unittest.TestCase subclasses or standalone test_* callables
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        for obj in list(test_ns.values()):
            if isinstance(obj, type) and issubclass(obj, unittest.TestCase) and obj is not unittest.TestCase:
                suite.addTests(loader.loadTestsFromTestCase(obj))

        standalone_tests = [
            (name, fn)
            for name, fn in test_ns.items()
            if name.startswith("test_") and callable(fn)
        ]

        total = suite.countTestCases() + len(standalone_tests)
        passed = 0
        failures = []

        if suite.countTestCases() > 0:
            runner = unittest.TextTestRunner(verbosity=0, stream=sys.stderr)
            ures = runner.run(suite)
            suite_passed = ures.testsRun - len(ures.failures) - len(ures.errors)
            passed += max(0, suite_passed)
            for case, msg in ures.failures + ures.errors:
                failures.append(f"{case}: {msg}")

        for name, fn in standalone_tests:
            try:
                fn()
                passed += 1
            except AssertionError:
                failures.append(f"{name}:\\n" + traceback.format_exc())
            except Exception:
                failures.append(f"{name}:\\n" + traceback.format_exc())

        if total == 0:
            # Inline top-level assertions already succeeded during exec()
            total = 1
            passed = 1

        result["tests_total"] = total
        result["tests_passed"] = passed
        if failures:
            result["fault_category"] = "assertion_failure"
            result["error_trace"] = "\\n".join(failures)
            print("__SANDBOX_TELEMETRY__:" + json.dumps(result))
            sys.exit(1)
    except AssertionError:
        result["tests_total"] = max(1, result["tests_total"])
        result["fault_category"] = "assertion_failure"
        result["error_trace"] = traceback.format_exc()
        print("__SANDBOX_TELEMETRY__:" + json.dumps(result))
        sys.exit(1)
    except Exception:
        result["tests_total"] = max(1, result["tests_total"])
        result["fault_category"] = "runtime_error"
        result["error_trace"] = traceback.format_exc()
        print("__SANDBOX_TELEMETRY__:" + json.dumps(result))
        sys.exit(1)
else:
    result["tests_total"] = 1
    result["tests_passed"] = 1

usage = resource.getrusage(resource.RUSAGE_SELF)
result["peak_memory_kb"] = int(getattr(usage, "ru_maxrss", 0))
print("__SANDBOX_TELEMETRY__:" + json.dumps(result))
'''


class SandboxRunner:
    """Executes synthesized Python code and test suites inside strict resource/target bounds."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config

    def check_target_boundaries(self, source_code: str) -> List[str]:
        """Inspect AST for blocked imports or restricted system calls prior to execution."""
        if not self.config.enforce_ast_boundaries:
            return []

        violations: List[str] = []
        try:
            tree = ast.parse(source_code)
        except SyntaxError as exc:
            return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

        blocked_imports = set(self.config.blocked_imports)
        blocked_calls = set(self.config.blocked_calls)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in blocked_imports or alias.name in blocked_imports:
                        violations.append(f"Blocked import '{alias.name}' at line {node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    if root_mod in blocked_imports or node.module in blocked_imports:
                        violations.append(f"Blocked import-from '{node.module}' at line {node.lineno}")
            elif isinstance(node, ast.Call):
                call_name = self._extract_call_name(node.func)
                if call_name and call_name in blocked_calls:
                    violations.append(f"Blocked call '{call_name}' at line {node.lineno}")

        return violations

    @staticmethod
    def _extract_call_name(func_node: ast.AST) -> Optional[str]:
        if isinstance(func_node, ast.Name):
            return func_node.id
        if isinstance(func_node, ast.Attribute):
            parent = SandboxRunner._extract_call_name(func_node.value)
            return f"{parent}.{func_node.attr}" if parent else func_node.attr
        return None

    def _build_preexec_limits(self):
        cfg = self.config

        def _apply_limits() -> None:
            # CPU time cap
            if cfg.max_cpu_seconds > 0:
                try:
                    resource.setrlimit(resource.RLIMIT_CPU, (cfg.max_cpu_seconds, cfg.max_cpu_seconds))
                except (ValueError, OSError):
                    pass

            # File write cap
            if cfg.max_file_size_mb > 0:
                max_bytes = cfg.max_file_size_mb * 1024 * 1024
                try:
                    resource.setrlimit(resource.RLIMIT_FSIZE, (max_bytes, max_bytes))
                except (ValueError, OSError):
                    pass

            # Address space / memory cap (best-effort across Linux/macOS)
            if cfg.max_memory_mb > 0:
                mem_bytes = cfg.max_memory_mb * 1024 * 1024
                for rlim_name in ("RLIMIT_AS", "RLIMIT_DATA"):
                    rlim = getattr(resource, rlim_name, None)
                    if rlim is not None:
                        try:
                            soft, hard = resource.getrlimit(rlim)
                            target = mem_bytes if hard == resource.RLIM_INFINITY else min(mem_bytes, hard)
                            resource.setrlimit(rlim, (target, hard))
                        except (ValueError, OSError):
                            pass

            # Process/fork cap
            if cfg.max_processes > 0 and hasattr(resource, "RLIMIT_NPROC"):
                try:
                    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
                    target = cfg.max_processes if hard == resource.RLIM_INFINITY else min(cfg.max_processes, hard)
                    resource.setrlimit(resource.RLIMIT_NPROC, (target, hard))
                except (ValueError, OSError):
                    pass

        return _apply_limits

    def run(
        self,
        code: str,
        tests: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> SandboxResult:
        """Execute code (and optional test script) in an isolated temp workspace."""
        exec_id = uuid.uuid4().hex[:12]
        timeout = timeout_seconds or self.config.timeout_seconds

        violations = self.check_target_boundaries(code)
        if violations:
            fault = "syntax_error" if any(v.startswith("SyntaxError") for v in violations) else "boundary_violation"
            return SandboxResult(
                execution_id=exec_id,
                passed=False,
                exit_code=-1,
                stdout="",
                stderr="\n".join(violations),
                timed_out=False,
                duration_ms=0.0,
                fault_category=fault,
                boundary_violations=violations,
            )

        if self.config.mode == "docker" and shutil.which("docker"):
            return self._run_in_docker(exec_id, code, tests, timeout)

        return self._run_in_subprocess(exec_id, code, tests, timeout)

    def _run_in_subprocess(
        self,
        exec_id: str,
        code: str,
        tests: Optional[str],
        timeout: float,
    ) -> SandboxResult:
        with tempfile.TemporaryDirectory(prefix=f"khwarizmi_sbx_{exec_id}_") as tmp_dir:
            sbx_dir = Path(tmp_dir)
            solution_file = sbx_dir / "solution.py"
            harness_file = sbx_dir / "_harness.py"
            solution_file.write_text(code, encoding="utf-8")
            harness_file.write_text(_RUNNER_HARNESS_TEMPLATE, encoding="utf-8")

            cmd = [sys.executable, "-I", str(harness_file), str(solution_file)]
            if tests:
                tests_file = sbx_dir / "test_suite.py"
                tests_file.write_text(tests, encoding="utf-8")
                cmd.append(str(tests_file))

            # Scrub environment to prevent secret/token leakage into sandboxed code
            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(sbx_dir),
                "TMPDIR": str(sbx_dir),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "MALLOC_ARENA_MAX": "2",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }

            start = time.perf_counter()
            timed_out = False
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(sbx_dir),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    preexec_fn=self._build_preexec_limits() if os.name == "posix" else None,
                )
                exit_code = proc.returncode
                stdout = proc.stdout
                stderr = proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = -9
                stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else f"Execution timed out after {timeout}s."
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

            return self._parse_telemetry(
                exec_id=exec_id,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                timed_out=timed_out,
                duration_ms=elapsed_ms,
            )

    def _run_in_docker(
        self,
        exec_id: str,
        code: str,
        tests: Optional[str],
        timeout: float,
    ) -> SandboxResult:
        with tempfile.TemporaryDirectory(prefix=f"khwarizmi_dkr_{exec_id}_") as tmp_dir:
            sbx_dir = Path(tmp_dir)
            (sbx_dir / "solution.py").write_text(code, encoding="utf-8")
            (sbx_dir / "_harness.py").write_text(_RUNNER_HARNESS_TEMPLATE, encoding="utf-8")
            args = ["python", "-I", "/work/_harness.py", "/work/solution.py"]
            if tests:
                (sbx_dir / "test_suite.py").write_text(tests, encoding="utf-8")
                args.append("/work/test_suite.py")

            cmd = [
                "docker",
                "run",
                "--rm",
                "--read-only",
                "--pids-limit",
                str(self.config.max_processes),
                "--memory",
                f"{self.config.max_memory_mb}m",
                "-v",
                f"{sbx_dir}:/work:ro",
                "-w",
                "/work",
            ]
            if self.config.network_disabled:
                cmd.extend(["--network", "none"])
            cmd.append(self.config.docker_image)
            cmd.extend(args)

            start = time.perf_counter()
            timed_out = False
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
                exit_code = proc.returncode
                stdout = proc.stdout
                stderr = proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = -9
                stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else f"Container timed out after {timeout}s."
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

            return self._parse_telemetry(
                exec_id=exec_id,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                timed_out=timed_out,
                duration_ms=elapsed_ms,
            )

    def _parse_telemetry(
        self,
        exec_id: str,
        exit_code: int,
        stdout: str,
        stderr: str,
        timed_out: bool,
        duration_ms: float,
    ) -> SandboxResult:
        marker = "__SANDBOX_TELEMETRY__:"
        tests_passed = 0
        tests_total = 0
        peak_memory_kb = 0
        fault_category = "timeout" if timed_out else "none"
        clean_stdout_lines: List[str] = []

        for line in stdout.splitlines():
            if line.startswith(marker):
                payload_raw = line[len(marker):].strip()
                try:
                    data = json.loads(payload_raw)
                    tests_passed = int(data.get("tests_passed", 0))
                    tests_total = int(data.get("tests_total", 0))
                    peak_memory_kb = int(data.get("peak_memory_kb", 0))
                    if not timed_out:
                        fault_category = data.get("fault_category", fault_category)
                    if data.get("error_trace") and data["error_trace"] not in stderr:
                        stderr = (stderr + "\n" + data["error_trace"]).strip()
                except ValueError:
                    pass
            else:
                clean_stdout_lines.append(line)

        passed = (not timed_out) and (exit_code == 0) and (fault_category == "none")
        if not passed and fault_category == "none":
            fault_category = "runtime_error"

        return SandboxResult(
            execution_id=exec_id,
            passed=passed,
            exit_code=exit_code,
            stdout="\n".join(clean_stdout_lines),
            stderr=stderr.strip(),
            timed_out=timed_out,
            duration_ms=duration_ms,
            peak_memory_kb=peak_memory_kb,
            tests_passed=tests_passed,
            tests_total=tests_total,
            fault_category=fault_category,
        )
