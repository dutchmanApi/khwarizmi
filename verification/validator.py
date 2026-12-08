"""Static, dynamic, and semantic/structural code validation engine."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from config.settings import ValidationConfig
from models.loader import ModelRoleHandle
from verification.sandbox_runner import SandboxResult, SandboxRunner


@dataclass
class StaticAnalysisResult:
    """Results of AST-based static fault and structural quality analysis."""

    syntax_valid: bool
    max_complexity: int
    max_ast_depth: int
    num_functions: int
    num_classes: int
    has_docstrings: bool
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    static_score: float = 0.0


@dataclass
class ValidationReport:
    """Combined static + dynamic + semantic validation metrics for a candidate solution."""

    passed: bool
    static: StaticAnalysisResult
    sandbox: Optional[SandboxResult]
    semantic_score: float
    overall_score: float
    diagnostics: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "static": asdict(self.static),
            "sandbox": self.sandbox.to_dict() if self.sandbox else None,
            "semantic_score": self.semantic_score,
            "overall_score": self.overall_score,
            "diagnostics": self.diagnostics,
        }


class CodeValidator:
    """Evaluates static structural properties, dynamic execution, and semantic alignment."""

    def __init__(
        self,
        validation_config: ValidationConfig,
        sandbox_runner: SandboxRunner,
        validator_model: Optional[ModelRoleHandle] = None,
    ) -> None:
        self.config = validation_config
        self.sandbox = sandbox_runner
        self.validator_model = validator_model

    def analyze_static(self, code: str) -> StaticAnalysisResult:
        """Perform AST syntax, complexity, depth, and fault-pattern checks."""
        if not code.strip():
            return StaticAnalysisResult(
                syntax_valid=False,
                max_complexity=0,
                max_ast_depth=0,
                num_functions=0,
                num_classes=0,
                has_docstrings=False,
                errors=["Generated code is empty."],
                static_score=0.0,
            )

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return StaticAnalysisResult(
                syntax_valid=False,
                max_complexity=0,
                max_ast_depth=0,
                num_functions=0,
                num_classes=0,
                has_docstrings=False,
                errors=[f"SyntaxError line {exc.lineno}, col {exc.offset}: {exc.msg}"],
                static_score=0.0,
            )

        warnings: List[str] = []
        errors: List[str] = []
        max_depth = self._ast_depth(tree)
        max_complexity = 1
        num_functions = 0
        num_classes = 0
        docstring_count = 0

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                num_functions += 1
                comp = self._cyclomatic_complexity(node)
                max_complexity = max(max_complexity, comp)
                if ast.get_docstring(node):
                    docstring_count += 1
                for default in node.args.defaults:
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        warnings.append(
                            f"Mutable default argument in '{node.name}' at line {node.lineno}."
                        )
            elif isinstance(node, ast.ClassDef):
                num_classes += 1
                if ast.get_docstring(node):
                    docstring_count += 1
            elif isinstance(node, ast.ExceptHandler) and node.type is None:
                warnings.append(f"Bare 'except:' handler at line {node.lineno}.")
            elif isinstance(node, ast.While):
                if isinstance(node.test, ast.Constant) and node.test.value is True:
                    has_exit = any(
                        isinstance(child, (ast.Break, ast.Return, ast.Raise, ast.Yield))
                        for child in ast.walk(node)
                    )
                    if not has_exit:
                        warnings.append(f"Potential unbounded 'while True' loop at line {node.lineno}.")

        if max_complexity > self.config.max_cyclomatic_complexity:
            warnings.append(
                f"Cyclomatic complexity {max_complexity} exceeds threshold {self.config.max_cyclomatic_complexity}."
            )
        if max_depth > self.config.max_ast_depth:
            warnings.append(
                f"AST nesting depth {max_depth} exceeds threshold {self.config.max_ast_depth}."
            )

        boundary_violations = self.sandbox.check_target_boundaries(code)
        errors.extend(boundary_violations)

        # Score calculation in [0.0, 1.0]
        score = 1.0
        if errors:
            score = 0.0
        else:
            score -= min(0.5, 0.1 * len(warnings))
            if num_functions > 0 and docstring_count == 0:
                score -= 0.05
            score = max(0.0, round(score, 4))

        return StaticAnalysisResult(
            syntax_valid=True,
            max_complexity=max_complexity,
            max_ast_depth=max_depth,
            num_functions=num_functions,
            num_classes=num_classes,
            has_docstrings=docstring_count > 0,
            warnings=warnings,
            errors=errors,
            static_score=score,
        )

    def _ast_depth(self, node: ast.AST, depth: int = 0) -> int:
        children = list(ast.iter_child_nodes(node))
        if not children:
            return depth
        return max(self._ast_depth(child, depth + 1) for child in children)

    @staticmethod
    def _cyclomatic_complexity(fn_node: ast.AST) -> int:
        complexity = 1
        branch_nodes = (
            ast.If,
            ast.For,
            ast.AsyncFor,
            ast.While,
            ast.ExceptHandler,
            ast.With,
            ast.AsyncWith,
            ast.IfExp,
            ast.comprehension,
        )
        for node in ast.walk(fn_node):
            if isinstance(node, branch_nodes):
                complexity += 1
            elif isinstance(node, ast.BoolOp):
                complexity += max(0, len(node.values) - 1)
        return complexity

    def evaluate_semantic_alignment(self, prompt: str, code: str) -> float:
        """Compute semantic alignment via validator_model_id or lexical/structural heuristic."""
        if not self.config.enable_semantic_model:
            return 1.0

        if self.validator_model is not None:
            emb_prompt = self.validator_model.embed(prompt)
            emb_code = self.validator_model.embed(code)
            if emb_prompt and emb_code and len(emb_prompt) == len(emb_code):
                dot = sum(a * b for a, b in zip(emb_prompt, emb_code))
                norm_a = math.sqrt(sum(a * a for a in emb_prompt))
                norm_b = math.sqrt(sum(b * b for b in emb_code))
                if norm_a > 0 and norm_b > 0:
                    cosine = dot / (norm_a * norm_b)
                    return round(max(0.0, min(1.0, (cosine + 1.0) / 2.0)), 4)

        # Fallback: identifier and requirement keyword coverage heuristic
        prompt_tokens = {
            tok.lower()
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", prompt)
            if tok.lower() not in {"write", "python", "function", "that", "with", "return", "from"}
        }
        code_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", code)}
        if not prompt_tokens:
            return 0.75 if code.strip() else 0.0
        overlap = len(prompt_tokens & code_tokens) / max(1, min(len(prompt_tokens), 8))
        return round(min(1.0, 0.35 + 0.65 * overlap), 4)

    def validate(
        self,
        prompt: str,
        code: str,
        tests: Optional[str] = None,
    ) -> ValidationReport:
        """Run full static + dynamic sandbox + semantic validation pipeline."""
        diagnostics: List[str] = []

        if self.config.enable_static_analysis:
            static_res = self.analyze_static(code)
        else:
            static_res = StaticAnalysisResult(
                syntax_valid=True,
                max_complexity=1,
                max_ast_depth=1,
                num_functions=0,
                num_classes=0,
                has_docstrings=False,
                static_score=1.0,
            )

        diagnostics.extend(static_res.errors)
        diagnostics.extend(static_res.warnings)

        sandbox_res: Optional[SandboxResult] = None
        if self.config.enable_dynamic_tests:
            if static_res.syntax_valid and not static_res.errors:
                sandbox_res = self.sandbox.run(code=code, tests=tests)
                if not sandbox_res.passed and sandbox_res.stderr:
                    diagnostics.append(f"[{sandbox_res.fault_category}] {sandbox_res.stderr}")
            else:
                sandbox_res = SandboxResult(
                    execution_id="skipped_static",
                    passed=False,
                    exit_code=-1,
                    stdout="",
                    stderr="; ".join(static_res.errors) or "Static validation failed.",
                    timed_out=False,
                    duration_ms=0.0,
                    fault_category="static_failure",
                    boundary_violations=list(static_res.errors),
                )

        semantic_score = self.evaluate_semantic_alignment(prompt, code)

        dynamic_pass_score = 1.0 if (sandbox_res is None or sandbox_res.passed) else 0.0
        test_ratio = 1.0
        if sandbox_res is not None and sandbox_res.tests_total > 0:
            test_ratio = sandbox_res.tests_passed / sandbox_res.tests_total
        elif sandbox_res is not None and not sandbox_res.passed:
            test_ratio = 0.0

        w = self.config.weights
        denom = max(1e-6, w.sandbox_pass + w.test_ratio + w.static_quality + w.semantic_alignment)
        overall = (
            w.sandbox_pass * dynamic_pass_score
            + w.test_ratio * test_ratio
            + w.static_quality * static_res.static_score
            + w.semantic_alignment * semantic_score
        ) / denom

        passed = static_res.syntax_valid and not static_res.errors and (sandbox_res is None or sandbox_res.passed)
        return ValidationReport(
            passed=passed,
            static=static_res,
            sandbox=sandbox_res,
            semantic_score=semantic_score,
            overall_score=round(overall, 4),
            diagnostics=diagnostics,
        )
