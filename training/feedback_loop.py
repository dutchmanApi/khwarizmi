"""Closed-loop multi-step reasoning, fault-driven refinement, and RLAIF reward scoring."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from config.settings import AgentConfig
from models.loader import ModelRoleHandle, StubCausalModel
from verification.validator import CodeValidator, ValidationReport


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(response: str) -> str:
    """Extract Python code from fenced markdown blocks or return raw response."""
    matches = _CODE_BLOCK_RE.findall(response)
    if matches:
        # Prefer the last complete Python block when reasoning precedes final code
        return matches[-1].strip()
    return response.strip()


def extract_reasoning_trace(response: str) -> str:
    """Extract explanatory / chain-of-thought reasoning outside fenced code blocks."""
    cleaned = _CODE_BLOCK_RE.sub("", response).strip()
    return cleaned


@dataclass
class RewardBreakdown:
    """Decomposed reward signal combining sandbox, static, semantic, and critic signals."""

    sandbox_pass: float
    test_ratio: float
    static_quality: float
    semantic_alignment: float
    critic_reward: float
    boundary_penalty: float
    total_reward: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class CandidateAttempt:
    """Single synthesis and verification attempt inside the closed-loop refiner."""

    attempt_index: int
    raw_response: str
    reasoning_trace: str
    code: str
    report: ValidationReport
    reward: RewardBreakdown


@dataclass
class RefinementOutcome:
    """Complete closed-loop trajectory and preference/group outputs for a task."""

    task_id: str
    prompt: str
    best_code: str
    best_reward: float
    passed: bool
    attempts: List[CandidateAttempt] = field(default_factory=list)
    chosen_code: str = ""
    rejected_code: Optional[str] = None
    group_candidates: List[Dict[str, Any]] = field(default_factory=list)


class ClosedLoopRefiner:
    """Drives iterative logical reasoning, verification, and reward computation."""

    def __init__(
        self,
        config: AgentConfig,
        primary_model: ModelRoleHandle,
        validator: CodeValidator,
        rl_critic_model: Optional[ModelRoleHandle] = None,
    ) -> None:
        self.config = config
        self.primary_model = primary_model
        self.validator = validator
        self.rl_critic_model = rl_critic_model

    def _build_initial_prompt(self, task_prompt: str) -> str:
        return (
            "You are an autonomous software synthesis and formal verification agent.\n"
            "First reason step-by-step about edge cases, invariants, and time/space complexity.\n"
            "Then provide clean, self-contained, type-annotated Python code inside a ```python block.\n\n"
            f"Task:\n{task_prompt}\n"
        )

    def _build_refinement_prompt(
        self,
        task_prompt: str,
        previous_code: str,
        report: ValidationReport,
        step_idx: int,
    ) -> str:
        diag_text = "\n".join(f"- {d}" for d in report.diagnostics) or "- Unknown failure"
        stderr_snippet = report.sandbox.stderr[:800] if report.sandbox and report.sandbox.stderr else ""
        fault_cat = report.sandbox.fault_category if report.sandbox else "static_failure"
        return (
            f"Refinement Iteration {step_idx}:\n"
            "Your previous solution failed automated verification.\n"
            f"Fault Category: {fault_cat}\n"
            f"Diagnostics:\n{diag_text}\n"
            + (f"Sandbox stderr:\n{stderr_snippet}\n" if stderr_snippet else "")
            + f"\nOriginal Task:\n{task_prompt}\n\n"
            f"Previous Code:\n```python\n{previous_code}\n```\n\n"
            "Diagnose the root cause logically, fix all static/dynamic faults, and return the full "
            "corrected implementation inside a ```python block.\n"
        )

    def score_with_critic(self, task_prompt: str, code: str, report: ValidationReport) -> float:
        """Score solution quality using configured rl_critic_model_id or deterministic rubric."""
        if self.rl_critic_model is not None:
            if self.rl_critic_model.is_stub or isinstance(self.rl_critic_model.model, StubCausalModel):
                return self.rl_critic_model.model.score_text(task_prompt, code)

            critic_prompt = (
                "Rate the correctness, edge-case safety, and clarity of this Python solution "
                "from 0.0 to 1.0. Reply with ONLY a decimal number between 0.0 and 1.0.\n\n"
                f"Task:\n{task_prompt}\n\nCode:\n{code}\n\n"
                f"Sandbox Passed: {report.passed}\nScore:"
            )
            raw = self.rl_critic_model.generate(critic_prompt, max_new_tokens=16, temperature=0.0)
            match = re.search(r"(0(?:\.\d+)?|1(?:\.0+)?)", raw)
            if match:
                return max(0.0, min(1.0, float(match.group(1))))

        # Deterministic rubric critic fallback
        score = 0.5
        if report.passed:
            score += 0.3
        if report.static.has_docstrings:
            score += 0.1
        if not report.static.warnings:
            score += 0.1
        return round(min(1.0, score), 4)

    def compute_reward(
        self,
        task_prompt: str,
        code: str,
        report: ValidationReport,
    ) -> RewardBreakdown:
        """Convert validation and AI-critic signals into a bounded composite reward."""
        w = self.config.validation.weights
        sandbox_pass = 1.0 if (report.sandbox and report.sandbox.passed) else 0.0
        if report.sandbox and report.sandbox.tests_total > 0:
            test_ratio = report.sandbox.tests_passed / report.sandbox.tests_total
        else:
            test_ratio = sandbox_pass

        static_quality = report.static.static_score
        semantic_alignment = report.semantic_score
        critic_reward = self.score_with_critic(task_prompt, code, report)

        boundary_penalty = 0.0
        if report.sandbox and report.sandbox.fault_category == "boundary_violation":
            boundary_penalty = 0.5

        total_weight = max(
            1e-6,
            w.sandbox_pass + w.test_ratio + w.static_quality + w.semantic_alignment + w.critic_reward,
        )
        weighted = (
            w.sandbox_pass * sandbox_pass
            + w.test_ratio * test_ratio
            + w.static_quality * static_quality
            + w.semantic_alignment * semantic_alignment
            + w.critic_reward * critic_reward
        ) / total_weight

        total = round(max(-1.0, min(1.0, weighted - boundary_penalty)), 4)
        return RewardBreakdown(
            sandbox_pass=sandbox_pass,
            test_ratio=round(test_ratio, 4),
            static_quality=static_quality,
            semantic_alignment=semantic_alignment,
            critic_reward=critic_reward,
            boundary_penalty=boundary_penalty,
            total_reward=total,
        )

    def run_task(
        self,
        task_prompt: str,
        tests: Optional[str] = None,
        task_id: Optional[str] = None,
        num_group_samples: Optional[int] = None,
    ) -> RefinementOutcome:
        """Synthesize, verify, and iteratively refine solutions for a programming task."""
        tid = task_id or uuid.uuid4().hex[:10]
        max_steps = max(1, self.config.training.max_refinement_steps)
        group_k = num_group_samples or (
            self.config.training.num_generations_per_prompt
            if self.config.training.algorithm == "grpo"
            else 1
        )

        attempts: List[CandidateAttempt] = []
        group_candidates: List[Dict[str, Any]] = []

        # Initial group generation (k=1 for SFT/greedy, k=G for GRPO)
        print(f"[Task:{tid}] Planning & synthesizing {group_k} initial candidate(s)...", flush=True)
        init_prompt = self._build_initial_prompt(task_prompt)
        for sample_idx in range(group_k):
            print(f"[Task:{tid}] Generating candidate {sample_idx + 1}/{group_k}...", flush=True)
            temp = self.config.models.temperature if sample_idx == 0 else max(0.3, self.config.models.temperature)
            raw = self.primary_model.generate(
                init_prompt,
                max_new_tokens=self.config.models.max_new_tokens,
                temperature=temp,
                top_p=self.config.models.top_p,
            )
            code = extract_python_code(raw)
            reasoning = extract_reasoning_trace(raw)
            print(f"[Task:{tid}] Validating candidate {sample_idx + 1}/{group_k} in sandbox...", flush=True)
            report = self.validator.validate(task_prompt, code, tests=tests)
            reward = self.compute_reward(task_prompt, code, report)
            print(
                f"[Task:{tid}] Candidate {sample_idx + 1}/{group_k} -> passed={report.passed}, reward={reward.total_reward}",
                flush=True,
            )
            attempt = CandidateAttempt(
                attempt_index=len(attempts),
                raw_response=raw,
                reasoning_trace=reasoning,
                code=code,
                report=report,
                reward=reward,
            )
            attempts.append(attempt)
            group_candidates.append(
                {
                    "prompt": init_prompt,
                    "completion": raw,
                    "code": code,
                    "reward": reward.total_reward,
                    "passed": report.passed,
                }
            )

        # Iterative fault-driven refinement starting from the best attempt so far
        current_best = max(attempts, key=lambda a: a.reward.total_reward)
        for refine_step in range(1, max_steps):
            if current_best.report.passed and current_best.reward.total_reward >= 0.9:
                break

            print(
                f"[Task:{tid}] Refinement {refine_step}/{max_steps - 1}: analyzing diagnostics and repairing faults...",
                flush=True,
            )
            ref_prompt = self._build_refinement_prompt(
                task_prompt,
                current_best.code,
                current_best.report,
                step_idx=refine_step,
            )
            raw = self.primary_model.generate(
                ref_prompt,
                max_new_tokens=self.config.models.max_new_tokens,
                temperature=self.config.models.temperature,
                top_p=self.config.models.top_p,
            )
            code = extract_python_code(raw)
            reasoning = extract_reasoning_trace(raw)
            report = self.validator.validate(task_prompt, code, tests=tests)
            reward = self.compute_reward(task_prompt, code, report)
            print(
                f"[Task:{tid}] Refinement {refine_step} -> passed={report.passed}, reward={reward.total_reward}",
                flush=True,
            )
            attempt = CandidateAttempt(
                attempt_index=len(attempts),
                raw_response=raw,
                reasoning_trace=reasoning,
                code=code,
                report=report,
                reward=reward,
            )
            attempts.append(attempt)
            group_candidates.append(
                {
                    "prompt": ref_prompt,
                    "completion": raw,
                    "code": code,
                    "reward": reward.total_reward,
                    "passed": report.passed,
                }
            )
            if attempt.reward.total_reward >= current_best.reward.total_reward:
                current_best = attempt

        sorted_attempts = sorted(attempts, key=lambda a: a.reward.total_reward)
        worst_attempt = sorted_attempts[0]
        best_attempt = sorted_attempts[-1]

        rejected_code = (
            worst_attempt.code
            if len(sorted_attempts) > 1 and worst_attempt.code != best_attempt.code
            else None
        )

        return RefinementOutcome(
            task_id=tid,
            prompt=task_prompt,
            best_code=best_attempt.code,
            best_reward=best_attempt.reward.total_reward,
            passed=best_attempt.report.passed,
            attempts=attempts,
            chosen_code=best_attempt.code,
            rejected_code=rejected_code,
            group_candidates=group_candidates,
        )
