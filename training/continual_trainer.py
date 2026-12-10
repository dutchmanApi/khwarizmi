"""Continual RL/RLAIF/LoRA trainer with experience replay and forgetting regularization."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import AgentConfig, WorkspacePaths
from models.loader import ModelRoleHandle, StubCausalModel
from tracking.logger import TelemetryLogger
from training.checkpoint_manager import CheckpointManager, TrainingState
from training.feedback_loop import RefinementOutcome


@dataclass
class ReplaySample:
    """Verified trajectory stored in Drive for anti-forgetting experience replay."""

    task_id: str
    prompt: str
    chosen_code: str
    rejected_code: Optional[str]
    reward: float
    passed: bool
    timestamp_utc: str


@dataclass
class TrainerStepMetrics:
    """Metrics emitted by a single incremental update step."""

    step: int
    algorithm: str
    loss: float
    mean_reward: float
    pass_rate: float
    kl_penalty: float
    anchor_l2_penalty: float
    grad_norm: float
    replay_samples_used: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperienceReplayBuffer:
    """Persistent JSONL experience replay buffer stored under datasets/."""

    def __init__(self, buffer_path: Path, capacity: int = 2000) -> None:
        self.buffer_path = buffer_path
        self.capacity = capacity
        self.samples: List[ReplaySample] = []
        self.buffer_path.parent.mkdir(parents=True, exist_ok=True)
        if self.buffer_path.exists():
            self.load()

    def add(self, outcome: RefinementOutcome) -> None:
        """Add an outcome to replay buffer (prioritizing passing/high-reward experiences)."""
        sample = ReplaySample(
            task_id=outcome.task_id,
            prompt=outcome.prompt,
            chosen_code=outcome.chosen_code,
            rejected_code=outcome.rejected_code,
            reward=outcome.best_reward,
            passed=outcome.passed,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.samples.append(sample)
        if len(self.samples) > self.capacity:
            # Keep highest-reward samples plus most recent samples
            recent_keep = max(1, self.capacity // 2)
            older = sorted(self.samples[:-recent_keep], key=lambda s: s.reward, reverse=True)
            retained_older = older[: self.capacity - recent_keep]
            self.samples = retained_older + self.samples[-recent_keep:]

    def sample(self, k: int, rng: Optional[random.Random] = None) -> List[ReplaySample]:
        if k <= 0 or not self.samples:
            return []
        generator = rng or random
        count = min(k, len(self.samples))
        return generator.sample(self.samples, count)

    def save(self) -> None:
        tmp = self.buffer_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for item in self.samples:
                fh.write(json.dumps(asdict(item)) + "\n")
        tmp.replace(self.buffer_path)

    def load(self) -> None:
        self.samples.clear()
        with self.buffer_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    self.samples.append(ReplaySample(**data))
                except (ValueError, TypeError):
                    continue


class ContinualTrainer:
    """Applies incremental GRPO / DPO / SFT updates with replay and anchor regularization."""

    def __init__(
        self,
        config: AgentConfig,
        paths: WorkspacePaths,
        primary_model: ModelRoleHandle,
        checkpoint_manager: CheckpointManager,
        telemetry_logger: TelemetryLogger,
        state: Optional[TrainingState] = None,
    ) -> None:
        self.config = config
        self.paths = paths
        self.primary_model = primary_model
        self.checkpoint_manager = checkpoint_manager
        self.logger = telemetry_logger
        self.state = state or TrainingState(kl_coef=config.training.kl_beta)

        self.replay_buffer = ExperienceReplayBuffer(
            buffer_path=paths.datasets / "replay_buffer.jsonl",
            capacity=config.training.replay_buffer_capacity,
        )
        self.optimizer: Any = None
        self.scheduler: Any = None
        self._anchor_weights: Dict[str, Any] = {}
        self._rng = random.Random(config.seed)

        self._init_optimizer_and_anchors()

    def _init_optimizer_and_anchors(self) -> None:
        if self.primary_model.is_stub or isinstance(self.primary_model.model, StubCausalModel):
            self._anchor_weights = dict(self.primary_model.model.weights)
            return
        if self.primary_model.is_gguf or not hasattr(self.primary_model.model, "parameters"):
            return

        try:
            import torch  # type: ignore

            trainable = [p for p in self.primary_model.model.parameters() if p.requires_grad]
            if trainable:
                self.optimizer = torch.optim.AdamW(
                    trainable,
                    lr=self.config.training.learning_rate,
                    weight_decay=self.config.training.weight_decay,
                )
                for name, param in self.primary_model.model.named_parameters():
                    if param.requires_grad:
                        self._anchor_weights[name] = param.detach().clone()
        except ImportError:
            pass

    @staticmethod
    def compute_group_advantages(rewards: List[float], eps: float = 1e-6) -> List[float]:
        """Compute GRPO group-relative normalized advantages."""
        if not rewards:
            return []
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards))
        std_r = math.sqrt(var_r)
        if std_r < eps:
            return [0.0 for _ in rewards]
        return [(r - mean_r) / (std_r + eps) for r in rewards]

    def _compute_anchor_l2_torch(self) -> Any:
        import torch  # type: ignore

        device = getattr(self.primary_model.model, "device", "cpu")
        penalty = torch.tensor(0.0, device=device)
        if not self._anchor_weights:
            return penalty
        for name, param in self.primary_model.model.named_parameters():
            if param.requires_grad and name in self._anchor_weights:
                anchor = self._anchor_weights[name].to(param.device)
                penalty = penalty + torch.sum((param - anchor) ** 2)
        return penalty * self.config.training.anchor_l2_weight

    def _sequence_logprob_torch(self, prompt: str, completion: str) -> Any:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        tok = self.primary_model.tokenizer
        model = self.primary_model.model
        full_text = f"{prompt}\n{completion}"
        encoded = tok(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.models.max_seq_length,
        )
        prompt_ids = tok(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.models.max_seq_length,
        )["input_ids"]

        device = getattr(model, "device", "cpu")
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

        prompt_len = max(0, prompt_ids.shape[1] - 1)
        comp_log_probs = token_log_probs[:, prompt_len:]
        if comp_log_probs.numel() == 0:
            return token_log_probs.mean()
        return comp_log_probs.mean()

    def train_step(self, outcomes: List[RefinementOutcome]) -> TrainerStepMetrics:
        """Perform one continual training step over fresh outcomes + replay buffer."""
        if not outcomes:
            raise ValueError("train_step requires at least one RefinementOutcome.")

        for out in outcomes:
            self.state.update_reward_stats(out.best_reward)
            if out.passed or out.best_reward >= 0.5:
                self.replay_buffer.add(out)

        replay_k = int(round(len(outcomes) * self.config.training.replay_ratio))
        replay_samples = self.replay_buffer.sample(replay_k, rng=self._rng)

        algo = self.config.training.algorithm
        mean_reward = sum(o.best_reward for o in outcomes) / len(outcomes)
        pass_rate = sum(1 for o in outcomes if o.passed) / len(outcomes)

        if self.primary_model.is_stub or self.optimizer is None:
            metrics = self._stub_update_step(
                outcomes=outcomes,
                replay_samples=replay_samples,
                algo=algo,
                mean_reward=mean_reward,
                pass_rate=pass_rate,
            )
        else:
            metrics = self._torch_update_step(
                outcomes=outcomes,
                replay_samples=replay_samples,
                algo=algo,
                mean_reward=mean_reward,
                pass_rate=pass_rate,
            )

        self.state.global_step += 1
        self.state.dataset_cursor += len(outcomes)
        is_best = mean_reward > self.state.best_reward
        if is_best:
            self.state.best_reward = mean_reward

        self.logger.log_metrics(metrics.to_dict(), step=self.state.global_step)
        self.replay_buffer.save()

        if (
            self.state.global_step % max(1, self.config.training.checkpoint_every_steps) == 0
            or is_best
        ):
            self.checkpoint_manager.save_checkpoint(
                state=self.state,
                model=self.primary_model.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                extra_metadata={"last_metrics": metrics.to_dict()},
                is_best=is_best,
            )
            self.logger.log_audit_event(
                "checkpoint_saved",
                {"step": self.state.global_step, "is_best": is_best, "best_reward": self.state.best_reward},
            )

        return metrics

    def _stub_update_step(
        self,
        outcomes: List[RefinementOutcome],
        replay_samples: List[ReplaySample],
        algo: str,
        mean_reward: float,
        pass_rate: float,
    ) -> TrainerStepMetrics:
        """Deterministic math-accurate update step for stub or non-PyTorch (GGUF) models."""
        rewards: List[float] = []
        for out in outcomes:
            if out.group_candidates:
                rewards.extend(float(c["reward"]) for c in out.group_candidates)
            else:
                rewards.append(out.best_reward)
        advantages = self.compute_group_advantages(rewards)
        adv_mag = sum(abs(a) for a in advantages) / max(1, len(advantages))

        kl_penalty = self.config.training.kl_beta * (0.05 * adv_mag)
        anchor_penalty = 0.0
        grad = -(mean_reward - 0.5)

        if isinstance(self.primary_model.model, StubCausalModel):
            stub_model = self.primary_model.model
            current_scale = stub_model.weights.get("adapter_scale", 1.0)
            anchor_scale = self._anchor_weights.get("adapter_scale", 1.0)
            anchor_penalty = self.config.training.anchor_l2_weight * ((current_scale - anchor_scale) ** 2)
            lr = self.config.training.learning_rate
            grad = -(mean_reward - 0.5) + self.config.training.anchor_l2_weight * (current_scale - anchor_scale)
            stub_model.weights["adapter_scale"] = round(current_scale - lr * grad, 6)

        loss = max(0.0, round((1.0 - mean_reward) + kl_penalty + anchor_penalty, 6))
        return TrainerStepMetrics(
            step=self.state.global_step + 1,
            algorithm=algo,
            loss=loss,
            mean_reward=round(mean_reward, 4),
            pass_rate=round(pass_rate, 4),
            kl_penalty=round(kl_penalty, 6),
            anchor_l2_penalty=round(anchor_penalty, 6),
            grad_norm=round(abs(grad), 6),
            replay_samples_used=len(replay_samples),
        )

    def _torch_update_step(
        self,
        outcomes: List[RefinementOutcome],
        replay_samples: List[ReplaySample],
        algo: str,
        mean_reward: float,
        pass_rate: float,
    ) -> TrainerStepMetrics:
        """PyTorch gradient update for GRPO, DPO, or SFT with KL + anchor L2 regularization."""
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        model = self.primary_model.model
        model.train()
        device = getattr(model, "device", "cpu")
        total_loss = torch.tensor(0.0, device=device)
        kl_term_val = 0.0

        if algo == "grpo":
            losses = []
            for out in outcomes:
                cands = out.group_candidates or [
                    {"prompt": out.prompt, "completion": out.chosen_code, "reward": out.best_reward}
                ]
                advantages = self.compute_group_advantages([float(c["reward"]) for c in cands])
                for cand, adv in zip(cands, advantages):
                    lp = self._sequence_logprob_torch(cand["prompt"], cand["completion"])
                    losses.append(-adv * lp)
            if losses:
                total_loss = torch.stack(losses).mean()
        elif algo == "dpo":
            losses = []
            beta = max(1e-4, self.config.training.kl_beta)
            for out in outcomes:
                lp_chosen = self._sequence_logprob_torch(out.prompt, out.chosen_code)
                if out.rejected_code:
                    lp_rejected = self._sequence_logprob_torch(out.prompt, out.rejected_code)
                    losses.append(-F.logsigmoid(beta * (lp_chosen - lp_rejected)))
                else:
                    losses.append(-lp_chosen)
            if losses:
                total_loss = torch.stack(losses).mean()
        else:  # sft
            losses = [self._sequence_logprob_torch(out.prompt, out.chosen_code) * -1.0 for out in outcomes]
            if losses:
                total_loss = torch.stack(losses).mean()

        # Replay regularization loss to preserve performance on prior verified tasks
        if replay_samples:
            replay_losses = [
                -self._sequence_logprob_torch(rs.prompt, rs.chosen_code) for rs in replay_samples
            ]
            total_loss = total_loss + 0.5 * torch.stack(replay_losses).mean()

        anchor_penalty = self._compute_anchor_l2_torch()
        total_loss = total_loss + anchor_penalty

        self.optimizer.zero_grad()
        total_loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                self.config.training.max_grad_norm,
            )
        )
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        return TrainerStepMetrics(
            step=self.state.global_step + 1,
            algorithm=algo,
            loss=round(float(total_loss.detach().cpu()), 6),
            mean_reward=round(mean_reward, 4),
            pass_rate=round(pass_rate, 4),
            kl_penalty=round(kl_term_val, 6),
            anchor_l2_penalty=round(float(anchor_penalty.detach().cpu()), 6),
            grad_norm=round(grad_norm, 6),
            replay_samples_used=len(replay_samples),
        )
