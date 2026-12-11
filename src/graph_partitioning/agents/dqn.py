"""Standard masked DQN shared by the GraphSAGE and MLP action networks."""

import copy
import random
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from graph_partitioning.models.inputs import DecisionState, GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec, build_model
from graph_partitioning.utils.profile import Profile

from .replay_buffer import ReplayBuffer, Transition
from .phase5c import augment_transitions


@dataclass(frozen=True)
class DQNConfig:
    optimizer: str
    learning_rate: float
    loss: str
    discount: float
    replay_capacity: int
    batch_size: int
    warmup_transitions: int
    target_update_learner_steps: int
    update_every_environment_steps: int
    gradient_clip: float
    epsilon_start: float
    epsilon_end: float
    epsilon_decay_fraction: float

    def __post_init__(self):
        if self.optimizer != "adam" or self.loss != "huber" or self.discount != 1.0:
            raise ValueError("The approved DQN uses Adam, Huber loss, and gamma=1")
        if not 0 < self.batch_size <= self.replay_capacity or self.warmup_transitions < 0:
            raise ValueError("Invalid batch size, replay capacity, or warm-up")
        if min(self.learning_rate, self.target_update_learner_steps, self.update_every_environment_steps,
               self.gradient_clip, self.epsilon_decay_fraction) <= 0:
            raise ValueError("DQN intervals, optimizer rate, and clipping threshold must be positive")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1 or self.epsilon_decay_fraction > 1:
            raise ValueError("Invalid DQN epsilon schedule")

    def epsilon(self, steps: int, budget: int) -> float:
        if budget < 1 or steps < 0:
            raise ValueError("Invalid DQN step count or budget")
        progress = min(1.0, steps / (budget * self.epsilon_decay_fraction))
        return self.epsilon_end if progress >= 1 else self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress

    def should_update(self, steps: int, replay_size: int) -> bool:
        after_warmup = steps - self.warmup_transitions
        return (after_warmup > 0 and after_warmup % self.update_every_environment_steps == 0
                and replay_size >= max(self.warmup_transitions, self.batch_size))


def masked_values(q_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if q_values.shape != mask.shape or not mask.any(dim=1).all().item():
        raise ValueError("Every nonterminal state must have a valid action")
    return q_values.masked_fill(~mask, float("-inf"))


@torch.no_grad()
def bellman_targets(rewards: torch.Tensor, bootstrap: torch.Tensor, next_q: torch.Tensor | None,
                    next_mask: torch.Tensor | None, gamma: float) -> torch.Tensor:
    """Bootstrap only the indicated nonterminal rows. Truncation alone still bootstraps."""
    targets = rewards.clone()
    if bootstrap.any().item():
        if next_q is None or next_mask is None:
            raise ValueError("Nonterminal transitions require target Q-values and a mask")
        targets[bootstrap] += gamma * masked_values(next_q, next_mask).max(dim=1).values
    return targets


@torch.no_grad()
def double_bellman_targets(rewards: torch.Tensor, bootstrap: torch.Tensor,
                           online_next_q: torch.Tensor | None, target_next_q: torch.Tensor | None,
                           next_mask: torch.Tensor | None, gamma: float) -> torch.Tensor:
    """Masked Double DQN targets; Q tensors contain only bootstrap rows."""
    targets = rewards.clone()
    count = int(bootstrap.sum().item())
    if count:
        if online_next_q is None or target_next_q is None or next_mask is None:
            raise ValueError("Nonterminal transitions require online/target Q-values and a mask")
        if online_next_q.shape != target_next_q.shape or online_next_q.ndim != 2:
            raise ValueError("Online and target next-state Q-value shapes must match")
        if online_next_q.shape[0] != count or next_mask.shape != online_next_q.shape:
            raise ValueError("Next-state Q-values and masks must contain only bootstrap rows")
        action = masked_values(online_next_q, next_mask).argmax(dim=1, keepdim=True)
        selected = target_next_q.gather(1, action).squeeze(1)
        targets[bootstrap] += gamma * selected
    return targets


def huber_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.huber_loss(predictions, targets, delta=1.0)


def greedy_action(model, spec: ModelSpec, state: DecisionState, store: GraphStore,
                  device: torch.device, profile: Profile | None = None) -> int:
    # For a forced move the only valid index is the argmax of every masked policy.
    valid = [i for i, allowed in enumerate(state.action_mask) if allowed]
    if not valid or state.terminal:
        raise ValueError("Action selection requires a nonterminal state with a valid action")
    if len(valid) == 1:
        return valid[0]
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            inputs = model_batch([state], store, graph=spec.uses_graph, device=device, profile=profile)
            if profile is None:
                q_values = model(inputs)
            else:
                with profile.measure("action_forward", synchronize=True):
                    q_values = model(inputs)
            return int(masked_values(q_values, inputs.mask).argmax(dim=1).item())
    finally:
        model.train(was_training)


class DQNAgent:
    def __init__(self, spec: ModelSpec, config: DQNConfig, device: torch.device | str, seed: int, *,
                 target_algorithm: str = "standard", label_swap_augmentation: bool = False,
                 augmentation_seed: int | None = None) -> None:
        if spec.method == "imitation":
            raise ValueError("The imitation classifier is trained separately")
        if target_algorithm not in {"standard", "double"}:
            raise ValueError("target_algorithm must be 'standard' or 'double'")
        if target_algorithm == "double" and label_swap_augmentation:
            raise ValueError("Double DQN and label-swap augmentation are separate Phase 5C experiments")
        self.spec, self.config = spec, config
        self.target_algorithm = target_algorithm
        self.label_swap_augmentation = label_swap_augmentation
        self.device = torch.device(device)
        self.online = build_model(spec).to(self.device)
        self.target = copy.deepcopy(self.online).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.exploration = random.Random(seed)
        self.replay = ReplayBuffer(config.replay_capacity, seed + 1)
        self.augmentation_rng = random.Random(seed + 2 if augmentation_seed is None else augmentation_seed)
        self.updates = 0
        self.profile = Profile(self.device)
        self.diagnostics = False
        self.last_exploratory = False

    def action(self, state: DecisionState, store: GraphStore, epsilon: float = 0.0) -> int:
        if state.terminal or not any(state.action_mask):
            raise ValueError("Action selection requires a nonterminal state with a valid action")
        self.last_exploratory = epsilon > 0 and self.exploration.random() < epsilon
        if self.last_exploratory:
            return self.exploration.choice([i for i, allowed in enumerate(state.action_mask) if allowed])
        return greedy_action(self.online, self.spec, state, store, self.device, self.profile)

    def learn(self, store: GraphStore, transitions: list[Transition] | None = None) -> dict:
        if transitions is None:
            with self.profile.measure("replay_sampling"):
                transitions = self.replay.sample(self.config.batch_size)
        if not transitions:
            raise ValueError("A learner update requires transitions")
        if self.label_swap_augmentation:
            transitions = augment_transitions(transitions, self.augmentation_rng, probability=0.5)
        batch = model_batch([t.state for t in transitions], store, graph=self.spec.uses_graph,
                            device=self.device, profile=self.profile)
        next_states = [t.next_state for t in transitions if not t.terminated]
        rewards = torch.tensor([t.reward for t in transitions], dtype=torch.float32, device=self.device)
        bootstrap = torch.tensor([not t.terminated for t in transitions], device=self.device)
        actions = torch.tensor([t.action for t in transitions], dtype=torch.long, device=self.device)
        self.online.train()
        self.target.eval()
        self.optimizer.zero_grad(set_to_none=True)
        with self.profile.measure("learner_forward", synchronize=True):
            values = self.online(batch)
            picked = values.gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_q, next_mask = None, None
            if next_states:
                next_batch = model_batch(next_states, store, graph=self.spec.uses_graph,
                                         device=self.device, profile=self.profile)
                if self.target_algorithm == "double":
                    was_training = self.online.training
                    self.online.eval()
                    try:
                        with self.profile.measure("target_action_forward", synchronize=True):
                            online_next_q = self.online(next_batch)
                    finally:
                        self.online.train(was_training)
                    with self.profile.measure("target_forward", synchronize=True):
                        next_q = self.target(next_batch)
                    targets = double_bellman_targets(
                        rewards, bootstrap, online_next_q, next_q, next_batch.mask, self.config.discount)
                else:
                    with self.profile.measure("target_forward", synchronize=True):
                        next_q, next_mask = self.target(next_batch), next_batch.mask
                    targets = bellman_targets(rewards, bootstrap, next_q, next_mask, self.config.discount)
            else:
                targets = (double_bellman_targets(rewards, bootstrap, None, None, None, self.config.discount)
                           if self.target_algorithm == "double" else
                           bellman_targets(rewards, bootstrap, None, None, self.config.discount))
        loss = huber_loss(picked, targets)
        with self.profile.measure("backward", synchronize=True):
            loss.backward()
            gradient_stats = {}
            if self.diagnostics:
                for name in ("encoder", "head"):
                    module = getattr(self.online, name, None)
                    if module is not None:
                        norms = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
                        if norms:
                            gradient_stats[f"{name}_gradient_norm"] = torch.stack(norms).norm()
            total_norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.config.gradient_clip,
                                                        error_if_nonfinite=True)
        with self.profile.measure("optimizer", synchronize=True):
            self.optimizer.step()
        self.updates += 1
        synchronized = self.updates % self.config.target_update_learner_steps == 0
        if synchronized:
            self.target.load_state_dict(self.online.state_dict())
        result = {"loss": float(loss.detach().item()), "gradient_norm_before_clip": float(total_norm.item()),
                  "learner_updates": self.updates}
        if self.diagnostics:
            rows = torch.column_stack((values.detach(), targets - picked.detach(), bootstrap)).cpu().numpy()
            result.update(target_synchronized=synchronized, q_mean=rows[:, :2].mean(0).tolist(),
                          q_gap_abs_mean=float(abs(rows[:, 0] - rows[:, 1]).mean()),
                          td_terminal=rows[rows[:, 3] == 0, 2].tolist(),
                          td_nonterminal=rows[rows[:, 3] == 1, 2].tolist(),
                          **{name: value.item() for name, value in gradient_stats.items()})
        return result
