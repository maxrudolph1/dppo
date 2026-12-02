"""GPU-native one-step collector with separate actor and critic observations."""

import json
import math
from pathlib import Path

import torch

from model.common.critic import CriticObs
from model.diffusion.diffusion import DiffusionModel
from model.diffusion.diffusion_ppo import PPODiffusion
from model.diffusion.mlp_diffusion import DiffusionMLP


DENOISING_STEPS = 4
TASKS = {"dextreme": ("allegro", "right", 0, 16), "simtoolreal": ("sharpa", "left", 7, 22)}


def export_prior(task, path):
    """Export the normalized action transform and ordered layout from Action-Bench."""
    from action_bench import load_basis, load_eigendexplore, load_hand_layout

    hand, side, _, hand_dim = TASKS[task]
    layout = load_hand_layout(f"{hand}_{side}")
    noise = load_eigendexplore(hand, side=side, dtype=torch.float64)
    weighted = noise.log_scale.detach().exp()[:, None] * noise.basis
    covariance = 0.5 * torch.eye(hand_dim, dtype=torch.float64) + weighted.T @ weighted
    covariance = covariance / covariance.diagonal().mean()
    variances, directions = torch.linalg.eigh(covariance)
    transform = (directions * variances.sqrt()) @ directions.T
    record = {
        "task": task,
        "artifact": load_basis(hand, side=side).manifest.id,
        "joint_names": list(layout.joint_names),
        "lower": list(layout.joint_lower),
        "upper": list(layout.joint_upper),
        "transform": transform.tolist(),
    }
    with path.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def hand_transform(task, basis, prior, device):
    _, _, _, hand_dim = TASKS[task]
    if basis == "joint":
        return torch.eye(hand_dim, device=device), None
    record = json.loads(prior.read_text())
    transform = torch.tensor(record["transform"], dtype=torch.float64)
    if (
        record["task"] != task or not record["artifact"]
        or transform.shape != (hand_dim, hand_dim)
        or not torch.isfinite(transform).all()
        or not torch.allclose(transform, transform.T)
        or not (torch.linalg.eigvalsh(transform) > 0).all()
    ):
        raise ValueError("prior must contain a full-rank human transform for the selected task")
    return transform.to(device=device, dtype=torch.float32), record["artifact"]


def make_simtoolreal(num_envs, device, seed):
    import gymnasium as gym
    import yaml
    from action_bench.benchmarks.simtoolreal.adapter import SimToolRealAdapter
    from action_bench.benchmarks.simtoolreal.integration import validate_environment
    from action_bench.settings import Study
    from isaacsimenvs.tasks.simtoolreal.simtoolreal_env_cfg import SimToolRealEnvCfg

    task = "Isaacsimenvs-SimToolReal-Direct-v0"
    cfg = SimToolRealEnvCfg()
    overlay = Path(gym.spec(task).kwargs["env_cfg_yaml_entry_point"])
    cfg.from_dict(yaml.safe_load(overlay.read_text()))
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    cfg.seed = seed
    cfg.action.hand_moving_average = 0.1
    cfg.termination.success_tolerance = 0.075
    cfg.termination.tolerance_curriculum_start_frames = 0
    study = Study(benchmark="simtoolreal", hand="sharpa", method="joint_absolute")
    adapter = SimToolRealAdapter(study).wire(cfg, device=device)
    env = gym.make(task, cfg=cfg)
    try:
        validate_environment(env, adapter)
    except Exception:
        env.close()
        raise
    return env


class PrivilegedCritic(CriticObs):
    def forward(self, cond):
        return super().forward(cond["critic"])


def condition(obs):
    return {"state": obs["policy"].unsqueeze(1), "critic": obs["critic"]}


@torch.no_grad()
def collect(env, model, obs, transform, arm_dim, steps):
    conditions, chains, logprobs, values, rewards, ends = ([] for _ in range(6))
    for _ in range(steps):
        # Isaac Lab can reuse its observation buffers on subsequent steps.
        cond = {key: value.clone() for key, value in condition(obs).items()}
        sample = model(cond)
        action = sample.trajectories[:, 0]
        commands = torch.cat(
            (action[:, :arm_dim], action[:, arm_dim:] @ transform), dim=-1
        ).clamp(-1, 1)
        obs, reward, terminated, truncated, _ = env.step(commands)
        conditions.append(cond)
        chains.append(sample.chains)
        logprobs.append(
            model.get_logprobs(cond, sample.chains).unflatten(0, (-1, DENOISING_STEPS))
        )
        values.append(model.critic(cond).flatten())
        rewards.append(reward.clone())
        ends.append(terminated | truncated)

    # Treat time limits as terminal in this pilot. The auto-reset observation
    # belongs to the next episode and cannot bootstrap the previous one.
    next_value = model.critic(condition(obs)).flatten()
    advantage = torch.zeros_like(next_value)
    advantages = []
    for value, reward, end in zip(reversed(values), reversed(rewards), reversed(ends)):
        continuation = ~end
        delta = reward + 0.99 * continuation * next_value - value
        advantage = delta + 0.99 * 0.95 * continuation * advantage
        advantages.append(advantage)
        next_value = value
    advantage = torch.cat(advantages[::-1])
    values = torch.cat(values)
    batch = (
        {key: torch.cat([cond[key] for cond in conditions]) for key in conditions[0]},
        torch.cat(chains),
        torch.cat(logprobs),
        values,
        advantage,
    )
    return obs, batch, torch.stack(rewards).mean()


def pretrain_actor(model, args, transform, arm_dim, action_dim):
    """Fit the actor to paired SimToolReal observations and normalized commands."""
    import numpy as np

    with np.load(args.demonstrations, allow_pickle=False) as data:
        states = torch.as_tensor(data["states"], dtype=torch.float32)
        actions = torch.as_tensor(data["actions"], dtype=torch.float32)
    if (
        states.ndim != 2
        or states.shape[1] != model.obs_dim
        or actions.shape != (len(states), action_dim)
        or not len(states)
        or not torch.isfinite(states).all()
        or not torch.isfinite(actions).all()
        or actions.abs().max() > 1
    ):
        raise ValueError("expected finite policy states and normalized commands matching the selected task")
    encoder = torch.linalg.inv(transform)
    diffusion = DiffusionModel(
        model.actor_ft, 1, model.obs_dim, action_dim,
        denoising_steps=DENOISING_STEPS, device=args.device,
    )
    optimizer = torch.optim.Adam(model.actor_ft.parameters(), lr=1e-4)
    for _ in range(args.bc_steps):
        rows = torch.randint(len(states), (min(len(states), 256),))
        commands = actions[rows].to(args.device)
        encoded = torch.cat(
            (commands[:, :arm_dim], commands[:, arm_dim:] @ encoder), dim=-1
        )
        loss = diffusion.loss(encoded[:, None], {"state": states[rows, None].to(args.device)})
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite demonstration loss")
    model.actor.load_state_dict(model.actor_ft.state_dict())
    torch.save(model.actor_ft.state_dict(), args.output / "pretrained_actor.pt")
    print(f"demonstration_loss={loss.item():.5f}", flush=True)


def train(env, args):
    _, _, arm_dim, hand_dim = TASKS[args.task]
    action_dim = arm_dim + hand_dim
    obs, _ = env.reset(seed=args.seed)
    actor_dim = obs["policy"].shape[-1]
    critic_dim = obs["critic"].shape[-1]
    model = PPODiffusion(
        actor=DiffusionMLP(action_dim, 1, actor_dim),
        critic=PrivilegedCritic(critic_dim, [256, 256]),
        horizon_steps=1,
        obs_dim=actor_dim,
        action_dim=action_dim,
        denoising_steps=DENOISING_STEPS,
        ft_denoising_steps=DENOISING_STEPS,
        gamma_denoising=1.0,
        clip_ploss_coef=0.1,
        clip_ploss_coef_base=0.1,
        randn_clip_value=float("inf"),
        denoised_clip_value=None,
        min_sampling_denoising_std=0.1,
        min_logprob_denoising_std=0.1,
        device=args.device,
    )
    transform, artifact = hand_transform(args.task, args.basis, args.prior, args.device)
    (args.output / "prior.json").write_text(json.dumps({"artifact": artifact}) + "\n")
    if args.demonstrations is not None:
        pretrain_actor(model, args, transform, arm_dim, action_dim)
    if args.actor_weights is not None:
        weights = torch.load(args.actor_weights, map_location=args.device, weights_only=True)
        model.actor_ft.load_state_dict(weights)
        model.actor.load_state_dict(weights)
    optimizer = torch.optim.Adam(
        [{"params": model.actor_ft.parameters(), "lr": 1e-4},
         {"params": model.critic.parameters(), "lr": 1e-3}]
    )
    for iteration in range(1, args.iterations + 1):
        obs, batch, reward = collect(env, model, obs, transform, arm_dim, args.rollout_steps)
        cond, chains, old_logprobs, values, advantage = batch
        transitions = len(values)
        order = torch.randperm(transitions * DENOISING_STEPS, device=args.device)
        returns = advantage + values
        for minibatch, indices in enumerate(order.tensor_split(math.ceil(len(order) / 1024))):
            row, step = indices // DENOISING_STEPS, indices % DENOISING_STEPS
            inputs = {key: value[row] for key, value in cond.items()}
            previous, following = chains[row, step], chains[row, step + 1]
            old = old_logprobs[row, step]
            if minibatch == 0:
                with torch.no_grad():
                    recomputed = model.get_logprobs_subsample(
                        inputs, previous, following, step
                    )
                    torch.testing.assert_close(recomputed, old, atol=1e-3, rtol=1e-3)
            pg, _, value_loss, *_ = model.loss(
                inputs, previous, following, step, returns[row], values[row],
                advantage[row], old, reward_horizon=1,
            )
            loss = pg + 0.5 * value_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite DPPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.actor_ft.parameters()) + list(model.critic.parameters()), 1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
        print(f"iteration={iteration} mean_step_reward={reward.item():.5f}", flush=True)
    torch.save(
        {"actor": model.actor_ft.state_dict(), "critic": model.critic.state_dict(),
         "optimizer": optimizer.state_dict(), "hand_transform": transform.cpu()},
        args.output / "checkpoint.pt",
    )


class MockEnv:
    """Batched test environment with distinct critic inputs and auto-resets."""

    def __init__(self, num_envs, action_dim, device):
        self.state = torch.zeros(num_envs, action_dim, device=device)
        self.age = torch.zeros(num_envs, dtype=torch.int64, device=device)

    def _observe(self):
        return {"policy": self.state, "critic": torch.cat(
            (self.state, self.age[:, None] / 7), dim=-1
        )}

    def reset(self, *, seed):
        self.state.zero_()
        self.age.zero_()
        return self._observe(), {}

    def step(self, action):
        self.state.lerp_(action, 0.2)
        reward = -(self.state - 0.2).square().mean(dim=-1)
        self.age.add_(1)
        truncated = self.age >= 7
        self.age.masked_fill_(truncated, 0)
        self.state.masked_fill_(truncated[:, None], 0)
        return self._observe(), reward, torch.zeros_like(truncated), truncated, {}

    def close(self):
        pass
