"""GPU-native DPPO collector with separate actor and critic observations."""

from contextlib import nullcontext
import itertools
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist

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
    if "bc_state" in obs:
        inputs = {"state": obs["bc_state"], "critic": obs["critic"], "task": obs["policy"]}
        if obs["bc_previous"] is not None:
            inputs.update(previous_actions=obs["bc_previous"], previous_mask=obs["bc_previous_mask"])
        return inputs
    return {"state": obs["policy"].unsqueeze(1), "critic": obs["critic"]}


@torch.no_grad()
def collect(env, model, obs, transform, arm_dim, steps, episode_returns, episode_lengths,
            act_steps=1, ticks_per_target=1, episode_goals=None, tick_gamma=None):
    # Allocate the final time-major layout once. Concatenating full chains
    # would briefly double the largest allocation on the GPU.
    conditions = {
        key: value.new_empty((steps, *value.shape))
        for key, value in condition(obs).items()
    }
    values, rewards, ends = [], [], []
    total_reward = episode_returns.new_zeros(())
    return_sum = episode_returns.new_zeros(())
    length_sum = episode_lengths.new_zeros(())
    episodes = episode_lengths.new_zeros(())
    successes = episode_returns.new_zeros(())
    duration = act_steps * ticks_per_target
    discount = tick_gamma ** duration if tick_gamma is not None else 0.99
    trace = 0.95 ** duration if tick_gamma is not None else 0.95
    executed = []
    for tick in range(steps):
        # Isaac Lab can reuse its observation buffers on subsequent steps.
        cond = {key: conditions[key][tick].copy_(value) for key, value in condition(obs).items()}
        sample, old = model(cond, logprob_horizon=act_steps)
        if tick == 0:
            chains = sample.chains.new_empty((steps, *sample.chains.shape))
            logprobs = old.new_empty((steps, *old.shape))
        chains[tick].copy_(sample.chains)
        logprobs[tick].copy_(old)
        actions = sample.trajectories[:, :act_steps]
        commands = torch.cat(
            (actions[..., :arm_dim], actions[..., arm_dim:] @ transform), dim=-1
        ).clamp(-1, 1)
        del sample, old, actions
        values.append(model.critic(cond).flatten())
        active = torch.ones_like(episode_lengths, dtype=torch.bool)
        count = torch.zeros_like(episode_lengths)
        chunk_reward = torch.zeros_like(episode_returns)
        weight = 1.0
        for target in commands.unbind(1):
            count.add_(active)
            for _ in range(ticks_per_target):
                # Vectorized Isaac Gym resets lanes independently. Cancel stale
                # targets and pad reset lanes until the next policy decision.
                command = target if duration == 1 else target.masked_fill(~active[:, None], 0)
                obs, reward, terminated, truncated, extras = env.step(command)
                done = terminated | truncated
                chunk_reward.add_(reward.masked_fill(~active, 0), alpha=weight)
                if tick_gamma is not None:
                    weight *= tick_gamma
                active.logical_and_(~done)
                # Episode and throughput statistics count actual simulator ticks.
                total_reward.add_(reward.sum())
                episode_returns.add_(reward)
                episode_lengths.add_(1)
                return_sum.add_(torch.where(done, episode_returns, 0).sum())
                length_sum.add_(torch.where(done, episode_lengths, 0).sum())
                episodes.add_(done.sum())
                if episode_goals is not None:
                    # ADR can repeat a terminal objective while the reset is pending.
                    # Each native reach bonus records exactly one goal event.
                    episode_goals.add_(extras["episode_cumulative"]["reach_goal_rew"] > 0)
                    successes.add_(torch.where(done, episode_goals, 0).sum())
                    episode_goals.masked_fill_(done, 0)
                episode_returns.masked_fill_(done, 0)
                episode_lengths.masked_fill_(done, 0)
        executed.append(count)
        rewards.append(chunk_reward)
        ends.append(~active)

    # Treat time limits as terminal in this pilot. The auto-reset observation
    # belongs to the next episode and cannot bootstrap the previous one.
    next_value = model.critic(condition(obs)).flatten()
    advantage = torch.zeros_like(next_value)
    advantages = []
    for value, reward, end in zip(reversed(values), reversed(rewards), reversed(ends)):
        continuation = ~end
        delta = reward + discount * continuation * next_value - value
        advantage = delta + discount * trace * continuation * advantage
        advantages.append(advantage)
        next_value = value
    advantage = torch.cat(advantages[::-1])
    values = torch.cat(values)
    batch = (
        {key: tensor.flatten(0, 1) for key, tensor in conditions.items()},
        chains.flatten(0, 1),
        logprobs.flatten(0, 1),
        values,
        advantage,
        torch.cat(executed),
    )
    ticks = steps * act_steps * ticks_per_target * len(episode_lengths)
    return obs, batch, total_reward / ticks, return_sum, length_sum, episodes, successes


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


def scratch_actor(architecture, obs_dim, horizon):
    if architecture == "dppo_mlp":
        return DiffusionMLP(16, horizon, obs_dim)
    if architecture != "unet":
        raise ValueError(architecture)
    from model.diffusion.unet import Unet1D
    return Unet1D(action_dim=16, cond_dim=obs_dim, diffusion_step_embed_dim=16,
                  dim=64, dim_mults=(1, 2, 4), kernel_size=5, n_groups=8,
                  smaller_encoder=False, cond_predict_scale=True, groupnorm_eps=1e-4)


def build_model(obs, action_dim, device, actor=None, horizon=1,
                denoising_steps=DENOISING_STEPS, ft_denoising_steps=None):
    actor_dim = obs["policy"].shape[-1]
    critic_dim = obs["critic"].shape[-1]
    custom_actor = actor is not None
    return PPODiffusion(
        actor=actor if custom_actor else DiffusionMLP(action_dim, 1, actor_dim),
        critic=PrivilegedCritic(critic_dim, [256, 256]),
        horizon_steps=horizon,
        obs_dim=actor_dim,
        action_dim=action_dim,
        denoising_steps=denoising_steps,
        ft_denoising_steps=denoising_steps if ft_denoising_steps is None else ft_denoising_steps,
        gamma_denoising=1.0,
        clip_ploss_coef=0.1,
        clip_ploss_coef_base=0.1,
        randn_clip_value=float("inf"),
        denoised_clip_value=1.0 if custom_actor else None,
        min_sampling_denoising_std=0.1,
        min_logprob_denoising_std=0.1,
        device=device,
    )


def save_checkpoint(output, model, optimizer, transform, iteration):
    temporary = output / "checkpoint.tmp"
    torch.save(
        {"actor": model.actor_ft.state_dict(), "critic": model.critic.state_dict(),
         "optimizer": optimizer.state_dict(), "hand_transform": transform.cpu(),
         "iteration": iteration},
        temporary,
    )
    temporary.replace(output / "checkpoint.pt")


def average_gradients(parameters, world_size):
    gradients = [parameter.grad for parameter in parameters]
    flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
    dist.all_reduce(flat)
    flat.div_(world_size)
    for gradient, average in zip(gradients, flat.split([g.numel() for g in gradients])):
        gradient.copy_(average.view_as(gradient))


@torch.no_grad()
def verify_shared_parameters(parameters):
    local = torch.cat([p.flatten() for p in parameters])
    reference = local.clone()
    dist.broadcast(reference, src=0)
    mismatch = (local != reference).any().int()
    dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
    if mismatch.item():
        raise RuntimeError("Actor or critic diverged across ranks after the first update")


def train(env, args):
    _, _, arm_dim, hand_dim = TASKS[args.task]
    action_dim = arm_dim + hand_dim
    obs, _ = env.reset(seed=args.seed)
    torch.manual_seed(args.seed)
    act_steps = ticks_per_target = 1
    tick_gamma = None
    if getattr(args, "scratch_architecture", None):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        arch = args.scratch_architecture
        horizon = args.prediction_horizon
        act_steps = args.act_steps
        tick_gamma = 0.998
        actor = scratch_actor(arch, obs["policy"].shape[-1], horizon)
        model = build_model(obs, action_dim, args.device, actor, horizon, 20, 20)
        if args.rank == 0:
            record = dict(initialization="scratch", architecture=arch, horizon=horizon,
                          act_steps=act_steps, ticks_per_target=1, hz=30, replan_hz=30 / act_steps,
                          tick_gamma=tick_gamma, tick_lambda=0.95, denoise=20,
                          denoising_steps=20, ft_denoising_steps=20)
            (args.output / "scratch_model.json").write_text(json.dumps(record, indent=2) + "\n")
    elif getattr(args, "bc_checkpoint", None) is not None:
        from env.egostand_bc import JointHistoryEnv, load_actor
        if torch.device(args.device).type == "cuda":
            # Likelihoods are evaluated with different batch shapes in the
            # collector and learner. Keep both in FP32 for the warm start.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        actor, config, limits = load_actor(args, obs["policy"].shape[-1])
        env = JointHistoryEnv(env, limits, args, config)
        obs = env.initialize(obs)
        act_steps = config["act_steps"]
        ticks_per_target = config["ticks_per_target"]
        tick_gamma = 0.998  # Match DeXtreme PPO at the 30 Hz control clock.
        steps = config["denoise"]
        ft_steps = args.ft_denoising_steps if args.ft_denoising_steps is not None else steps
        if not 1 <= ft_steps <= steps:
            raise ValueError(f"Expected 1 to {steps} fine-tuned denoising steps")
        model = build_model(obs, action_dim, args.device, actor, config["horizon"], steps, ft_steps)
        if args.rank == 0:
            record = {**config, "tick_gamma": tick_gamma, "tick_lambda": 0.95, "denoising_steps": steps, "ft_denoising_steps": ft_steps}
            (args.output / "bc_model.json").write_text(json.dumps(record, indent=2) + "\n")
    else:
        model = build_model(obs, action_dim, args.device)
    parameters = list(model.actor_ft.parameters()) + list(model.critic.parameters())
    torch.manual_seed(args.seed + args.rank)
    primary = args.rank == 0
    distributed = args.world_size > 1
    transform, artifact = hand_transform(args.task, args.basis, args.prior, args.device)
    if primary:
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
    episode_returns = obs["policy"].new_zeros(args.num_envs)
    episode_lengths = episode_returns.new_zeros(args.num_envs, dtype=torch.int64)
    episode_goals = (torch.zeros_like(episode_lengths)
                     if args.task == "dextreme" and not args.mock else None)
    started = time.monotonic()
    metrics_file = (args.output / "metrics.jsonl").open("x") if primary else nullcontext()
    iterations = itertools.count(1) if args.iterations is None else range(1, args.iterations + 1)
    with metrics_file as metrics:
        for iteration in iterations:
            obs, batch, reward, return_sum, length_sum, count, successes = collect(
                env, model, obs, transform, arm_dim, args.rollout_steps,
                episode_returns, episode_lengths, act_steps, ticks_per_target, episode_goals, tick_gamma,
            )
            cond, chains, old_logprobs, values, advantage, executed = batch
            transitions = len(values)
            denoising_steps = model.ft_denoising_steps
            order = torch.randperm(transitions * denoising_steps, device=args.device)
            returns = advantage + values
            updates = math.ceil(len(order) / args.minibatch_size)
            if len(order) // updates < 2:
                raise ValueError("Increase minibatch size to avoid singleton advantage normalization")
            clip_sum = kl_sum = 0.0
            for minibatch, indices in enumerate(order.tensor_split(updates)):
                row, step = indices // denoising_steps, indices % denoising_steps
                inputs = {key: value[row] for key, value in cond.items()}
                previous, following = chains[row, step], chains[row, step + 1]
                old = old_logprobs[row, step]
                if minibatch == 0:
                    with torch.no_grad():
                        recomputed = model.get_logprobs_subsample(
                            inputs, previous, following, step
                        )
                        torch.testing.assert_close(recomputed[:, :act_steps], old, atol=1e-3, rtol=1e-3)
                pg, _, value_loss, clipfrac, kl, *_ = model.loss(
                    inputs, previous, following, step, returns[row], values[row],
                    advantage[row], old, reward_horizon=act_steps,
                    executed_steps=executed[row] if act_steps > 1 else None,
                )
                clip_sum += len(indices) * clipfrac
                kl_sum += len(indices) * kl
                loss = pg + 0.5 * value_loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite DPPO loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if distributed:
                    average_gradients(parameters, args.world_size)
                torch.nn.utils.clip_grad_norm_(
                    parameters, 1.0,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                if distributed and iteration == 1 and minibatch == 0:
                    verify_shared_parameters(parameters)
                    if primary:
                        print(f"Verified identical actor and critic on {args.world_size} ranks", flush=True)
            # Release rollout storage before collecting the next batch.
            del batch, cond, chains, old_logprobs
            stats = torch.stack((reward.double(), return_sum, length_sum, count, successes))
            # Equal-sized rollouts per rank. Count targets skipped after a terminal signal.
            diagnostics = stats.new_tensor([clip_sum / len(order), kl_sum / len(order)])
            diagnostics = torch.cat((diagnostics, (1 - executed.double().mean() / act_steps).view(1)))
            if distributed:
                dist.reduce(stats, dst=0)
                dist.reduce(diagnostics, dst=0)
            elapsed = time.monotonic() - started
            if primary:
                clip_rate, approx_kl, skipped = (diagnostics / args.world_size).tolist()
                reward_total, returns_total, lengths_total, episodes, goals = stats.tolist()
                row = {
                    "iteration": iteration,
                    "policy_decisions": iteration * args.num_envs * args.world_size * args.rollout_steps,
                    "environment_steps": (iteration * args.num_envs * args.world_size
                                          * args.rollout_steps * act_steps * ticks_per_target),
                    "elapsed_seconds": elapsed,
                    "info/optimizer_steps": iteration * updates,
                    "info/clip_fraction": clip_rate,
                    "info/approx_kl": approx_kl,
                    "info/skipped_target_fraction": skipped,
                    "mean_step_reward": reward_total / args.world_size,
                    "episodes": int(episodes),
                    "episode_return_sum": returns_total,
                    "episode_length_sum": int(lengths_total),
                }
                if args.task == "dextreme" and not args.mock:
                    row["completed_goals"] = int(goals)
                    row["goals_per_episode"] = goals / episodes if episodes else None
                metrics.write(json.dumps(row, allow_nan=False) + "\n")
                metrics.flush()
                print(f"iteration={iteration} mean_step_reward={row['mean_step_reward']:.5f}", flush=True)
                if args.checkpoint_every and iteration % args.checkpoint_every == 0:
                    save_checkpoint(args.output, model, optimizer, transform, iteration)
            if args.time_limit_seconds is not None:
                stop = elapsed >= args.time_limit_seconds
                if distributed:
                    signal = torch.tensor(primary and stop, device=args.device)
                    dist.broadcast(signal, src=0)
                    stop = signal.item()
                if stop:
                    break
    if primary:
        save_checkpoint(args.output, model, optimizer, transform, iteration)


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
