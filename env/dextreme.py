"""Bridge the pinned Isaac Gym task to the batched DPPO interface."""

import json
import os
from pathlib import Path

import torch


class DextremeEnv:
    def __init__(self, env, actor_fields, critic_fields):
        self.env = env
        self.actor_fields = tuple(actor_fields)
        self.critic_fields = tuple(critic_fields)

    def _observations(self, obs):
        return {
            "policy": torch.cat([obs[name] for name in self.actor_fields], dim=-1),
            "critic": torch.cat([obs[name] for name in self.critic_fields], dim=-1),
        }

    def reset(self, *, seed):
        self.env.reset()
        # The native task initializes and resets in pre_physics_step.
        action = torch.zeros((self.env.num_envs, 16), device=self.env.rl_device)
        obs, _, _, _ = self.env.step(action)
        return self._observations(obs), {}

    def step(self, action):
        obs, reward, done, extras = self.env.step(action)
        done = done.bool()
        timeout = extras["time_outs"].bool() & done
        return self._observations(obs), reward, done & ~timeout, timeout, extras

    def close(self):
        close = getattr(self.env, "close", None)
        if close is not None:
            close()


def make_dextreme(args, *, cameras=False):
    import isaacgymenvs
    from hydra import compose, initialize_config_dir
    from isaacgymenvs.utils.utils import set_seed

    manifest = json.loads((args.bundle / "manifest.json").read_text())
    if (
        manifest["study"] != {
            "benchmark": "dextreme", "hand": "allegro", "method": "joint_absolute",
            "k": None, "parameters": {},
        }
        or manifest["num_envs"] != args.num_envs
        or manifest["action_dim"] != 16
        or manifest["latent_obs_dim"] != 0
    ):
        raise ValueError("expected a joint-absolute Allegro bundle for --num-envs")
    os.environ["ACTION_BENCH_BUNDLE"] = str(args.bundle)
    seed = args.seed + getattr(args, "rank", 0)
    overrides = [
        "task=AllegroHandDextremeADR",
        f"seed={seed}",
        f"+task.rl_device={args.device}",
        f"task.env.numEnvs={args.num_envs}",
        "task.env.asset.assetFileName=urdf/kuka_allegro_description/allegro_v4_caps.urdf",
        "task.env.random_network_adversary.enable=False",
        "task.env.actionPenaltyScale=0",
        "task.env.actionDeltaPenaltyScale=0",
        "task.task.adr.params.action_delay_prob.init_range=[0,0]",
        "task.task.adr.params.action_delay_prob.limits=[0,0]",
        "task.task.adr.params.action_delay_prob.delta=0.0",
    ]
    if cameras:
        overrides.append("task.env.enableCameraSensors=True")
    cfg_dir = Path(isaacgymenvs.__file__).resolve().parent / "cfg"
    with initialize_config_dir(config_dir=str(cfg_dir)):
        cfg = compose(config_name="config", overrides=overrides)
    set_seed(seed)
    env = isaacgymenvs.make(
        seed=seed, task="AllegroHandDextremeADR", num_envs=args.num_envs,
        sim_device=args.device, rl_device=args.device, headless=True,
        force_render=False, cfg=cfg, graphics_device_id=0 if cameras else -1,
    )
    params = cfg.train.params
    return DextremeEnv(
        env, params.network.inputs, params.config.central_value_config.network.inputs
    )
