"""Adapt a pretrained EgoStand actor to the DeXtreme control interface."""

import hashlib
import json
import sys

import torch


# DPPO Robomimic Transport presets, in target samples.
PREDICTION_HORIZON = {"dppo_mlp": 8, "unet": 16}


HOST_JOINTS = tuple(
    f"{finger}_joint_{index}" for finger in ("index", "middle", "ring", "thumb")
    for index in range(4)
)


def load_actor(args, task_dim):
    sys.path.insert(0, str(args.bc_source))
    from policy import PoseDenoiser

    saved = torch.load(args.bc_checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if config["architecture"] not in ("unet", "dppo_mlp") or config["action_dim"] != 16:
        raise ValueError("Expected a 16-DoF EgoStand U-Net or MLP")
    horizon = PREDICTION_HORIZON[config["architecture"]]
    if config["history"] != 4 or config["previous"] not in (0, 4) or config["hz"] not in (6, 10):
        raise ValueError("Expected 6 or 10 Hz, four poses and zero or four previous commands")
    if config["horizon"] not in (8, horizon):
        raise ValueError("Unexpected EgoStand pretraining horizon")
    # The temporal U-Net weights are independent of sequence length. The
    # MLP input and output dimensions are fixed by the checkpoint.
    act_steps = getattr(args, "act_steps", 1)
    ticks = getattr(args, "ticks_per_target", 1)
    stride = 30 // config["hz"]
    if not 1 <= act_steps <= horizon or ticks not in (1, stride):
        raise ValueError(f"Expected 1..{horizon} executed targets and a hold of 1 or {stride} ticks")
    if act_steps > 1 and ticks != stride:
        raise ValueError("Multiple targets must preserve the pretrained target spacing")
    config = dict(config, pretrain_horizon=config["horizon"], horizon=horizon,
                  act_steps=act_steps, ticks_per_target=ticks, history_stride=stride,
                  replan_hz=30 / (act_steps * ticks))
    if tuple(saved["joint_names"]) != tuple(f"joint_{i}.0" for i in range(16)):
        raise ValueError("Unexpected ManipTrans Allegro joint order")
    dll = hashlib.sha256()
    from pathlib import Path
    model_root = Path(__file__).resolve().parents[1] / "model"
    for name in ("diffusion/unet.py", "diffusion/mlp_diffusion.py", "diffusion/modules.py",
                 "diffusion/sampling.py", "common/mlp.py", "common/modules.py"):
        dll.update((model_root / name).read_bytes())
    if dll.hexdigest() != config["dppo_source_sha256"]:
        raise ValueError("DPPO backbone sources differ from checkpoint training")
    if hashlib.sha256((args.bc_source / "policy.py").read_bytes()).hexdigest() != config["training_source_sha256"]["policy.py"]:
        raise ValueError("EgoStand actor definition differs from checkpoint training")
    actor = PoseDenoiser(config["architecture"], 4, config["previous"], horizon, 16, task_dim=task_dim)
    weights = {k[len("network."):]: v for k, v in saved["ema"].items() if k.startswith("network.")}
    result = actor.load_state_dict(weights, strict=False)
    allowed = {"task_encoder.0.weight", "task_encoder.0.bias", "task_encoder.2.weight", "task_encoder.2.bias"}
    if set(result.missing_keys) != allowed or result.unexpected_keys:
        raise ValueError(f"Incompatible EgoStand EMA checkpoint: {result}")
    return actor, config, saved["joint_limits"]


class JointHistoryEnv:
    """Expose normalized checkpoint-order history and translate absolute commands."""

    def __init__(self, env, limits, args, config):
        self.env = env
        self.history = 4
        self.stride = 30 // config["hz"]
        self.previous = config["previous"]
        self.device = args.device
        bc_limits = torch.as_tensor(limits, device=self.device)
        self.bc_lower, self.bc_upper = bc_limits.unbind(1)
        if (not torch.isfinite(bc_limits).all() or (self.bc_upper <= self.bc_lower).any()):
            raise ValueError("Invalid BC normalization bounds")
        if args.mock:
            self.host_lower, self.host_upper = self.bc_lower, self.bc_upper
            self.order = torch.arange(16, device=self.device)
        else:
            manifest = json.loads((args.bundle / "manifest.json").read_text())
            names = manifest["host_joint_names"]
            if len(names) != 16 or set(names) != set(HOST_JOINTS):
                raise ValueError("Unexpected DeXtreme Allegro joint layout")
            self.order = torch.tensor([names.index(j) for j in HOST_JOINTS], device=self.device)
            native = env.env
            self.host_lower = native.hand_dof_lower_limits[native.actuated_dof_indices].to(self.device)
            self.host_upper = native.hand_dof_upper_limits[native.actuated_dof_indices].to(self.device)
            if env.actor_fields[0] != "dof_pos_randomized":
                raise ValueError("Expected DeXtreme randomized joint positions as the first actor field")
        self.inverse = self.order.argsort()

    def to_bc(self, host):
        rad = self.host_lower + (host + 1) * (self.host_upper - self.host_lower) / 2
        return 2 * (rad[:, self.order] - self.bc_lower) / (self.bc_upper - self.bc_lower) - 1

    def to_host(self, bc):
        rad = (self.bc_lower + (bc.clamp(-1, 1) + 1) * (self.bc_upper - self.bc_lower) / 2)[:, self.inverse]
        return (2 * (rad - self.host_lower) / (self.host_upper - self.host_lower) - 1).clamp(-1, 1)

    def observe(self, obs):
        return {
            **obs,
            "bc_state": self.poses[:, self.stride::self.stride],
            "bc_previous": self.commands[:, ::self.stride] if self.previous else None,
            "bc_previous_mask": (self.age >= 4 * self.stride)[:, None],
        }

    def initialize(self, obs):
        pose = self.to_bc(obs["policy"][:, :16])
        self.poses = pose[:, None].expand(-1, self.history * self.stride + 1, -1).clone()
        self.commands = pose[:, None].expand(-1, self.history * self.stride, -1).clone()
        self.done = torch.zeros(len(pose), device=self.device, dtype=torch.bool)
        self.age = torch.zeros(len(pose), device=self.device, dtype=torch.long)
        return self.observe(obs)

    def step(self, command):
        applied = self.to_host(command)
        obs, reward, terminated, truncated, extras = self.env.step(applied)
        pose = self.to_bc(obs["policy"][:, :16])
        self.poses = torch.cat((self.poses[:, 1:], pose[:, None]), dim=1)
        self.commands = torch.cat((self.commands[:, 1:], self.to_bc(applied)[:, None]), dim=1)
        done = terminated | truncated
        boundary = done | self.done
        self.poses = torch.where(boundary[:, None, None], pose[:, None], self.poses)
        self.commands = torch.where(boundary[:, None, None], pose[:, None], self.commands)
        self.age = torch.where(boundary, 0, self.age + 1)
        self.done = done
        return self.observe(obs), reward, terminated, truncated, extras
