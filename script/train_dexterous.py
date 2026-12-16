"""DPPO pilot for pinned Action-Bench dexterous tasks."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("simtoolreal", "dextreme"), required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--basis", choices=("joint", "human"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mock", action="store_true", help="Use a synthetic CPU environment")
    parser.add_argument("--installation", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-envs", type=int,
                        help="Per GPU. Defaults to the DeXtreme bundle size or 32 without a bundle")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--iterations", type=int, default=2)
    budget.add_argument("--no-iteration-limit", action="store_const", const=None, dest="iterations",
                        help="Run until the required wall-clock training limit")
    parser.add_argument("--time-limit-seconds", type=float)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--rollout-steps", type=int, help="Policy decisions per rollout")
    parser.add_argument("--seed", type=int, default=101)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--actor-weights", type=Path)
    initialization.add_argument("--demonstrations", type=Path)
    initialization.add_argument("--bc-checkpoint", type=Path, help="EgoStand diffusion BC checkpoint")
    parser.add_argument("--bc-source", type=Path, help="Directory containing the checkpoint policy.py")
    parser.add_argument("--ft-denoising-steps", type=int, help="Update only this many final BC denoising steps")
    parser.add_argument("--scratch-architecture", choices=("unet", "dppo_mlp"))
    parser.add_argument("--minibatch-size", type=int, default=1024, help="Maximum denoising transitions per rank per optimizer step")
    parser.add_argument("--prediction-horizon", type=int, help="30 Hz targets predicted by a scratch policy")
    parser.add_argument("--act-steps", type=int, default=1, help="Targets executed before replanning")
    parser.add_argument("--ticks-per-target", type=int, default=1, help="Simulator control ticks per target")
    parser.add_argument("--bc-steps", type=int, default=1000)
    args = parser.parse_args()
    if args.rollout_steps is None:
        args.rollout_steps = 16
    if args.minibatch_size < 2:
        parser.error("Advantage normalization requires at least two rows per minibatch")
    if min(args.act_steps, args.ticks_per_target) < 1:
        parser.error("Execution horizon and target duration must be positive")
    if args.prediction_horizon is not None and not args.scratch_architecture:
        parser.error("--prediction-horizon requires --scratch-architecture")
    if args.scratch_architecture:
        if args.task != "dextreme" or args.basis != "joint" or any((
            args.bc_checkpoint, args.bc_source, args.demonstrations, args.actor_weights, args.prior,
        )):
            parser.error("Scratch training requires DeXtreme joint control without weights or demonstrations")
        if args.prediction_horizon is None:
            args.prediction_horizon = 16 if args.scratch_architecture == "unet" else 8
        if args.scratch_architecture == "unet" and args.prediction_horizon % 4:
            parser.error("U-Net prediction horizon must be a multiple of four")
        if args.ticks_per_target != 1 or args.act_steps > args.prediction_horizon:
            parser.error("Scratch actions use 30 Hz and must fit the prediction horizon")
    elif not args.bc_checkpoint and (args.act_steps, args.ticks_per_target) != (1, 1):
        parser.error("Multi-tick execution requires a BC checkpoint or scratch architecture")
    if args.num_envs is None:
        args.num_envs = 32
        if args.bundle is not None:
            args.num_envs = json.loads((args.bundle / "manifest.json").read_text())["num_envs"]
            if type(args.num_envs) is not int:
                parser.error("expected an integer num_envs in the bundle")
    if min(args.num_envs, args.rollout_steps) < 1 or (args.iterations is not None and args.iterations < 1):
        parser.error("environment count, iterations, and rollout length must be positive")
    if args.time_limit_seconds is not None and (
        not math.isfinite(args.time_limit_seconds) or args.time_limit_seconds <= 0
    ):
        parser.error("--time-limit-seconds must be finite and positive")
    if args.iterations is None and args.time_limit_seconds is None:
        parser.error("--no-iteration-limit requires --time-limit-seconds")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be nonnegative")
    if args.num_envs * args.rollout_steps < 2:
        parser.error("each rollout needs at least two transitions")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("seed must be an unsigned 32-bit integer")
    if bool(args.bc_checkpoint) != bool(args.bc_source):
        parser.error("--bc-checkpoint and --bc-source must be supplied together")
    if args.ft_denoising_steps is not None and (not args.bc_checkpoint or args.ft_denoising_steps < 1):
        parser.error("--ft-denoising-steps requires a BC checkpoint and a positive count")
    if args.bc_checkpoint and (args.task != "dextreme" or args.basis != "joint"):
        parser.error("EgoStand initialization requires DeXtreme joint-absolute control")
    if args.demonstrations and args.bc_steps < 1:
        parser.error("--bc-steps must be positive")
    if args.mock == bool(args.installation):
        parser.error("supply either --mock or --installation")
    if (args.basis == "human") != bool(args.prior):
        parser.error("supply --prior for the human condition")
    if bool(args.bundle) != (args.task == "dextreme" and not args.mock):
        parser.error("supply --bundle for a real DeXtreme run")
    args.output = args.output.resolve()
    for name in ("actor_weights", "demonstrations", "installation", "prior", "bundle", "bc_checkpoint", "bc_source"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve(strict=True))
    args.host_commit = None
    if args.installation:
        record = json.loads(args.installation.read_text())
        if record["benchmark"] != args.task:
            parser.error("installation benchmark differs from the selected task")
        if Path(sys.executable).absolute() != Path(record["python"]):
            parser.error("use the Python executable recorded in the installation")
        host = Path(record["host"])
        args.host_commit = subprocess.check_output(
            ["git", "-C", str(host), "rev-parse", "HEAD"], text=True
        ).strip()
        if args.host_commit != record["host_commit"]:
            parser.error("installed host commit differs from the installation record")
        os.chdir(host)
    args.device = args.device or ("cpu" if args.mock else "cuda:0")
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.rank = int(os.environ.get("RANK", "0"))
    if args.world_size > 1:
        if args.task != "dextreme" or args.demonstrations:
            parser.error("distributed training supports DeXtreme without demonstration pretraining")
        if args.seed + args.world_size - 1 >= 2**32:
            parser.error("seed plus rank must fit in an unsigned 32-bit integer")
        if not args.mock:
            devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            local_rank = int(os.environ["LOCAL_RANK"])
            if local_rank >= len(devices) or not devices[local_rank]:
                parser.error("distribute with torchrun and one visible GPU per local rank")
            os.environ["CUDA_VISIBLE_DEVICES"] = devices[local_rank]
            args.device = "cuda:0"

    if args.rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "config.json").write_text(
            json.dumps(vars(args), default=str, indent=2) + "\n"
        )
    app = None
    env = None
    try:
        if args.installation and args.task == "simtoolreal":
            from isaaclab.app import AppLauncher

            app = AppLauncher(headless=True, device=args.device).app

        if args.installation and args.task == "dextreme":
            import isaacgym  # Isaac Gym requires importing its bindings before torch.

        import torch
        from env.dexterous_dppo import TASKS, MockEnv, make_simtoolreal, train

        if args.world_size > 1:
            if not args.mock:
                torch.cuda.set_device(args.device)
            torch.distributed.init_process_group("gloo" if args.mock else "nccl")
            torch.distributed.barrier()
        torch.manual_seed(args.seed + args.rank)
        if args.mock:
            _, _, arm_dim, hand_dim = TASKS[args.task]
            env = MockEnv(args.num_envs, arm_dim + hand_dim, args.device)
        elif args.task == "dextreme":
            from env.dextreme import make_dextreme

            env = make_dextreme(args)
        else:
            env = make_simtoolreal(args.num_envs, args.device, args.seed)
        train(env, args)
    finally:
        if env is not None:
            env.close()
        if app is not None:
            app.close()
        if args.world_size > 1:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
