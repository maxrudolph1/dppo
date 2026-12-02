"""One-step DPPO pilot for pinned Action-Bench dexterous tasks."""

import argparse
import json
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
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--rollout-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=101)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--actor-weights", type=Path)
    initialization.add_argument("--demonstrations", type=Path)
    parser.add_argument("--bc-steps", type=int, default=1000)
    args = parser.parse_args()
    if min(args.num_envs, args.iterations, args.rollout_steps) < 1:
        parser.error("environment count, iterations, and rollout length must be positive")
    if args.num_envs * args.rollout_steps < 2:
        parser.error("each rollout needs at least two transitions")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("seed must be an unsigned 32-bit integer")
    if args.demonstrations and args.bc_steps < 1:
        parser.error("--bc-steps must be positive")
    if args.mock == bool(args.installation):
        parser.error("supply either --mock or --installation")
    if (args.basis == "human") != bool(args.prior):
        parser.error("supply --prior for the human condition")
    if bool(args.bundle) != (args.task == "dextreme" and not args.mock):
        parser.error("supply --bundle for a real DeXtreme run")
    args.output = args.output.resolve()
    for name in ("actor_weights", "demonstrations", "installation", "prior", "bundle"):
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

        torch.manual_seed(args.seed)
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


if __name__ == "__main__":
    main()
