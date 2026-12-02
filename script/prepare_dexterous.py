"""Export an Action-Bench Eigen prior or prepare aligned demonstrations."""

import argparse
from pathlib import Path

import numpy as np


def prepare_demonstrations(task, source, output):
    from action_bench import load_hand_layout
    from env.dexterous_dppo import TASKS

    hand, side, arm_dim, hand_dim = TASKS[task]
    layout = load_hand_layout(f"{hand}_{side}")
    with np.load(source, allow_pickle=False) as data:
        states = np.asarray(data["states"], dtype=np.float32)
        hand_targets = np.asarray(data["hand_targets_rad"], dtype=np.float64)
        names = data["joint_names"]
        arm = (
            np.asarray(data["arm_actions"], dtype=np.float32)
            if arm_dim else np.empty((len(states), 0), dtype=np.float32)
        )
    if states.ndim != 2 or len(states) == 0 or states.shape[1] == 0:
        raise ValueError("expected a nonempty matrix of aligned actor observations")
    if hand_targets.shape != (len(states), hand_dim) or arm.shape != (len(states), arm_dim):
        raise ValueError("target and command shapes must match the task and observation rows")
    if names.ndim != 1 or names.dtype.kind != "U":
        raise ValueError("joint_names must be a vector of Unicode names")
    names = names.tolist()
    if len(names) != hand_dim or set(names) != set(layout.joint_names):
        raise ValueError("joint_names must match the selected Action-Bench hand layout")
    if not all(np.isfinite(value).all() for value in (states, hand_targets, arm)):
        raise ValueError("observations and commands must be finite")
    if np.any(np.abs(arm) > 1):
        raise ValueError("arm commands must already be normalized to [-1, 1]")

    ordered = hand_targets[:, [names.index(name) for name in layout.joint_names]]
    lower, upper = np.asarray(layout.joint_lower), np.asarray(layout.joint_upper)
    hand_actions = 2 * (ordered - lower) / (upper - lower) - 1
    clipped = np.any(np.abs(hand_actions) > 1, axis=1).sum()
    actions = np.concatenate((arm, np.clip(hand_actions, -1, 1)), axis=-1)
    with output.open("xb") as stream:
        np.savez(stream, states=states, actions=actions.astype(np.float32))
    print(f"wrote {len(states)} rows; {clipped} rows clipped at hand joint limits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("dextreme", "simtoolreal"))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--input-demos", type=Path)
    parser.add_argument("--output-demos", type=Path)
    args = parser.parse_args()
    if bool(args.input_demos) != bool(args.output_demos):
        parser.error("supply both --input-demos and --output-demos")
    if args.bundle and (args.task != "dextreme" or not args.num_envs or args.num_envs < 1):
        parser.error("--bundle requires DeXtreme and a positive --num-envs")
    outputs = [path.resolve() for path in (args.prior, args.bundle, args.output_demos) if path]
    if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
        parser.error("use distinct, fresh output paths")

    from env.dexterous_dppo import export_prior

    export_prior(args.task, args.prior)
    if args.bundle:
        from action_bench.benchmarks.dextreme import export_dextreme_bundle
        from action_bench.settings import Study

        study = Study(benchmark="dextreme", hand="allegro", method="joint_absolute")
        export_dextreme_bundle(study, args.bundle, num_envs=args.num_envs)
    if args.input_demos:
        prepare_demonstrations(args.task, args.input_demos, args.output_demos)


if __name__ == "__main__":
    main()
