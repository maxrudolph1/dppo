"""Stream DeXtreme training metrics from JSONL using a separate Python environment."""

import argparse
import json
import time
from pathlib import Path

import wandb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--project", default="dppo")
    parser.add_argument("--poll-seconds", type=float, default=2)
    args = parser.parse_args()

    train = args.run / "train"
    source = train / "metrics.jsonl"
    status_file = args.run / "training-exit-code"
    while not source.is_file():
        if status_file.exists():
            return
        time.sleep(args.poll_seconds)

    config = json.loads((train / "config.json").read_text())
    model = json.loads((train / "bc_model.json").read_text())
    run_id = f"egostand-dextreme-seed{config['seed']}-{args.run.name}"
    settings = {key: config[key] for key in ("num_envs", "rollout_steps", "seed", "iterations", "basis")}
    settings.update({key: model[key] for key in ("architecture", "pretrain_horizon", "horizon", "act_steps",
                                               "ticks_per_target", "denoising_steps", "ft_denoising_steps")})
    with wandb.init(project=args.project, name=run_id, id=run_id, resume="allow",
                    config=settings, tags=["dextreme", "egostand-bc", "denoising-sweep"],
                    dir=str(args.run), settings=wandb.Settings(disable_git=True, save_code=False)) as run:
        if run.url:
            (args.run / "wandb-url.txt").write_text(run.url + "\n")
        run.define_metric("environment_steps")
        run.define_metric("*", step_metric="environment_steps")
        with source.open() as stream:
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(position)
                    if status_file.exists():
                        break
                    time.sleep(args.poll_seconds)
                    continue
                row = json.loads(line)
                if row["iteration"] < run.step:
                    continue
                if row["episodes"]:
                    row["mean_episodic_return"] = row["episode_return_sum"] / row["episodes"]
                    row["mean_episode_length"] = row["episode_length_sum"] / row["episodes"]
                run.log(row, step=row["iteration"])
        run.summary["training_exit_code"] = int(status_file.read_text())
    (args.run / "wandb-complete").touch()


if __name__ == "__main__":
    main()
