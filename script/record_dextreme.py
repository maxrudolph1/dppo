"""Record headless camera footage from a trained DeXtreme DPPO checkpoint."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=202)
    args = parser.parse_args()
    args.device = "cuda:0"
    for name in ("bundle", "checkpoint", "output"):
        setattr(args, name, getattr(args, name).resolve())
    host = Path(json.loads(args.installation.read_text())["host"])
    os.chdir(host)

    from isaacgym import gymapi
    import imageio.v2 as imageio
    import torch
    from env.dextreme import make_dextreme
    from env.dexterous_dppo import build_model, condition

    args.output.mkdir(parents=True, exist_ok=False)
    env = make_dextreme(args, cameras=True)
    try:
        obs, _ = env.reset(seed=args.seed)
        model = build_model(obs, 16, args.device).eval()
        checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        model.actor_ft.load_state_dict(checkpoint["actor"])
        transform = checkpoint["hand_transform"]
        task = env.env
        gym, sim = task.gym, task.sim
        props = gymapi.CameraProperties()
        props.width, props.height = 640, 480
        props.horizontal_fov = 58
        cameras = []
        for index, env_ptr in enumerate(task.envs):
            handle = gym.create_camera_sensor(env_ptr, props)
            if handle < 0:
                raise RuntimeError(f"Cannot create Isaac Gym camera for environment {index}")
            x, y, z = task.object_init_state[index, :3].tolist()
            gym.set_camera_location(
                handle, env_ptr, gymapi.Vec3(x + 0.42, y - 0.32, z + 0.23),
                gymapi.Vec3(x - 0.04, y + 0.05, z - 0.03),
            )
            cameras.append((env_ptr, handle))

        summaries = [{"episodes": [], "return": 0.0, "steps": 0, "goal_hits": 0}
                     for _ in cameras]
        fps = round(1 / (task.sim_params.dt * task.control_freq_inv))
        with ExitStack() as stack:
            writers = [
                stack.enter_context(imageio.get_writer(
                    args.output / f"policy-env-{index + 1}.mp4", fps=fps, codec="libx264",
                    pixelformat="yuv420p",
                ))
                for index in range(len(cameras))
            ]
            for _ in range(args.steps):
                action = model(condition(obs)).trajectories[:, 0]
                obs, reward, terminated, truncated, extras = env.step((action @ transform).clamp(-1, 1))
                done = (terminated | truncated).tolist()
                hits = extras["episode_cumulative"]["reach_goal_rew"].gt(0).tolist()
                gym.fetch_results(sim, True)
                gym.step_graphics(sim)
                gym.render_all_camera_sensors(sim)
                for index, ((env_ptr, handle), writer) in enumerate(zip(cameras, writers)):
                    rgba = gym.get_camera_image(sim, env_ptr, handle, gymapi.IMAGE_COLOR)
                    writer.append_data(rgba.reshape(props.height, props.width, 4)[:, :, :3].copy())
                for summary, value, finished, hit in zip(summaries, reward.tolist(), done, hits):
                    summary["return"] += value
                    summary["steps"] += 1
                    summary["goal_hits"] += int(hit)
                    if finished:
                        episode = {key: summary[key] for key in ("return", "steps", "goal_hits")}
                        summary["episodes"].append(episode)
                        summary.update({"return": 0.0, "steps": 0, "goal_hits": 0})
        (args.output / "evaluation.json").write_text(json.dumps({
            "checkpoint_iteration": checkpoint.get("iteration"), "seed": args.seed,
            "steps_per_environment": args.steps, "environments": summaries,
        }, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
