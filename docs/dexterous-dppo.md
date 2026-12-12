# Dexterous DPPO pilots

| Task | Hand | Action channels | Host |
| --- | --- | --- | --- |
| `dextreme` | Right Allegro | 16 hand | Isaac Gym Preview 4, Python 3.8 |
| `simtoolreal` | Left Sharpa | 7 arm, 22 hand | Isaac Sim / Isaac Lab, Python 3.11 |

The scratch pilots use one environment step per decision, four stochastic
denoising steps, and GPU-resident rollout collection. The EgoStand BC
adapter uses the action chunks described below. The actor sees the native policy
observations and the value network sees the privileged observations. Hosts own
the reward, curriculum, filtering, and reset behavior. The pilots treat time
limits as terminal and preserve the denoising chain used for likelihoods before
bounding commands at the simulator boundary.

The `joint` condition uses normalized joint coordinates. The `human` condition
uses a fixed full-rank transform derived from the shipped human Eigen basis.
Average hand-command variance is matched before clipping. Arm commands are
unchanged by the transform.

## Export the fitted human priors

Use the modern Action-Bench Python environment, with Action-Bench, its standalone
EigenDExplore package, CPU PyTorch, and `einops` installed. From the DPPO checkout,
set these paths and prepare the outputs before launching the simulator:

```bash
DPPO_SOURCE="$PWD"
AB_CORE=/path/to/action-bench/core/bin/python
PILOT=/path/to/pilot-inputs
mkdir -p "$PILOT"
"$AB_CORE" -m pip install einops==0.8.0
"$AB_CORE" -m script.prepare_dexterous --task dextreme \
  --prior "$PILOT/allegro.json" --bundle "$PILOT/allegro-bundle" --num-envs 1024
"$AB_CORE" -m script.prepare_dexterous --task simtoolreal --prior "$PILOT/sharpa.json"
```

Each prior JSON contains its basis artifact ID, canonical joint order, limits,
and transform. The DeXtreme bundle uses the public Action-Bench joint-absolute
export and has to match the training environment count. The Python 3.8 trainer
consumes these exported files without importing the modern Action-Bench package.

## Size a DeXtreme run

Each GPU hosts the full environment count in the bundle. The launcher reads
that count by default. An explicit `--num-envs` must match. Export a bundle
for each candidate size and test the largest fine-tuned suffix with the
intended backbone and rollout length. Check GPU and host memory during both
collection and optimization, and check the simulator log for dropped contacts.
A larger environment count also increases PPO minibatches per iteration.
Keep this count fixed across arms when comparing them.

For a multi-GPU run use `torchrun --standalone --nproc_per_node=N` with
`-m script.train_dexterous` and the same training arguments on every rank.
Each rank samples its own trajectories and normalizes advantages locally.
The trainer averages actor and critic gradients before clipping and each
Adam step. Rank zero records the global step count and shared checkpoint.

## Run an infrastructure smoke check

```bash
OMP_NUM_THREADS=2 "$AB_CORE" -m script.train_dexterous --task dextreme \
  --mock --basis human --prior "$PILOT/allegro.json" \
  --num-envs 4 --iterations 2 --output "$PILOT/mock-allegro"
```

Use `--task simtoolreal` and the Sharpa JSON for the other task. To exercise the
joint condition, use `--basis joint` without `--prior` and a fresh output path.
The mock checks the collector and learner using synthetic observations and rewards.

## Run on the simulator

Finish the pinned [DeXtreme installation](https://github.com/maxrudolph1/eigendexplore/blob/main/docs/dextreme.md)
or [SimToolReal installation](https://github.com/maxrudolph1/eigendexplore/blob/main/docs/simtoolreal.md)
first. Use the Python executable recorded in each installation. On an x86-64 GPU node:

```bash
DEX_PY=/path/to/env-dextreme/bin/python
DEX_INSTALL=/path/to/dextreme/installation.json
"$DEX_PY" -m pip install einops==0.8.0
DEX_LIB="$(dirname "$(dirname "$DEX_PY")")/lib"
LD_LIBRARY_PATH="$DEX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONPATH="$DPPO_SOURCE" "$DEX_PY" -m script.train_dexterous \
  --task dextreme --installation "$DEX_INSTALL" --bundle "$PILOT/allegro-bundle" \
  --basis human --prior "$PILOT/allegro.json" --num-envs 1024 --iterations 2 \
  --seed 101 --output "$PILOT/dextreme-human-101"

SIM_PY=/path/to/env-simtoolreal/bin/python
SIM_INSTALL=/path/to/simtoolreal/installation.json
"$SIM_PY" -m pip install einops==0.8.0
PYTHONPATH="$DPPO_SOURCE" "$SIM_PY" -m script.train_dexterous \
  --task simtoolreal --installation "$SIM_INSTALL" --basis human \
  --prior "$PILOT/sharpa.json" --num-envs 32 --iterations 2 \
  --seed 101 --output "$PILOT/simtoolreal-human-101"
```

Use the host guide's Isaac Sim license environment setting after accepting NVIDIA's
terms. The pilot uses each simulator's PyTorch installation and runs without
installing the DPPO project dependencies. It uses a standalone learner, so
SimToolReal does not require SAPG's environment grouping. It writes config,
basis identity, mean step reward to stdout, and a final checkpoint. The first
real run on each host is a simulator smoke test.

## Optional behavior cloning from aligned data

The fitted Eigen artifacts ship without raw human trajectories. Both
`--basis human` commands above use the released human fit immediately. For
behavior cloning, supply `--demonstrations demo.npz --bc-steps 1000` to either
condition. The archive holds `states` (the exact actor inputs) and normalized
`actions` (16 columns for DeXtreme or 29 for SimToolReal), paired per control
step. For DeXtreme, concatenate actor fields in the installed training config’s
`params.network.inputs` order. For SimToolReal, use `obs["policy"]` and place the
seven native arm commands before the hand commands. Use the same aligned rows
for both conditions.

If your external data already has retargeted absolute hand targets in radians
and aligned actor observations, the preparation command can also build this
archive. Add `--input-demos aligned.npz --output-demos demo.npz` to the export
command with a fresh prior path. The source NPZ must contain `states`,
`hand_targets_rad`, and a Unicode `joint_names` vector with the exact joint names
from the exported prior in source column order. SimToolReal also requires
`arm_actions` with seven normalized controller commands. The converter reorders
and normalizes the hand targets and reports how many rows hit joint limits.
Raw human video, hand-only postures, or object tracking data require retargeting
and observation/command alignment upstream of this interface.

The pilot saves `pretrained_actor.pt` after behavior cloning. Pass
`--actor-weights` to reuse those weights with the original basis and actor
schema. Simulator rollout resume and task-success evaluation require separate
entry points.

## Initialize DeXtreme from EgoStand joint-pose BC

Use the joint-absolute Allegro bundle with a matching environment count. Pass
`--bc-checkpoint /path/to/best.pt --bc-source /path/to/research/diffusion_bc`.
The trainer loads EMA weights for either backbone and checks the saved joint
order and model-source hashes. It retains the 20-step cosine schedule.

Prediction and execution follow the DPPO Robomimic Transport presets.

| Backbone | Predicted targets | Executed targets |
| --- | ---: | ---: |
| [MLP](../cfg/robomimic/finetune/transport/ft_ppo_diffusion_mlp.yaml) | 8 | 8 |
| [U-Net](../cfg/robomimic/finetune/transport/ft_ppo_diffusion_unet.yaml) | 16 | 8 |

The MLP needs an eight-target checkpoint. The temporal U-Net can reuse
eight-target weights on a 16-target input. This extends the sequence length
at fine-tuning time. Check `pretrain_horizon`, `horizon`, `act_steps` and
`ticks_per_target` in `bc_model.json` to distinguish the two stages.

The adapter converts measured poses and applied commands through radians
between ManipTrans and Isaac Gym joint orders and limits. It samples four
poses and four previous commands at 10 Hz and clears history at reset. Each
target lasts three DeXtreme control ticks at 30 Hz. A complete eight-target
chunk takes 24 ticks (0.8 seconds). The default BC rollout contains eight
policy decisions per environment to bound chain storage for the longer
U-Net horizon. `--rollout-steps` counts decisions. `environment_steps`
counts physical control ticks summed across environments and GPUs.

The learner sums rewards until the first termination or truncation and
computes GAE per decision. A reset cancels remaining targets for that
environment. The synchronous simulator advances reset lanes with zero
normalized commands until the next decision. Their post-reset rewards count
in episode metrics and stay out of the preceding chunk's PPO return. PPO
averages log probabilities over targets that actually started, counting a
partially executed target once. The first minibatch checks stored likelihoods
against a fresh evaluation.

A zero-initialized adapter adds the native actor observations as task
conditioning during PPO. The critic retains its native privileged inputs.

Use `--ft-denoising-steps K` to update the final `K` reverse steps during
PPO. The frozen EMA actor runs the preceding steps from the same full
20-step checkpoint schedule. For example, `--ft-denoising-steps 5` runs
timesteps 19 through 5 with the frozen actor and 4 through 0 with the PPO actor.
