# Dexterous DPPO pilots

| Task | Hand | Action channels | Host |
| --- | --- | --- | --- |
| `dextreme` | Right Allegro | 16 hand | Isaac Gym Preview 4, Python 3.8 |
| `simtoolreal` | Left Sharpa | 7 arm, 22 hand | Isaac Sim / Isaac Lab, Python 3.11 |

The original single-action pilots use one environment step per decision, four stochastic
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

## Train chunked DeXtreme policies from scratch

Choose `--basis joint --scratch-architecture unet` or `--basis joint --scratch-architecture dppo_mlp`. These use randomly initialized denoisers with 16 or eight predicted 30 Hz joint targets respectively. The model directly conditions on the current policy observation. The CLI rejects demonstration files, human priors, BC checkpoints and external actor weights. The critic and all 20 denoising transitions train from the first update. The simulator discount is 0.998 per tick with GAE parameter 0.95.

For an execution length K of 1, 2, 4 or 8, use `--act-steps K`, `--ticks-per-target 1` and set `--rollout-steps` to 16 divided by K. The learner scores the executed prefix and masks targets canceled by a reset. `scratch_model.json` records timing, architecture and trainable depth alongside the run configuration.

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

The MLP predicts eight targets and the U-Net predicts sixteen. Both execute
only the first target by default and replan from the latest observation every
30 Hz control tick. The prediction networks, the 20 denoising steps, and
history sampling at the pretrained rate are unchanged. A 6 Hz checkpoint
uses five ticks between stored poses even when it replans at 30 Hz.

| Execution | Arguments for a 6 Hz checkpoint | Decisions per rollout | Control ticks per rollout |
| --- | --- | ---: | ---: |
| 30 Hz | `--act-steps 1 --ticks-per-target 1 --rollout-steps 16` | 16 | 16 |
| 6 Hz | `--act-steps 1 --ticks-per-target 5 --rollout-steps 4` | 4 | 20 |
| Historical 0.75 Hz timing | `--act-steps 8 --ticks-per-target 5 --rollout-steps 8` | 8 | 320 |

The adapter converts measured poses and applied commands through radians
between ManipTrans and Isaac Gym joint orders and limits. Multiple executed
targets must use their original spacing. For a 10 Hz checkpoint the native
hold is three ticks. Check `history_stride`, `horizon`, `act_steps`,
`ticks_per_target` and `replan_hz` in `bc_model.json`. The `hz` field
describes the source data. `environment_steps` counts control ticks across
all lanes and GPUs.

The BC learner now uses the DeXtreme PPO discount 0.998 and GAE parameter
0.95 on a per-tick clock. For a decision lasting D ticks the critic target
uses the discounted reward sum within the decision, bootstrap factor
0.998^D and trace decay (0.998 × 0.95)^D. Advantages are computed at
decision boundaries. Reported performance stays undiscounted. Previous
runs used an undiscounted chunk sum and 0.99 per decision, so selecting
the historical timing alone does not reproduce that training objective.

A reset cancels any remaining held commands and subsequent targets for
that lane. The simulator advances reset lanes with zero normalized
commands until the next decision. Their post-reset rewards count in
performance statistics and stay out of the preceding decision's return.
PPO scores only targets actually started, counting a partially executed
target once. The first minibatch checks stored likelihoods.

A zero-initialized adapter adds the native actor observations as task
conditioning during PPO. The critic retains its native privileged inputs.

Use `--ft-denoising-steps K` to update the final `K` reverse steps during
PPO. The frozen EMA actor runs the preceding steps from the same full
20-step checkpoint schedule. For example, `--ft-denoising-steps 5` runs
timesteps 19 through 5 with the frozen actor and 4 through 0 with the PPO actor.
