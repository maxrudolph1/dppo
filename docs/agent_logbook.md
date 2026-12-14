# Agent logbook

This log tracks substantive work on DPPO. Timestamps use America/Chicago with explicit numeric UTC offsets. See the [experiment logbook](experiment_logbook.md) for explicitly requested study records.

Entries A001–A008 were reconstructed on December 1, 2026 from local Git history and repository documentation through commit `cc7234a`. The original prompts and any agent involvement are unknown. Historical timestamps are author commit times for the last cited milestone in each group. They identify when work was recorded in Git. Run times and historical test results are unverified.

Local artifact references use `$DEX_RUNS` for the dexterous run directory and `$DEX_HOSTS` for the simulator installations.

## Table of contents

- [A030 — Test clean prediction and masked joint likelihoods on DeXtreme](#a030)
- [A029 — Make scratch prediction length and optimizer batch size independent](#a029)
- [A028 — Record scratch DPPO validation and sweep design](#a028)
- [A027 — Train chunked DeXtreme denoisers directly from task observations](#a027)
- [A026 — Separate prediction length from DeXtreme execution time](#a026)
- [A025 — Count native reach bonuses across rollout boundaries](#a025)
- [A024 — Fix single-step clipping and track completed goals](#a024)
- [A023 — Validate real distributed DeXtreme updates from 6 Hz BC](#a023)
- [A022 — Verify 6 Hz EgoStand actors in the synchronized trainer](#a022)
- [A021 — Execute Transport action chunks in the DeXtreme BC sweep](#a021)
- [A020 — Synchronize DPPO gradients and scale the DeXtreme rollout](#a020)
- [A019 — Submit the five-million-step DeXtreme sweep](#a019)
- [A018 — Sweep the PPO denoising suffix length](#a018)
- [A017 — Initialize DeXtreme DPPO from EgoStand diffusion BC](#a017)
- [A016 — Submit the 24-hour DeXtreme GPU scaling runs](#a016)
- [A015 — Stream the DeXtreme baseline to Weights & Biases](#a015)
- [A014 — Launch overnight joint-space DeXtreme DPPO baseline](#a014)
- [A013 — Install Isaac Gym Preview 4 and verify DeXtreme on GPU](#a013)
- [A012 — Set up the DeXtreme Python environment](#a012)
- [A011 — Prepare dexterous DPPO training with human priors](#a011)
- [A010 — Integrate DeXtreme and SimToolReal DPPO pilots](#a010)
- [A009 — Set up research logbooks](#a009)
- [A008 — Support pre-trained and fine-tuned checkpoint evaluation](#a008)
- [A007 — Update training defaults and benchmark configurations](#a007)
- [A006 — Revise D3IL and Robomimic preprocessing](#a006)
- [A005 — Update the PPO denoising-step training loop](#a005)
- [A004 — Expand benchmark configurations and RL baselines](#a004)
- [A003 — Add a standalone evaluation workflow](#a003)
- [A002 — Simplify pre-training data and support observation history](#a002)
- [A001 — Release the initial DPPO implementation](#a001)

<a id="a030"></a>

## A030 — 2026-12-13 19:08:13 -0600 — Test clean prediction and masked joint likelihoods on DeXtreme

Private scratch MLP trials following [A029](#a029) restored observation-dependent commands while leaving a large gap in reorientation success. See [E002](experiment_logbook.md#e002) for the completed comparison.

Compared noise, direct and velocity predictions with hard and smooth limiting. The final comparison used four denoising steps, direct prediction, normalized actor observations, a noise floor of 1, simulator clipping and a joint likelihood ratio over executed targets. The private diagnostic `PYTHONPATH=chunks/source/research/dppo python verify-chunks.py` matched rollout likelihoods and checked that changing a cancelled target density left the ratio unchanged. The two-action run used eight decisions and a minibatch of 512 per rank versus 16 and 1,024 for one action. Both used 64 updates per 49,152 simulator steps.

At 98,304,000 steps, predicting two and executing one scored four successes in 5,120 fresh episodes. Executing both scored two and 72.5% of command variance was associated with tick parity. A single training seed limits inference. See the parent EigenDExplore agent entry A034 and its companion report for replay tests and run links. No changes were promoted to the queued trainer.

<a id="a029"></a>

## A029 — 2026-12-13 12:08:11 -0600 — Make scratch prediction length and optimizer batch size independent

Extended [A028](#a028) with separate prediction and execution settings, rollout diagnostics and distributed checks.

The locally modified [scratch trainer](dexterous-dppo.md#train-chunked-dextreme-policies-from-scratch) rejects execution beyond prediction length and U-Net lengths incompatible with its downsampling. Tested a one-target MLP and four-target U-Net at one executed target per 30 Hz tick. Each completed 98,304 transitions across three A100s in two rollouts, with 640 optimizer steps and zero skipped targets. Approximate KL was much smaller for MLP than U-Net. Two rollouts do not establish which policy learns better. A synthetic test verified that canceled targets receive zero direct likelihood gradient.

<a id="a028"></a>

## A028 — 2026-12-13 10:30:56 -0600 — Record scratch DPPO validation and sweep design

Recorded [the scratch comparison](experiment_logbook.md#e001) from saved simulator metrics, performance windows and evaluation JSON for [A027](#a027).

Verified three synchronized ranks, 1,024 environments per rank and offline W&B logging. The two eight-target checkpoints each scored zero successes. The other execution lengths have synthetic coverage. No new training was launched while documenting the checks.

<a id="a027"></a>

## A027 — 2026-12-13 10:23:07 -0600 — Train chunked DeXtreme denoisers directly from task observations

Extended [A026](#a026) with [scratch training](dexterous-dppo.md) for a 16-target U-Net and eight-target MLP. Both use the current native policy observation, a privileged critic, normalized joint targets and 20 trainable denoising transitions. The [CLI](../script/train_dexterous.py) rejects external weights, demonstrations, human priors, invalid lengths and holds longer than one tick. Saved timing and model metadata in scratch_model.json for evaluation.

Verified the rejection cases and one synthetic update for each architecture at 1, 2, 4 and 8 executed targets. Both eight-target policies completed 20 distributed updates on three GPUs with finite checkpoints, matched environment-step totals and synchronized parameters after the first minibatch.

<a id="a026"></a>

## A026 — 2026-12-13 10:05:46 -0600 — Separate prediction length from DeXtreme execution time

Following [A025](#a025), preserved the pretrained prediction lengths and 6 Hz pose history while changing the default BC execution to one target for one 30 Hz tick. The [trainer](../script/train_dexterous.py) accepts a five-tick hold and checks multi-target timing against the pretrained spacing. The [collector](../env/dexterous_dppo.py) clears stale commands after termination within a hold and discounts rewards and GAE using 0.998 and 0.95 per control tick. Raw performance totals remain undiscounted.

Checked reset masking and discounting with synthetic lanes and trained both architectures at both rates on three GPUs. The 30 Hz MLP and 6 Hz U-Net reached 983,040 transitions in 20 and 16 updates respectively. Both checkpoints loaded and ran through evaluation. See [timing notes](dexterous-dppo.md).

<a id="a025"></a>

## A025 — 2026-12-12 18:20:30 -0600 — Count native reach bonuses across rollout boundaries

Corrected the [A024](#a024) goal counter after a simulator check exposed duplicate cumulative objectives during deferred ADR resets.

The [collector](../env/dexterous_dppo.py) now carries per-lane reach bonus counts across updates and clears them after recording a completion. An initial single-GPU check recorded 18 cumulative goals for nine actual bonuses. A fresh two-rank check with two 1,024-environment shards and 12 decisions per rank matched the shared training observer on 12,710 completed episodes and nine goals in 983,040 environment steps. Training rewards and loss calculations are unchanged. Historical metrics were left intact.

<a id="a024"></a>

## A024 — 2026-12-12 15:32:22 -0600 — Fix single-step clipping and track completed goals

The one-step U-Net check produced a nonfinite loss. The [PPO loss](../model/diffusion/diffusion_ppo.py) now uses the configured clip coefficient directly for one transition and interpolates only for longer chains. The [collector](../env/dexterous_dppo.py) aggregates the terminal objective across ranks and reports goals per completed episode.

Short DeXtreme checks passed at depths one and twenty for both 6 Hz architectures and five for the U-Net. The single-GPU U-Net depth-one rerun finished two updates at 163,840 simulator steps with finite weights and all 200 matched actor tensors changed from the EMA. The staged comparison uses the patched source. No full run was submitted.

<a id="a023"></a>

## A023 — 2026-12-12 15:15:33 -0600 — Validate real distributed DeXtreme updates from 6 Hz BC

Verified the [A022](#a022) adapter with GPU PhysX and NCCL on three 40 GB A100s using the 6 Hz U-Net.

**Replay**. Use the [distributed launcher](dexterous-dppo.md#size-a-dextreme-run) with three ranks, a joint-absolute bundle for 1,024 environments per rank and the 71,000-step EMA. Pass `--task dextreme --basis joint --seed 101 --ft-denoising-steps 5 --rollout-steps 2 --iterations 2` with the installation record, bundle, BC checkpoint, BC source and fresh output. Repeat in a separate directory with eight rollout steps and one iteration. The runs completed 491,520 and 983,040 simulator ticks respectively. Both passed cross-rank verification, saved finite actor and critic parameters, and changed every shared pretrained actor tensor. These brief checks do not measure learning progress.

<a id="a022"></a>

## A022 — 2026-12-12 15:05:00 -0600 — Verify 6 Hz EgoStand actors in the synchronized trainer

The local DeXtreme adapter now accepts 6 Hz and 10 Hz BC checkpoints with four poses and either zero or four previous targets.

**Timing**. For [A021](#a021) the 30 Hz controller now holds a target for five ticks at 6 Hz or three ticks at 10 Hz. Derive history sizes and spacing from this stride and omit previous commands for pose-only policies. The checkpoint source checks and prediction and execution horizons remain in place.

**Verification**. With Python 3.8 and torch 2.4.1, run `python -m script.train_dexterous --task dextreme --mock --device cuda:0 --basis joint --bc-source "$bc_source" --bc-checkpoint "$checkpoint" --ft-denoising-steps 5 --num-envs 8 --rollout-steps 2 --iterations 2 --output "$fresh"` separately for the U-Net, pose-only U-Net and MLP. Each completed 1,280 synthetic ticks, changed actor weights and saved finite parameters. Repeating the U-Net check on CPU with three torchrun processes verified shared actor and critic weights. Real simulator and NCCL checks remain outstanding.

<a id="a021"></a>

## A021 — 2026-12-12 12:00:37 -0600 — Execute Transport action chunks in the DeXtreme BC sweep

The DeXtreme BC sweep now uses DPPO Transport horizons, predicting and executing eight MLP targets or predicting 16 U-Net targets and executing the first eight.

**Timing and resets**. Each 10 Hz target spans three 30 Hz control ticks. The collector replans after 24 ticks (0.8 s), sums rewards through the first terminal or timeout and masks unused targets in the likelihood. Reset lanes receive zero normalized commands until the next decision. Metrics include these simulator ticks. The U-Net reuses the eight-target temporal convolution weights at length 16. It has no 16-target pretraining result. The adapter records both horizons in `bc_model.json`.

**Status**. Replaced all eight pending tasks of array 148498 with array 148508. Each task retains 65,536 environments, seed 101 and the 24-hour training budget. Eight decisions per rollout limit memory for the longer chains. The synchronized scratch run 148497 and separate 6 Hz pipeline are unchanged.

**Checks**. In local artifact directory `dppo-chunks-20261212`, `test.py` checks command order, duration and mixed resets, and `mask.py` checks likelihood masking and gradients. All eight mock combinations completed two iterations. The simulator checks `sim-u` (FT20) and `sim-m` (FT5) used 4,096 environments with `--rollout-steps 2 --iterations 2`, each recording 16,384 decisions and 393,216 ticks. The `cap-u.log` FT20 probe completed one 65,536-environment rollout and ten optimizer updates with 2,155 MiB free after collection. No long-run stability or learning conclusion yet. The launch used `bash production/submit.sh` followed by `scontrol release 148508`. Reproduction requires a fresh output directory and logging IDs.

See [A020](#a020) for distributed training and the [adapter documentation](dexterous-dppo.md#initialize-dextreme-from-egostand-joint-pose-bc) for the preset links.

<a id="a020"></a>

## A020 — 2026-12-12 11:45:30 -0600 — Synchronize DPPO gradients and scale the DeXtreme rollout

Fixed distributed actor and critic updates and reduced diffusion inference and rollout memory for the [A019](#a019) sweep.

**Correction to [A016](#a016)**. The eight-GPU snapshot used by job 145867 defined gradient averaging without invoking it. Its metrics pool independent policies and only rank zero saved weights. The updated [trainer](../env/dexterous_dppo.py) averages gradients before clipping and verifies identical weights across ranks after the first update.

**Rollouts**. The [sampler](../model/diffusion/diffusion_vpg.py) selects one actor per timestep and returns likelihoods for the executed action from the same evaluation. Preallocated buffers avoid full-chain concatenation. The [PPO loss](../model/diffusion/diffusion_ppo.py) skips the unit discount and computes other discounts on device. Action execution stays at one of eight targets for the BC sweep. The launcher reads the environment count from the bundle. See [sizing instructions](dexterous-dppo.md#size-a-dextreme-run).

**Verification**. Two Gloo ranks with distinct rollout seeds matched actor and critic weights exactly across six Adam steps for baseline, MLP and U-Net mock runs. Reproduce the baseline with `OMP_NUM_THREADS=1 python -m torch.distributed.run --standalone --nproc_per_node=2 -m script.train_dexterous --mock --task dextreme --basis joint --iterations 3 --output "$fresh"`. In local artifact directory `dppo-performance-20261212`, use `test_sync.py` in place of `-m script.train_dexterous` for every-step checks. With DPPO and the prior sweep's bc-source on PYTHONPATH, run `python check.py "$old_sweep"` and `python extra.py "$old_sweep"`. All eight configurations matched original chains exactly on CPU. Maximum absolute likelihood difference in log space was 3.34e-6. DDIM and DDPM losses and actor gradients matched for discounts 1 and 0.9.

**Capacity**. On separate A40s, 16,384-environment FT20 probes with 16 rollout steps and 1,024-row minibatches completed one iteration in 34.39 s (MLP) and 204.76 s (U-Net) before the final rollout storage changes. These are single-iteration capacity checks. The large batch changes PPO updates per rollout. No conclusions about learning quality.

**Replacement jobs**. Preserved the old checkpoints and metrics, cancelled job 145867 and array 148452, and started fresh from seed 101. Baseline 148497 verified identical actor and critic parameters across all eight ranks after the first optimizer step. The first iteration recorded 8,388,608 steps in 141.42 seconds (59,318 aggregate steps per second, including first-iteration startup). Sweep 148498 has eight tasks (MLP and U-Net, 5/10/15/20 trainable steps) pending on priority. Each GPU uses 65,536 environments, the largest tested power of two. The baseline has 524,288 total environments and a 258,000-second training budget within the three-day allocation. The sweep retains 86,400 seconds of training per task with an hour of scheduling overhead reserved for startup and shutdown.

**Evidence and reproduction**. In local artifact directory `dppo-performance-20261212`, `m64/metrics.jsonl` records 1,048,576 steps in 130.86 seconds on one A40 at FT20. The FT20 U-Net probe in `u64.log` completed a 16-tick rollout and ten Adam updates, with 13,345 MiB free after rollout. This does not establish an exact memory ceiling or sustained throughput. For reproduction use the frozen source and inputs under `production/` with a fresh output directory and distinct logging IDs. The original launch commands were `bash submit.sh baseline` and `bash submit.sh sweep`, followed by `scontrol release` on each returned ID after validation.

<a id="a019"></a>

## A019 — 2026-12-10 13:28:53 -0600 — Submit the five-million-step DeXtreme sweep

Replaced the queued DeXtreme pilot retries with a full eight-configuration sweep targeting just over five million environment steps per run.

**Configuration**. Both architectures start from their 10,000-step BC checkpoints with all 20 denoising steps sampled and PPO updates on the final 5, 10, 15, or 20. Each run uses 128 environments, 16 control ticks per rollout, and 2,442 PPO iterations, totaling 5,001,216 environment steps. Checkpoints are saved every 50 iterations. The completed 204,800-step pilots in [A018](#a018) remain available separately.

**Jobs**. Array `146340` requests one GPU, two CPUs, 8 GiB RAM, and a 16-hour limit per task. It has no array throttle and is restricted to the two nodes known to load the installed PySDF. All eight tasks have live W&B logging configured in the `dppo` project. Metrics and job logs use the dataset directory's `dextreme-dppo-10k/denoising-sweep-5m/` path.

**2026-12-10 13:36:27 -0600 update**. The user requested a 24-hour GPU training budget instead of a fixed environment-step target. All eight pending tasks in array `146340` were superseded by array `146345`. Each new task uses one GPU and live W&B logging. The trainer uses a wall-clock stop of 86,400 seconds with no iteration limit. Slurm allows 30 additional minutes for setup and final checkpointing and sync. The wall-clock-only stop was verified in a CPU mock run. Outputs use `denoising-sweep-24h/`.

<a id="a018"></a>

## A018 — 2026-12-10 10:28:01 -0600 — Sweep the PPO denoising suffix length

Submitted eight DeXtreme jobs that preserve the 20-step EgoStand BC schedule and vary which final denoising steps PPO updates.

**Design**. Both the U-Net and MLP initialize from their 10,000-step EMA checkpoints. The suffix lengths are 5, 10, 15, and 20. Earlier reverse steps run through the frozen actor. Each configuration uses seed 101, 128 environments, 16 control ticks per rollout, and 100 PPO iterations. All runs use the joint-absolute hand controller.

**Jobs and validation**. Array `146276` is throttled to one task, which requests one GPU, two CPUs, 16 GiB RAM and 2.5 hours. Each task rebuilds the Isaac Gym extension in node-local scratch and must pass a three-environment smoke test before starting its main run. CPU mock updates passed for U-Net with 5 and MLP with 15 fine-tuned steps. The array uses a snapshot of the code and writes checkpoints and metrics under the local `dextreme-dppo-10k/denoising-sweep/` artifact directory. This sweep supersedes the held two-arm launch in [A017](#a017).

**2026-12-10 10:29:44 -0600 update**. Removed the array concurrency throttle at the user’s direction. Each task still requests one GPU.

**2026-12-10 10:41:12 -0600 update**. Six tasks failed before training because their nodes' glibc was older than the installed PySDF requires. Retry array `146286` runs those configurations on the two compatible nodes, Slurm nodes 001 and 003. Each retry streams its training JSONL to the W&B `dppo` project using a separate Python environment. Each run writes its URL to `wandb-url.txt`. Tested the logger offline with a recorded metrics row.

<a id="a017"></a>

## A017 — 2026-12-10 10:21:01 -0600 — Initialize DeXtreme DPPO from EgoStand diffusion BC

Added an opt-in DeXtreme warm start for both 10,000-step EgoStand diffusion BC checkpoints and queued sequential one-GPU fine-tuning.

**Implementation**. The adapter loads EMA weights and preserves the eight-target chunk and 20-step cosine schedule. Measured hand poses and previous commands are converted between the two Allegro layouts and limit conventions through radians. PPO executes the first joint target and fine-tunes all denoising steps. A zero-initialized task adapter accepts native actor observations. The from-scratch pilot still uses four denoising steps. See [DeXtreme setup](dexterous-dppo.md#initialize-dextreme-from-egostand-joint-pose-bc).

**Validation**. Both CPU mock runs completed an update. Initial GPU attempts exposed a cached Isaac Gym C++ runtime mismatch and a GPU likelihood comparison discrepancy for U-Net. The serial smoke rebuilds the Isaac Gym extension on the compute node and uses FP32 for warm-start likelihood comparisons.

**Jobs**. Serial smoke `146271` precedes serial fine-tuning `146272`. Each job requests one GPU total. Fine-tuning uses 128 environments, 16 environment steps per rollout, 100 PPO iterations per checkpoint, and seed 101. The local EgoStand artifact directory holds the `dextreme-dppo-10k/` job scripts, logs, and checkpoints.

<a id="a016"></a>

## A016 — 2026-12-04 08:59:24-06:00 — Submit the 24-hour DeXtreme GPU scaling runs

Submitted no-prior DeXtreme DPPO jobs on one, two, four, and eight A40s for a 24-hour training budget each.

The jobs are `142986`, `142987`, `142988`, and `142989` in ascending GPU order. They were pending on priority at submission. Each reserves 25 Slurm hours for simulator start, training, and reporting. The [A014](#a014) task settings carry forward with fresh actor and critic weights, seed 101, and 1,024 environments per GPU. Multi-GPU runs average actor and critic gradients before clipping and share one policy. Rank-local PPO advantage normalization is retained, so the effective minibatch increases with GPU count.

A two-process CPU run completed two optimizer updates with aggregate environment counts. A one-A40 simulator preflight completed 16,384 transitions and wrote a checkpoint. Multi-GPU Isaac Gym and NCCL await the first scheduled allocation.

The source snapshot, submission script, Slurm logs, checkpoints, and reports live under `$DEX_RUNS/joint-24h-gpu-series-20261204/`. Each job streams aggregate metrics to a separate W&B run and prepares the training plot and three checkpoint videos on exit.

<a id="a015"></a>

## A015 — 2026-12-03 23:20:37-06:00 — Stream the DeXtreme baseline to Weights & Biases

Connected the running joint-space baseline from [A014](#a014) to [Weights & Biases](https://wandb.ai/maxrudolph/dppo/runs/dextreme-joint-101-20261203).

A separate sync process backfilled the local metrics from iteration 1 and tails the existing JSONL without restarting training. The W&B API acknowledged both the first 175 history rows and a subsequent live update. The older W&B client failed initialization. The sync uses the installed W&B 0.30 client with the explicit `maxrudolph/dppo` destination. It will upload the plot and videos after the report workflow finishes.

**Update 2026-12-04 08:15:39-06:00.** The training and report completed after 4,747 updates and 77,774,848 environment transitions. Mean step reward was -0.606 over the first 100 updates and -0.594 over the final 100. Mean return per completed episode moved from -24.76 to -7.18 as mean episode length fell from 40.55 to 12.16 steps. The final checkpoint reached zero goals across the three recorded environments over 450 steps each. Eighteen of the 36 reported completed episodes were one-step episodes, which limits interpretation of the episode statistics. The plot and three videos were saved locally. The W&B media upload initially lacked Pillow and succeeded after retrying with the existing Pillow installation.

<a id="a014"></a>

## A014 — 2026-12-03 23:08:30-06:00 — Launch overnight joint-space DeXtreme DPPO baseline

Launched an eight-hour DPPO training run from random initialization in normalized Allegro joint coordinates.

The run uses 1,024 environments, 16 steps per rollout, seed 101, and the same pinned DeXtreme installation as [A013](#a013). The human transform, demonstration pretraining, and actor initialization weights are absent. The active Slurm step is `141993.2` on `slurm-node-001`, supervised by the `dextreme-joint` tmux session on socket `dppo-overnight`.

The run directory is `$DEX_RUNS/joint-101-20261203/`. The trainer flushes step rewards and completed-episode statistics to `train/metrics.jsonl` and atomically refreshes `train/checkpoint.pt` every 25 updates and at a normal stop. The workflow generates `training.png` and three MP4 rollouts plus evaluation episode returns and goal counts from the final checkpoint. The plot includes undiscounted episodic return and running return summed across completed episodes.

Training was running at handoff. The early checkpoint, PNG, and camera recording were verified. Camera setup required explicitly enabling the graphics device and fetching GPU PhysX results before each render. Final artifacts are pending the overnight run.

<a id="a013"></a>

## A013 — 2026-12-03 17:51:51-06:00 — Install Isaac Gym Preview 4 and verify DeXtreme on GPU

Installed Isaac Gym Preview 4 from the supplied NVIDIA URL and completed a real DeXtreme human-prior smoke run.

The 192 MiB archive and extracted runtime are in `$DEX_HOSTS/nvidia-preview4/`. The Action-Bench installer wrote `$DEX_HOSTS/dextreme/installation.json` and `pip check` passed. The first launch could not find Ninja. Prepending the DeXtreme environment's `bin` directory to `PATH` allowed `gymtorch` to build and load.

The retry ran GPU PhysX on an A40 with 1,024 environments, seed 101, and the Allegro Eigen prior from [A011](#a011). It completed two PPO updates and wrote `checkpoint.pt` under `$DEX_RUNS/20261203/dextreme-human-101-gpu/`. The adjacent run log records mean step rewards of -0.51615 and -0.56671. This was an infrastructure smoke run.

<a id="a012"></a>

## A012 — 2026-12-03 17:32:52-06:00 — Set up the DeXtreme Python environment

Installed the pinned DeXtreme task and Python dependencies in a dedicated environment under `$DEX_HOSTS`.

`$DEX_HOSTS/env-dextreme/bin/python` uses Python 3.8.13, PyTorch 2.4.1+cu121, NumPy 1.23.5, and rl-games 1.6.5. The environment includes the pinned editable DeXtreme host and EigenDExplore 0.3.0. `pip check` passed for the host dependencies, and PyTorch allocated a CUDA tensor on the A40.

The [EigenDExplore guide](https://github.com/maxrudolph1/eigendexplore/blob/e1942eb88fd8accf165b50225833f3be67a5292e/docs/dextreme.md) requires the separate NVIDIA Isaac Gym Preview 4 package. The Python environment has no `isaacgym` module. The runtime install, Action-Bench installation record, and simulator smoke run are pending. See [A011](#a011) for the exported human prior and bundle.

<a id="a011"></a>

## A011 — 2026-12-03 17:16:58 -06:00 — Prepare dexterous DPPO training with human priors

Pulled DPPO and prepared both human-prior pilots for simulator bring-up.

`git pull --ff-only` reported that `main` was already current at `b97707b`. Using Action-Bench `e1942eb`, `script.prepare_dexterous` exported the Allegro and Sharpa Eigen priors and the 1,024-environment DeXtreme bundle to `log/dexterous-human/pilot-20261203/`.

Both `script.train_dexterous --mock --basis human` runs completed two PPO iterations with four environments, 16 rollout steps, and seed 101. Each wrote `checkpoint.pt`, `config.json`, and `prior.json` under `mock-allegro/` or `mock-sharpa/`. Rewards and checkpoints came from synthetic mock rollouts.

Action-Bench's `scripts/setup_benchmark.py --prepare-only` prepared the pinned DeXtreme (`aeed298`) and SimToolReal (`84058661`) sources under `$DEX_HOSTS/`. Simulator training is pending installation of the licensed runtime. The [pilot guide](dexterous-dppo.md) gives the launch commands.

<a id="a010"></a>

## A010 — 2026-12-02 09:27:45-06:00 — Integrate DeXtreme and SimToolReal DPPO pilots

Added DPPO pilots for both Action-Bench dexterous training tasks and an exporter for the shipped Allegro and Sharpa Eigen priors.

The [pilot guide](dexterous-dppo.md) documents CPU checks, simulator launch commands, and conversion of aligned retargeted trajectories to demonstration commands. DeXtreme reads a tensor bundle and prior exported from the modern Action-Bench environment.

Both coordinate conditions completed mock PPO updates for both tasks. Synthetic demonstration conversion and behavior cloning, the Allegro bundle export, and the DeXtreme adapter against a mocked host passed. Simulator training remains unverified.

<a id="a009"></a>

## A009 — 2026-12-01 11:00:31 -06:00 — Set up research logbooks

Created the two research logbooks, linked them from the README, and documented their maintenance rules.

**Scope.** Applied the local research-logbooks skill and reconstructed historical development milestones from Git. The experiment log starts with an empty table of contents.

**Deliverables.** [README](../README.md), [maintenance instructions](../AGENTS.md), and [experiment logbook](experiment_logbook.md).

**Validation.** Checked the new documentation links, entry anchors, ID order, table of contents coverage, and historical commit references. This was a documentation-only task.

<a id="a008"></a>

## A008 — 2025-02-04 10:50:53 -06:00 — Support pre-trained and fine-tuned checkpoint evaluation

Added a diffusion evaluation model that can use the pre-trained policy for early denoising steps and load pre-trained checkpoints directly.

**Work.** Evaluation configs now default to `ft_denoising_steps=0` for pre-trained policies. The README tells users to match the fine-tuning configuration's value when evaluating fine-tuned checkpoints.

**Evidence.** Commits `ace2bbd`, `169a16d`, `a746220`, `fc42865`, `9032d02`, `b8086ed`, and `cc7234a`. See [DiffusionEval](../model/diffusion/diffusion_eval.py) and the [evaluation instructions](../README.md#usage---evaluation). This extends the workflow in [A003](#a003).

<a id="a007"></a>

## A007 — 2024-12-24 01:06:17 -06:00 — Update training defaults and benchmark configurations

The v0.7 update revised pre-training EMA settings and fine-tuning hyperparameters, followed by a D3IL batch size adjustment for the PPO update in [A005](#a005).

**Evidence.** Commits `e1ef4ca`, `c0921a1`, `0bdae94`, `1d04211`, and `e7f73df`. The [pre-training guide](../cfg/pretraining.md) and [fine-tuning guide](../cfg/finetuning.md) point to v0.6 for the paper's configurations.

<a id="a006"></a>

## A006 — 2024-11-08 17:40:42 -06:00 — Revise D3IL and Robomimic preprocessing

Updated D3IL avoidance-data preprocessing and corrected a normalization bug in the Robomimic dataset processor.

**Evidence.** Commit `7d1b3a2` and the [dataset preparation guide](../script/dataset/README.md). This follows the dataset format work in [A002](#a002).

<a id="a005"></a>

## A005 — 2024-10-30 18:58:06 -05:00 — Update the PPO denoising-step training loop

The v0.6 release changed PPO batching to sample across environment transitions and diffusion denoising steps.

**Evidence.** Commit `dc8e0c9`, the [PPO diffusion training agent](../agent/finetune/train_ppo_diffusion_agent.py), and the [README's key configurations](../README.md#key-configurations). The later D3IL batch size update is recorded in [A007](#a007).

<a id="a004"></a>

## A004 — 2024-10-07 15:35:13 -05:00 — Expand benchmark configurations and RL baselines

The v0.5 merge expanded the baseline implementations and reorganized benchmark configuration and dataset preparation files.

**Evidence.** Commit `e0842e7` added implementations including [Cal-QL](../model/rl/gaussian_calql.py), [IBRL](../model/rl/gaussian_ibrl.py), and [RLPD](../model/rl/gaussian_rlpd.py). See the [dataset preparation guide](../script/dataset/README.md).

<a id="a003"></a>

## A003 — 2024-09-26 00:15:10 -05:00 — Add a standalone evaluation workflow

Added evaluation agents and example configs, renamed the common launcher to `script/run.py`, and requested deterministic sampling in diffusion evaluation.

**Evidence.** Commits `c9f24ba`, `4962bbc`, and `dd14c58`. See the [launcher](../script/run.py) and [diffusion evaluation agent](../agent/eval/eval_diffusion_agent.py). Checkpoint support was extended in [A008](#a008).

<a id="a002"></a>

## A002 — 2024-09-17 11:43:15 -05:00 — Simplify pre-training data and support observation history

Simplified pre-training data to NumPy archives and added observation history support with a follow-up indexing fix.

**Evidence.** Commits `8ce0aa1`, `f13eb20`, and `ef5b14f`. See the [sequence dataset loader](../agent/dataset/sequence.py) and the [observation history instructions](../README.md#observation-history).

<a id="a001"></a>

## A001 — 2024-09-03 20:03:27 -05:00 — Release the initial DPPO implementation

Published the initial DPPO source, benchmark configs, and user documentation in the repository's first commit.

**Evidence.** Commit `8293b09` and the current [implementation overview](../README.md#dppo-implementation).
