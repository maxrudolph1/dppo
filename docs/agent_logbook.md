# Agent logbook

This log tracks substantive work on DPPO. Timestamps use America/Chicago with explicit numeric UTC offsets. See the [experiment logbook](experiment_logbook.md) for explicitly requested study records.

Entries A001–A008 were reconstructed on December 1, 2026 from local Git history and repository documentation through commit `cc7234a`. The original prompts and any agent involvement are unknown. Historical timestamps are author commit times for the last cited milestone in each group. They identify when work was recorded in Git. Run times and historical test results are unverified.

## Table of contents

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
