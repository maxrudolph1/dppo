# Experiment logbook

This log records experiments at the user's explicit request. Use America/Chicago timestamps with numeric UTC offsets for new entries. See the [agent logbook](agent_logbook.md) for implementation and documentation work.

The log was initialized on December 1, 2026. The [pre-training guide](../cfg/pretraining.md) and [fine-tuning guide](../cfg/finetuning.md) describe the upstream paper's configurations.

## Table of contents

- [E002 — Scratch MLP saturation and execution horizons on DeXtreme](#e002)
- [E001 — DeXtreme scratch DPPO at four execution horizons](#e001)

<a id="e002"></a>

## E002 — 2026-12-14 10:38:46 -0600 — Scratch MLP saturation and execution horizons on DeXtreme

Direct clean-action prediction restored command variability, but the strongest scratch DPPO checkpoints reached the goal in only four of 5,120 episodes compared with 27 for vanilla PPO and 19 for EigenDExplore PPO.

**Completed on December 13, 2026.** This follow-up to [E001](#e001) used separate interactive allocations. The original one-action policies collapsed to constant commands at both actor learning rates. We ran 12 short screens and seven full MLP trials. Each full trial trained from scratch for 98,304,000 steps on three A100s with seed 101. The queued sweep was unchanged.

![Success rate, episode return and command variation across five evaluation seeds for PPO and scratch MLP policies](dextreme-horizons.png)

The December 13 plot uses five additional simulator seeds and 1,024 episodes per seed. Predicting two actions and executing both raised command variation, but even–odd alternation explained 72.5% of its variance. Executing one action per tick explained only 3.9% by the same measure. The single training seed and sparse successes leave the relative ranking of horizons uncertain.

| Predicted | Executed | Replan rate | Successes / 5,120 | Mean return |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 30 Hz | 4 | 16.76 |
| 2 | 1 | 30 Hz | 4 | 14.55 |
| 2 | 2 | 15 Hz | 2 | 16.13 |

All three used four denoising steps, normalized observations, a training noise floor of 1 and clipping at the simulator boundary. Each rollout covered 16 ticks per lane and 64 optimizer updates. The two-action execution run halved the minibatch size to match the update count.

See [A030](agent_logbook.md#a030), [EigenDExplore E004](https://github.com/maxrudolph1/eigendexplore/blob/main/docs/experiment_logbook.md#e004) and the [report, data and W&B links](https://github.com/maxrudolph1/eigendexplore/tree/main/docs/dextreme-horizons). From EigenDExplore, run `cd docs/dextreme-horizons && python figure.py` with Matplotlib to regenerate the plot from the per-seed scores.

<a id="e001"></a>

## E001 — 2026-12-13 10:30:56 -0600 — DeXtreme scratch DPPO at four execution horizons

Both randomly initialized policies completed a three-GPU check with eight executed targets and scored zero successes in 1,024 evaluation episodes each.

**Staged.** The eight-condition sweep has no confirmed batch results at this snapshot. Each model predicts 30 Hz joint targets (16 for U-Net, eight for MLP) and executes 1, 2, 4 or 8 per decision. Each task trains all 20 denoising transitions with seed 101 for 98,304,000 environment steps. Each rollout covers 16 control ticks in 3,072 environments. No demonstrations, pretrained weights or human prior are used.

**Completed checks.** All eight conditions passed synthetic updates. The two simulator checks below each cover 983,040 steps. Evaluation used seed 202 and a 480-tick cap. Initial observations differed between policies.

| Policy | Training mean step reward | Evaluation mean return ± SE | Evaluation successes |
| --- | ---: | ---: | ---: |
| U-Net | −0.2213 | −7.01 ± 1.02 | 0 / 1,024 |
| MLP | −0.3738 | −35.55 ± 1.14 | 0 / 1,024 |

![Training reward over 20 updates rises for U-Net and stays below −0.33 for MLP](experiments/e001-scratch.png)

U-Net training reward improved over the check. One seed and one execution length cannot establish a preferred horizon. Plot generated 2026-12-13 from [per-update training metrics](experiments/e001-scratch.csv) in the two simulator runs. The shared W&B reporting interval covers the entire plot.

[Scratch training guide](dexterous-dppo.md#train-chunked-dextreme-policies-from-scratch) · [Verification record](agent_logbook.md#a028)
