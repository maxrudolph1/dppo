# Experiment logbook

This log records experiments at the user's explicit request. Use America/Chicago timestamps with numeric UTC offsets for new entries. See the [agent logbook](agent_logbook.md) for implementation and documentation work.

The log was initialized on December 1, 2026. The [pre-training guide](../cfg/pretraining.md) and [fine-tuning guide](../cfg/finetuning.md) describe the upstream paper's configurations.

## Table of contents

- [E001 — DeXtreme scratch DPPO at four execution horizons](#e001)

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
