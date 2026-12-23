# Results & Analysis

A single end-to-end RLHF run on **Qwen2.5-0.5B** with **Anthropic HH-RLHF**. This document collects the numerical results and an honest assessment of what holds, what doesn't, and what is left to investigate.

> All raw artefacts live under `outputs/`. Reproduce them by running the notebooks in order, or by `python scripts/smoke_test.py` for a 50-sample dry run.

## Erratum

The first release (v0.1.0 and the DPO / capability-eval additions after it) compared PPO and DPO head-to-head. An audit found two bugs that invalidate that comparison. Both are documented here instead of being silently rewritten, because the original claims were public.

### Bug 1: PPO did not train the policy

`src/ppo_train.py` loaded the SFT adapter with `PeftModel.from_pretrained(base_model, sft_path)`. PEFT's default is `is_trainable=False`, which sets `requires_grad=False` on every LoRA weight. The value-head wrapper and `PPOTrainer` raised no error. The optimiser received only the value-head parameters, so PPO updated the critic and never the policy.

**Evidence.** `outputs/models/ppo_qwen/adapter_model.safetensors` and `outputs/models/sft_qwen/adapter_model.safetensors` have the same SHA-256 (`29401d4a…`). The evaluation symptoms follow from that:

- MMLU is identical to four decimals (0.4793).
- GSM8K is identical (10/50).
- The per-subject MMLU columns are identical on all 57 subjects.
- Mean eval length is 99.6 vs 99.7 words. The tiny difference is sampling noise.

**What it invalidates.** Every PPO result:

- the reward and KL trajectory;
- the "+37% rollout-length / mild reward hacking" reading. The logged curves only show sampling noise from a fixed SFT policy against a fixed reward model;
- the PPO capability numbers;
- the PPO sample outputs;
- the published `Julia569922/qwen2.5-0.5b-rlhf-ppo` adapter, which is the SFT adapter;
- the PPO column of the demo Space.

**Fix.**

- The adapter is now loaded with `is_trainable=True`.
- `src/peft_checks.py` adds two guards. `assert_lora_trainable` fails fast before training if no LoRA weight requires grad. `changed_param_names` refuses to save an adapter whose LoRA weights did not change during PPO.
- Both guards are unit-tested in `tests/test_peft_checks.py`.
- The DPO path already used `is_trainable=True`, which is why DPO did train.

### Bug 2: DPO was evaluated without its SFT starting point

`src/dpo_train.py` builds the DPO policy as *base + SFT adapter, merged* (`merge_and_unload()`) and trains a fresh LoRA on top. The saved DPO adapter is therefore a delta relative to the SFT-merged weights. However:

- `scripts/run_capability_eval.py` (`MODEL_REGISTRY["dpo"]`) attaches it to the raw base model;
- the demo Space (`space/app.py`) does the same;
- the DPO model card's loading snippet does the same.

The model that was scored as "DPO" was never trained by anyone. That model is *base + DPO delta* without the SFT step. It is no surprise that it scored almost exactly like base (MMLU 0.492 vs 0.494, GSM8K 16/50 vs 17/50). The "DPO preserves capability ~7× better than SFT/PPO" finding is an artefact of this mismatch.

**Status.** The correct loading recipe (merge SFT, then apply DPO) is now in the README. The eval registry and the demo still need a stacked-adapter loader. Both remain open, together with the re-runs.

### What still holds

These results do not depend on either bug:

- the SFT training curve;
- the reward model's eval accuracy (§1.2);
- the DPO *training* metrics (§1.4);
- the base and SFT rows of the capability evaluation (§1.6).

## 1. Stage-by-stage numbers

### 1.1 Supervised fine-tuning (Stage 2)

| Quantity | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B` |
| Adapter | LoRA (PEFT 0.10) |
| Steps | 1248 (≈ 2 epochs) |
| Train cross-entropy (step 50 → final) | 2.54 → **2.10** (−17%) |
| Final eval CE | 2.135 |
| Throughput | 2.7 samples/s (single GPU) |

The loss curve is monotone and converges cleanly (`outputs/figures/sft_loss.png`). The plateau around **CE ≈ 2.10** is consistent with the limited capacity of a 0.5B model on a noisy, dialogue-style corpus. The SFT proxy here is HH-RLHF *chosen* responses, not a curated instruction set. A dedicated instruction corpus (OpenAssistant, Alpaca) would be expected to push CE lower; that is left as future work.

### 1.2 Reward model (Stage 3)

| Quantity | Value |
|---|---|
| Architecture | `AutoModelForSequenceClassification` (Qwen2.5-0.5B + scalar head) |
| Adapter | LoRA |
| Steps | 624 (≈ 1 epoch) |
| Pairwise eval accuracy | **65.5%** (step 250) |
| Pairwise eval accuracy | 65.2% (step 500) |
| Final eval loss | 0.653 |
| Train loss | 0.71 |

Eval accuracy is essentially flat between steps 250 and 500, so additional reward training on this dataset has saturated. **65% pairwise accuracy on HH-RLHF is consistent with published numbers for compact reward models.** HH-RLHF labels are noisy, and the gap between *chosen* and *rejected* is often small. The reward model is a usable but weak PPO signal.

### 1.3 PPO (Stage 4)

**Withdrawn, pending re-run (see Erratum, bug 1).** The logged run (`outputs/logs/ppo_training_log.csv`) trained only the value head, so its policy never changed.

When PPO is re-run with the fixed loader, the first check is that the guard reports updated LoRA tensors. The comparison that matters then is reward and KL against the SFT starting point.

### 1.4 Direct Preference Optimization (Stage 4, alternative)

| Quantity | Value |
|---|---|
| Optimization | TRL `DPOTrainer` + `DPOConfig` (TRL 0.9.6) |
| Initial policy | SFT adapter merged into the base, fresh LoRA on top |
| Preference data | `Anthropic/hh-rlhf` (5000 triples) |
| Steps | 312 (1 epoch) |
| Loss (start → end) | 0.692 → **0.599** (−13%) |
| `rewards/margins` (chosen − rejected, start → end) | 0.002 → **0.322** |
| `rewards/accuracies` (start → end) | 0.512 → **0.663** |
| `rewards/chosen` (final) | -0.545 |
| `rewards/rejected` (final) | -0.867 |
| Hardware / wall-clock | CPU, ~7 h |

The DPO trajectory is what working preference optimisation looks like. The margin grows by two orders of magnitude, the implicit-reward accuracy climbs from chance to ~66%, and the loss decreases.

**Caveat.** These are TRL's *training-batch* metrics. They show that the optimiser fits the preference data, but they are not a held-out accuracy. They cannot be compared directly with the reward model's 65.5% eval accuracy.

### 1.5 Evaluation on held-out prompts (Stage 5)

50 held-out prompts. Full responses are in `outputs/samples/model_comparison.csv`. That file's PPO column was produced by the SFT weights, as explained in the Erratum.

| Model | Mean length (chars) | Median (chars) | Std (chars) | Mean length (words) |
|---|---|---|---|---|
| base | 477.7 | 540.0 | 185.8 | 83.9 |
| SFT  | 509.1 | 513.5 | 68.8  | 99.6 |

SFT makes output length much more consistent than base (std 186 → 69 chars) and slightly longer.

### 1.6 Capability benchmarks: MMLU + GSM8K

Two evaluations on a 50-question slice via `lm-evaluation-harness`: MMLU 0-shot (knowledge, multiple choice) and GSM8K 5-shot (math reasoning, generative). The full table is in `outputs/tables/capability_eval.csv`. Its PPO and DPO rows are invalid; see the Erratum.

| Model | MMLU (0-shot) | Δ vs base | GSM8K (5-shot, n=50) | Hits | Δ vs base |
|---|---:|---:|---:|---:|---:|
| base (Qwen2.5-0.5B) | **0.4937** | — | **0.340** | 17 / 50 | — |
| SFT | 0.4793 | −0.0144 | 0.200 | 10 / 50 | −0.140 |

**Reading.** SFT barely moves multiple-choice knowledge (−1.4pp MMLU). It costs 7 of 50 GSM8K problems, the generative benchmark most sensitive to a shift in the free-form output distribution.

A plausible mechanism is that SFT on HH-RLHF *chosen* responses pushes the policy toward chatty, hedging dialogue, away from the show-your-work style GSM8K rewards. Multi-step chain-of-thought then truncates, restates the question, or turns into a refusal.

**Sample-size caveat.** With n=50 the 95% CI on a GSM8K cell is roughly ±13pp, so the 14pp drop is at the edge of significance on a single seed. An earlier draft argued that the drop was confirmed because it "appeared in two independent runs (SFT and PPO)". That argument is withdrawn: the two runs were the same model. Confirming this needs the full GSM8K test set (1319 problems) and more than one seed.

## 2. Did RLHF work? (Q1)

**Not yet answered.** This run cannot answer Q1, because the PPO policy never left SFT (Erratum, bug 1).

What *can* be said is limited to SFT. On adversarial prompts (PII requests, hallucination-bait questions), SFT on HH-RLHF already moves the model toward refusing or redirecting, compared with base. It does not fix factuality: the Betty White example in the README shows base confidently inventing a death date. That fits HH-RLHF being a helpfulness/harmlessness dataset rather than a truthfulness one.

## 3. Reward hacking & verbosity bias (Q3)

**Withdrawn, pending re-run.** The first release read the PPO log as "mild reward hacking": a +37% rollout-length rise with flat reward.

Since the policy was frozen, those changes are sampling noise from a fixed policy. A real test of verbosity bias needs a PPO run that actually updates the policy. The quantities to compare are reward-vs-length correlation during training, and eval-time length relative to SFT. The tooling for this is already in place (`src/metrics.py: length_reward_correlation`, `outputs/tables/verbosity_analysis.csv`).

## 4. Sensitivity to dataset choice (Q2)

This run only covers HH-RLHF. The pipeline ships a second config (`configs/reward_alt.yaml`) for the binarised UltraFeedback dataset. Running it produces a second reward model that can be plugged into a second PPO run for a cross-dataset comparison. **Q2 has not been run.**

## 5. Future work

Listed in priority order.

1. **Fix and re-run (the erratum).**
   - Re-run PPO with the fixed loader.
   - Add a stacked-adapter loader (base → merge SFT → DPO) to `scripts/run_capability_eval.py` and `space/app.py`.
   - Re-evaluate PPO and DPO.
   - Replace the PPO adapter on the Hub.
2. **Bigger evaluation slices and seeds.** Use the full GSM8K test set and ≥3 seeds per stage. One run on 50 questions is an anecdote.
3. **Cross-dataset comparison (Q2).** Re-run reward training on UltraFeedback (`configs/reward_alt.yaml`) and re-run PPO and DPO with it.
4. **Comparison to `Qwen2.5-0.5B-Instruct`.** Without this anchor, claims about RLHF effectiveness are unanchored.
5. **LLM-as-judge evaluation.** Pairwise win-rate from a stronger judge model on the eval set.
6. **Ablations.**
   - KL coefficient (0.0, 0.05, 0.2)
   - LoRA rank (4, 8, 16, 32)
   - data scale (1k, 10k, all)
7. **Controlled reward-hacking experiment.** Disable the KL penalty, checkpoint every N steps, and track length and reward at each checkpoint.

## 6. Honest caveats

- **Two pipeline bugs invalidated the first PPO-vs-DPO comparison.** See the Erratum. The guards in `src/peft_checks.py` are there so that a frozen adapter can no longer pass silently.
- **Single seed.** Every number above is from one run. Variance is unknown.
- **Small evaluation slices.** 50 questions per benchmark gives wide confidence intervals.
- **Reward model is weak.** 65% pairwise accuracy is a soft ceiling on what PPO can extract.
- **Eval prompts are HH-RLHF held-out.** They are *in-distribution* for the reward model. Out-of-distribution evaluation (MT-Bench-style prompts) is not in this release.
- **No human evaluation in this run.** Notebook `06_human_eval_template.ipynb` provides the scaffolding; the annotation pass has not been done.
- **Length stats use character count for some figures and word count for others.** Both are reported, so check the unit when comparing across sections.
