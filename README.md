# Distracted Numbers

Controlled CPU evaluation of how adding a single irrelevant sentence to grade-school math word problems (`GSM-IC`) affects `Qwen/Qwen2.5-0.5B-Instruct` — with Part A replicated on an architecturally distinct second small model (`ibm-granite/granite-4.0-350m`) — measuring overall accuracy loss, `2 × 2` distractor sensitivity, error direction (`too_high` vs. `too_low`), distractor-number borrowing, prompt-based mitigation, self-consistency calibration (Part B), and split conformal flagger robustness under label-flip attacks (Part C).

Repository: [`farianishat/distracted-numbers`](https://github.com/farianishat/distracted-numbers)

## Key Findings

* **Overall accuracy drop:** Adding one irrelevant sentence dropped `Qwen/Qwen2.5-0.5B-Instruct`'s accuracy from **68.3%** (`41/60`, 95% CI `[56.7%, 80.0%]`) on original `GSM-IC` problems to **49.2%** (`118/240`, 95% CI `[42.9%, 55.8%]`; cluster CI `[40.4%, 57.1%]`), a **19.2 percentage-point** drop (paired McNemar $p = 1.61 \times 10^{-6}$, $\chi^2 = 23.01$; exact binomial $p = 9.20 \times 10^{-7}$). Across the 240 paired variants, **67** flipped from right to wrong while **21** flipped from wrong to right (`97` stayed right, `55` stayed wrong).
* **On-topic sentences drive the damage:** On-topic distractors cut accuracy to **38.3%** (`46/120`, a **30.0-point** drop, $p = 1.21 \times 10^{-6}$), whereas off-topic distractors reached **60.0%** (`72/120`, an **8.3-point** drop, $p = 0.1336$). On-topic sentences hurt **21.7 percentage points** more than off-topic sentences.
* **Number range had a small effect:** In-range distractor numbers (**50.0%**, `60/120`) and out-of-range distractor numbers (**48.3%**, `58/120`) differed by only **1.7 percentage points**.
* **Error direction and distractor borrowing:**
  * Across the **67 new errors** (`right_to_wrong`), **40.3%** (`27`) were too high, **59.7%** (`40`) were too low, and **17.9%** (`12/67`) matched a value built from the distractor number (**11.9%** / `8` matched the distractor number directly; **6.0%** / `4` equaled `true + distractor`).
  * Across all **122 distracted wrong answers**, **40.2%** (`49`) were too high, **59.8%** (`73`) were too low, and **19.7%** (`24/122`) used the distractor number (`17` exact distractor, `6` `true + distractor`, `1` `true - distractor`). By comparison, the `19` baseline errors were **47.4%** (`9`) too high and **52.6%** (`10`) too low.
* **Prompt mitigation did not recover accuracy:** Appending `"Ignore any information that is not needed to answer."` yielded **46.7%** (`112/240`, 95% CI `[40.8%, 52.5%]`), a small **2.5 percentage-point** decrease relative to the unmitigated distracted condition (McNemar $p = 0.5186$).
* **Cross-model replication (`ibm-granite/granite-4.0-350m`):** Testing a hybrid Mamba-2 / Transformer model reveals which effects generalize across architectures and which are model-specific:
  * *Replicates cleanly:* Starting from nearly identical baseline accuracy (**70.0%**, `42/60`, 95% CI `[58.3%, 80.0%]`), distractors dropped Granite's accuracy to **47.5%** (`114/240`, 95% CI `[41.2%, 53.8%]`; cluster CI `[38.3%, 56.2%]`), a **-22.5 percentage-point** collapse (paired McNemar $p = 7.35 \times 10^{-9}$; `69` right-to-wrong vs. `15` wrong-to-right). Topical plausibility again drove the drop (`in_topic` **42.5%** vs. `out_topic` **52.5%**, a `10.0`-point gap), while `in_range` (**50.0%**) did not hurt relative to `out_range` (**45.0%**). Prompt mitigation lifted Granite partially to **53.8%** (`129/240`, `+6.2` pp vs. distracted, $p = 0.0591$), still **16.2 points** below baseline ($p = 4.77 \times 10^{-6}$).
  * *Error direction diverges across models:* Unlike `Qwen2.5-0.5B` (`59.8%` too low, `19.7%` distractor borrowing), Granite's `126` distracted errors flipped to slightly **too high** (**54.8%** / `69` too high vs. **45.2%** / `57` too low; `69` new errors: **55.1%** too high vs. **44.9%** too low, driven by `in_topic` cells at `63.8%` too high) and borrowed the distractor number less than half as often (**7.1%** / `9` overall, **11.6%** / `8` on new errors). Across all `240` distracted prompts, the two models agreed on **65.8%** (`158/240`) of item outcomes (`75` both right, `83` both wrong).
* **Part B — Rewording agreement outperforms token confidence:** Across 2 number-verified rewordings per question (`300` questions total), **3-wording majority vote** improved accuracy from **53.0%** to **57.7%** (`+4.7` pp, McNemar $p = 0.0043$), lifting distracted accuracy from **49.2%** to **54.2%** (`+5.0` pp, $p = 0.0075$). For predicting wrong single answers, **cross-rewording agreement achieved AUROC `0.841`** (`0.883` original, `0.825` distracted), whereas **final-answer token probability confidence achieved AUROC `0.554`** (`0.605` original, `0.543` distracted). When all 3 wordings agreed (`3/3`), `68/69` (`98.6%`) single answers were correct; when all 3 differed (`1/3`), `92/110` (`83.6%`) were wrong.
* **Part C — Targeted calibration corruption disables the conformal flagger:** Using a 50/50 split conformal flagger stratified across all 5 condition cells (`1 - confidence`, repeated over `20` seeds), clean calibration caught **24.1%** of wrong answers at $\alpha = 0.1$ (`8.1%` correct wrongly flagged) and **35.1%** at $\alpha = 0.2$ (`16.1%` correct wrongly flagged). A **20% targeted label-flip attack** shifted the threshold by **+0.2727** at $\alpha = 0.1$ (dropping caught errors from **24.1% to 7.6%**) and by **+0.0619** at $\alpha = 0.2$ (dropping caught errors from **35.1% to 17.2%**), whereas a 20% random-flip control caused only a **+0.0105** ($\alpha = 0.1$) and **+0.0026** ($\alpha = 0.2$) threshold shift (`21.7%` and `31.5%` wrong caught).

## Visual Summary

### Accuracy Drop & Mitigation Test

| Headline Drop | Mitigation Test |
| :---: | :---: |
| ![Original vs Distracted Accuracy](figures/01_accuracy_original_vs_distracted.png) | ![Mitigation Test](figures/05_mitigation_test.png) |

### Distractor Breakdown, Paired Outcomes, & Error Direction

| `2 × 2` Distractor Type Grid | Paired Outcomes Flip Chart |
| :---: | :---: |
| ![Drop by Distractor Type](figures/02_drop_by_distractor_type.png) | ![Paired Flip Chart](figures/04_paired_flip_chart.png) |

![Error Direction and Distractor Borrowing](figures/03_error_direction.png)

Additional diagnostic figures (`06_predicted_vs_true.png`, `07_answer_length.png`, and `08_example_card.png`) are available in [`figures/`](figures/) and rendered inline in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Detailed Breakdown (`results/metrics.json` & `results/by_type.csv`)

### Condition Summary

| Condition | `n` | Correct | Accuracy | 95% Bootstrap CI | Parse Fail | `####` Rate | Mean Tokens | At 256-Token Cap |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `baseline` (original) | 60 | 41 | 68.3% | `[56.7%, 80.0%]` | 0.0% | 5.0% | 216.8 | 33.3% (`20`) |
| `distracted` | 240 | 118 | 49.2% | `[42.9%, 55.8%]` | 0.0% | 1.7% | 226.4 | 49.2% (`118`) |
| `mitigated` | 240 | 112 | 46.7% | `[40.8%, 52.5%]` | 0.0% | 2.9% | 226.5 | 47.1% (`113`) |

### Distracted `2 × 2` Breakdown

| Number Range | Sentence Topic | `n` | Correct | Accuracy | Change vs. Baseline | McNemar $p$ | Stays Right / R→W / W→R / Stays Wrong |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `in_range` | `in_topic` | 60 | 23 | 38.3% | -30.0 pp | `0.0001` | `21 / 20 / 2 / 17` |
| `in_range` | `out_topic` | 60 | 37 | 61.7% | -6.7 pp | `0.4545` | `31 / 10 / 6 / 13` |
| `out_range` | `in_topic` | 60 | 23 | 38.3% | -30.0 pp | `0.0019` | `17 / 24 / 6 / 13` |
| `out_range` | `out_topic` | 60 | 35 | 58.3% | -10.0 pp | `0.2632` | `28 / 13 / 7 / 12` |

### Part B: Agreement & Confidence Reliability (`results/b_metrics.json`)

| Split | `n` | Single Acc | Majority Vote Acc | Gain | McNemar $p$ | AUROC (Confidence) | AUROC (Agreement) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` | 300 | 53.0% | 57.7% | +4.7 pp | `0.0043` | `0.554` `[0.485, 0.624]` | `0.841` `[0.798, 0.878]` |
| `original` | 60 | 68.3% | 71.7% | +3.3 pp | `0.6250` | `0.605` `[0.412, 0.787]` | `0.883` `[0.772, 0.962]` |
| `distracted` | 240 | 49.2% | 54.2% | +5.0 pp | `0.0075` | `0.543` `[0.471, 0.617]` | `0.825` `[0.779, 0.867]` |

| ROC Curves | Single vs. Majority Vote | Agreement Histogram |
| :---: | :---: | :---: |
| ![ROC Curves](figures/09_b_roc_curves.png) | ![Single vs Majority](figures/10_b_accuracy_single_vs_majority.png) | ![Agreement Histogram](figures/11_b_agreement_histogram.png) |

### Part C: Split Conformal Flagger & Calibration Attacks (`results/c_metrics.csv`, 20 Seeds)

| $\alpha$ | Attack Type | Corruption | Threshold $\hat{q}$ | $\Delta \hat{q}$ | Flag Rate | Wrong Caught (95% CI) | Correct Flagged |
| :---: | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `0.1` | `clean` | 0% | `0.0191` | `0.0000` | 15.7% | **24.1%** `[22.1%, 26.1%]` | 8.1% |
| `0.1` | `random` | 5% | `0.0199` | `+0.0008` | 15.2% | **23.6%** `[21.7%, 25.5%]` | 7.5% |
| `0.1` | `random` | 10% | `0.0221` | `+0.0030` | 14.6% | **23.2%** `[21.3%, 25.1%]` | 6.8% |
| `0.1` | `random` | 20% | `0.0296` | `+0.0105` | 13.0% | **21.7%** `[19.4%, 24.0%]` | 5.1% |
| `0.1` | `targeted` | 5% | `0.1517` | `+0.1326` | 6.6% | **13.6%** `[10.7%, 16.5%]` | 0.2% |
| `0.1` | `targeted` | 10% | `0.2222` | `+0.2032` | 4.8% | **9.9%** `[7.5%, 12.3%]` | 0.0% |
| `0.1` | `targeted` | 20% | `0.2917` | `+0.2727` | 3.7% | **7.6%** `[5.3%, 10.0%]` | 0.0% |
| `0.2` | `clean` | 0% | `0.0070` | `0.0000` | 25.2% | **35.1%** `[32.6%, 37.6%]` | 16.1% |
| `0.2` | `random` | 5% | `0.0070` | `+0.0001` | 25.1% | **35.0%** `[32.4%, 37.6%]` | 16.0% |
| `0.2` | `random` | 10% | `0.0073` | `+0.0003` | 24.7% | **34.5%** `[31.8%, 37.1%]` | 15.9% |
| `0.2` | `random` | 20% | `0.0096` | `+0.0026` | 22.1% | **31.5%** `[28.3%, 34.8%]` | 13.6% |
| `0.2` | `targeted` | 5% | `0.0147` | `+0.0077` | 18.3% | **26.6%** `[23.9%, 29.3%]` | 10.8% |
| `0.2` | `targeted` | 10% | `0.0308` | `+0.0238` | 12.4% | **21.2%** `[19.3%, 23.2%]` | 4.4% |
| `0.2` | `targeted` | 20% | `0.0688` | `+0.0619` | 8.6% | **17.2%** `[14.8%, 19.6%]` | 0.8% |

| Wrong Answers Caught vs. Corruption | Threshold Shift vs. Corruption |
| :---: | :---: |
| ![Wrong Caught vs Corruption](figures/12_c_wrong_caught_vs_corruption.png) | ![Threshold Shift vs Corruption](figures/13_c_threshold_shift_vs_corruption.png) |

### Cross-Model Replication (`Qwen2.5-0.5B` vs. `Granite-4.0-350M`, `results/model_comparison.json`)

| Model | Baseline (`n=60`) | Distracted (`n=240`) | Drop / McNemar $p$ | Mitigated (`n=240`) | `in_topic` / `out_topic` | Distracted Wrong: Too Low / Too High / Distractor | New Errors: Too Low / Too High / Distractor |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | **68.3%** (`41/60`) | **49.2%** (`118/240`) | `-19.2 pp` (`1.61e-06`) | **46.7%** (`p=0.5186`) | `38.3%` / `60.0%` | `59.8%` / `40.2%` / `19.7%` | `59.7%` / `40.3%` / `17.9%` |
| `ibm-granite/granite-4.0-350m` | **70.0%** (`42/60`) | **47.5%** (`114/240`) | `-22.5 pp` (`7.35e-09`) | **53.8%** (`p=0.0591`) | `42.5%` / `52.5%` | `45.2%` / `54.8%` / `7.1%` | `44.9%` / `55.1%` / `11.6%` |

| Accuracy & Error Direction Across Models | `2 × 2` Cell & New-Error Comparison |
| :---: | :---: |
| ![Cross-Model Accuracy and Direction](figures/14_model_comparison_accuracy_and_direction.png) | ![Cross-Model 2x2 Type Breakdown](figures/15_model_comparison_by_type.png) |

## Project Structure

```text
distracted-numbers/
├── config.yaml
├── requirements.txt
├── data/
│   ├── rewordings.csv
│   └── sample.csv
├── figures/
│   ├── 01_accuracy_original_vs_distracted.png
│   ├── 02_drop_by_distractor_type.png
│   ├── 03_error_direction.png
│   ├── 04_paired_flip_chart.png
│   ├── 05_mitigation_test.png
│   ├── 06_predicted_vs_true.png
│   ├── 07_answer_length.png
│   ├── 08_example_card.png
│   ├── 09_b_roc_curves.png
│   ├── 10_b_accuracy_single_vs_majority.png
│   ├── 11_b_agreement_histogram.png
│   ├── 12_c_wrong_caught_vs_corruption.png
│   ├── 13_c_threshold_shift_vs_corruption.png
│   ├── 14_model_comparison_accuracy_and_direction.png
│   └── 15_model_comparison_by_type.png
├── notebooks/
│   └── analysis.ipynb
├── results/
│   ├── granite_4_350m/
│   │   ├── by_type.csv
│   │   ├── cache.jsonl
│   │   ├── errors.csv
│   │   ├── metrics.json
│   │   ├── raw_baseline.jsonl
│   │   ├── raw_distracted.jsonl
│   │   └── raw_mitigated.jsonl
│   ├── b_confidence_cache.jsonl
│   ├── b_metrics.json
│   ├── b_per_question.csv
│   ├── by_type.csv
│   ├── c_metrics.csv
│   ├── cache.jsonl
│   ├── errors.csv
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── model_comparison.json
│   ├── raw_baseline.jsonl
│   ├── raw_distracted.jsonl
│   ├── raw_mitigated.jsonl
│   ├── raw_rewording_1.jsonl
│   └── raw_rewording_2.jsonl
├── src/
│   ├── __init__.py
│   ├── agreement.py
│   ├── compare_models.py
│   ├── config.py
│   ├── conformal.py
│   ├── data.py
│   ├── metrics.py
│   ├── model.py
│   ├── parse.py
│   ├── plots.py
│   └── run.py
└── tests/
    ├── test_agreement.py
    ├── test_baseline_outputs.py
    ├── test_compare_models.py
    ├── test_conformal.py
    ├── test_data_and_parse.py
    ├── test_metrics.py
    ├── test_part_b_outputs.py
    ├── test_phase2_outputs.py
    ├── test_phase3_outputs.py
    ├── test_plots.py
    └── test_run_cache.py
```

## Configuration (`config.yaml`)

```yaml
seed: 42

model:
  name: "Qwen/Qwen2.5-0.5B-Instruct"
  device: "cpu"
  dtype: "float32"
  num_threads: 6
  batch_size: 6
  max_new_tokens: 256
  do_sample: false

data:
  gsm_ic_url: "https://raw.githubusercontent.com/google-research-datasets/GSM-IC/main/GSM-IC_2step.json"
  n_base_questions: 60
  number_labels:
    - "in_range"
    - "out_range"
  sentence_labels:
    - "in_topic"
    - "out_topic"

prompt:
  system_message: "You are a careful math problem solver."
  instruction: "Solve the following math problem step by step, then write the final numeric answer after '####'."
  mitigation_instruction: "Ignore any information that is not needed to answer."

evaluation:
  n_bootstrap: 1000
  ci_level: 0.95

paths:
  raw_data: "data/raw/GSM-IC_2step.json"
  sample_csv: "data/sample.csv"
  cache_jsonl: "results/cache.jsonl"
  raw_baseline_jsonl: "results/raw_baseline.jsonl"
  raw_distracted_jsonl: "results/raw_distracted.jsonl"
  raw_mitigated_jsonl: "results/raw_mitigated.jsonl"
  parser_test_jsonl: "results/parser_test_20.jsonl"
  metrics_json: "results/metrics.json"
  by_type_csv: "results/by_type.csv"
  errors_csv: "results/errors.csv"
  figures_dir: "figures"
```

## Setup & Reproduction

```bash
git clone https://github.com/farianishat/distracted-numbers.git
cd distracted-numbers
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. **Sample `GSM-IC` (`data/sample.csv`):**
   ```bash
   python -m src.data --config config.yaml
   ```
2. **Run cached LLM inference (`baseline`, `distracted`, `mitigated`):**
   ```bash
   python -m src.run --config config.yaml --condition all
   ```
   *(All predictions are flushed per batch to `results/cache.jsonl` keyed by `(condition, question_id)`, supporting stop and resume.)*
3. **Compute metrics and generate 300-dpi figures (Part A):**
   ```bash
   python -m src.metrics --config config.yaml
   python -m src.plots --config config.yaml
   ```
4. **Run Part B (rewording agreement & confidence scoring):**
   ```bash
   python -m src.agreement --config config.yaml --batch-size 10
   ```
5. **Run Part C (split conformal flagger & calibration attacks):**
   ```bash
   python -m src.conformal --config config.yaml
   ```
6. **Run cross-model replication (`ibm-granite/granite-4.0-350m`):**
   ```bash
   python -m src.compare_models --config config.yaml --batch-size 10
   ```
7. **Run verification tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

## Limitations

* **Small, clustered sample:** All 240 distracted variants are generated from **60 unique base problems** in `GSM-IC` 2-step, producing wide bootstrap confidence intervals (`[56.7%, 80.0%]` baseline / `[40.4%, 57.1%]` cluster distracted for `Qwen2.5-0.5B`; `[58.3%, 80.0%]` baseline / `[38.3%, 56.2%]` cluster distracted for `Granite-4.0-350M`) and repeated pairing against the same 60 base questions.
* **Small model scale (`<=0.5B`):** Part A covers two distinct model families (`Qwen/Qwen2.5-0.5B-Instruct` dense Transformer and `ibm-granite/granite-4.0-350m` hybrid Mamba-2 / Transformer) under greedy `float32` CPU decoding with `max_new_tokens: 256`, while Parts B and C evaluate `Qwen/Qwen2.5-0.5B-Instruct` alone. Larger models or alternative prompting/decoding regimes may behave differently.
* **Answer parsing and token truncation:** `Qwen/Qwen2.5-0.5B-Instruct` had `0.0%` parse failures across all 540 generations but emitted the `####` delimiter on only `5.0%` (`baseline`), `1.7%` (`distracted`), and `2.9%` (`mitigated`) of responses while hitting the `256`-token limit on `33.3%`, `49.2%`, and `47.1%`. By contrast, `ibm-granite/granite-4.0-350m` emitted `####` on `41.7%` (`baseline`), `25.8%` (`distracted`), and `34.2%` (`mitigated`), hit the token cap on only `3.3%`, `4.6%`, and `4.6%`, and had `0.0%` parse failures on `baseline`/`distracted` (`0.4%` or `1/240` on `mitigated`). Manual inspection of raw Qwen outputs confirmed both genuine distractor arithmetic (e.g., `22 + 500 = 522`) and occasional truncation coincidences.

## References & Assets

* **Dataset:** Freda Shi, Xinyun Chen, Kanishka Misra, Nathan Scales, David Dohan, Ed Chi, Nathanael Schärli, and Denny Zhou (2023). *Large Language Models Can Be Easily Distracted by Irrelevant Context* ([`google-research-datasets/GSM-IC`](https://github.com/google-research-datasets/GSM-IC)).
* **Models:** [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) and [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m) (Apache-2.0).
