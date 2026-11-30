# Distracted Numbers

Controlled CPU benchmark testing how a single irrelevant sentence affects small open-weights LLMs on grade-school math problems (`GSM-IC`) — across single-model distraction & error direction (**Part A**), cross-architecture replication (**`Qwen2.5-0.5B` vs. `Granite-4.0-350M`**), self-consistency vs. token confidence (**Part B**), and split conformal flagger robustness under calibration label-flip attacks (**Part C**).

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Inference: CPU-only](https://img.shields.io/badge/inference-CPU--only-informational.svg)](config.yaml)

Repository: [`farianishat/distracted-numbers`](https://github.com/farianishat/distracted-numbers) · Full Walkthrough: [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)

---

## At a Glance

| Experiment | Scope | Headline Result | Artifact |
| :--- | :--- | :--- | :--- |
| **Part A — Distraction & Error Skew** | `Qwen/Qwen2.5-0.5B-Instruct` (`60` orig + `240` dist) | Accuracy drops **68.3% → 49.2%** (`-19.2 pp`, `p = 1.61e-6`); `59.8%` of wrong answers lean **too low**, `19.7%` borrow the distractor; prompt mitigation yields **46.7%** (`p = 0.5186`) | [`results/metrics.json`](results/metrics.json) |
| **Cross-Model Replication** | `ibm-granite/granite-4.0-350m` (`60` orig + `240` dist + `240` mit) | Drop (**70.0% → 47.5%**, `-22.5 pp`, `p = 7.35e-9`) & `in_topic` damage replicate, but errors flip **too high** (`54.8%`) with only `7.1%` distractor borrowing | [`results/model_comparison.json`](results/model_comparison.json) |
| **Part B — Agreement vs. Confidence** | `2` number-verified rewordings × `300` questions | **3-wording majority vote** lifts accuracy **53.0% → 57.7%** (`+4.7 pp`, `p = 0.0043`); agreement predicts errors (**AUROC `0.841`**) vs. token confidence (`0.554`) | [`results/b_metrics.json`](results/b_metrics.json) |
| **Part C — Conformal Flagger Attack** | `1 - confidence`, `50/50` split (`5` cells), `20` seeds | **20% targeted calibration flips** cut wrong-answers-caught from **24.1% → 7.6%** at `α = 0.1` (`Δq̂ = +0.2727`), while random flips leave **21.7%** (`Δq̂ = +0.0105`) | [`results/c_metrics.csv`](results/c_metrics.csv) |

![Cross-Model Accuracy and Direction](figures/14_model_comparison_accuracy_and_direction.png)

## Key Takeaways

* **Irrelevant sentences cause ~20-point accuracy drops across architectures:** Adding one irrelevant sentence lowers accuracy from **68.3% → 49.2%** on `Qwen2.5-0.5B-Instruct` (`-19.2 pp`) and from **70.0% → 47.5%** on `Granite-4.0-350M` (`-22.5 pp`). Adding `"Ignore any information that is not needed to answer."` gives **46.7%** (`-2.5 pp`, `p = 0.5186`) on Qwen and a partial **53.8%** (`+6.2 pp`, `p = 0.0591`) on Granite, leaving both well below baseline.
* **On-topic prose drives distraction, not numeric range:** On both models, topically relevant distractors do far more damage than off-topic sentences (`38.3%` vs. `60.0%` on Qwen; `42.5%` vs. `52.5%` on Granite), whereas in-range vs. out-of-range numbers differ little (`50.0%` vs. `48.3%` on Qwen; `50.0%` vs. `45.0%` on Granite).
* **Error direction is model-specific rather than universal:** On `Qwen2.5-0.5B-Instruct`, distracted errors skew **too low** (`59.8%` overall; `59.7%` on new errors) and `19.7%` incorporate the distractor number directly or via `true ± distractor`. On `Granite-4.0-350M`, wrong answers instead lean slightly **too high** (`54.8%` overall; `63.8%` on `in_topic` items) and copy the distractor less than half as often (`7.1%`).
* **Cross-rewording agreement beats token probability:** Unanimous `3/3` agreement across rewordings is correct **98.6%** (`68/69`) of the time, while `1/3` disagreement is wrong **83.6%** (`92/110`). Final-answer token probability confidence provides near-chance discrimination (`AUROC = 0.554`).
* **Targeted calibration label corruption silently breaks conformal flagging:** Flipping the `20%` most influential calibration labels shifts the threshold by `+0.2727` (`α = 0.1`) and `+0.0619` (`α = 0.2`), collapsing error recall from **24.1% → 7.6%** (`α = 0.1`) and **35.1% → 17.2%** (`α = 0.2`).

---

## Experiments & Results

### 1. Part A: Single-Model Distraction, Breakdown & Mitigation (`Qwen/Qwen2.5-0.5B-Instruct`)

From the `60` base 2-step problems in `GSM-IC`, [`data/sample.csv`](data/sample.csv) pairs each original question (`60`) with `4` distracted variants (`240` total), one per `number_label × sentence_label` cell (`seed = 42`, greedy `float32` CPU decoding, `max_new_tokens = 256`).

* **Paired outcomes (`distracted` vs. `baseline`):** `97` stayed right, `67` flipped right-to-wrong (`right_to_wrong`), `21` flipped wrong-to-right, and `55` stayed wrong (`p = 1.61e-6`, `χ² = 23.01`; exact binomial `p = 9.20e-7`).
* **Error direction (`results/metrics.json`):** Among the `67` new errors (`right_to_wrong`), `40.3%` (`27`) were too high, `59.7%` (`40`) were too low, and `17.9%` (`12/67`) matched the distractor (`8` exact / `11.9%`, `4` `true + distractor` / `6.0%`). Across all `122` distracted errors, `40.2%` (`49`) were too high, `59.8%` (`73`) were too low, and `19.7%` (`24/122`) used the distractor (`17` exact, `6` `true + distractor`, `1` `true - distractor`); baseline errors (`19`) were `47.4%` (`9`) too high and `52.6%` (`10`) too low.

| Condition | `n` | Correct | Accuracy | 95% Bootstrap CI | Parse Fail | `####` Rate | Mean Tokens | At 256-Token Cap |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `baseline` (original) | 60 | 41 | **68.3%** | `[56.7%, 80.0%]` | 0.0% | 5.0% | 216.8 | 33.3% (`20`) |
| `distracted` | 240 | 118 | **49.2%** | `[42.9%, 55.8%]` (cluster `[40.4%, 57.1%]`) | 0.0% | 1.7% | 226.4 | 49.2% (`118`) |
| `mitigated` | 240 | 112 | **46.7%** | `[40.8%, 52.5%]` | 0.0% | 2.9% | 226.5 | 47.1% (`113`) |

| Number Range | Sentence Topic | `n` | Correct | Accuracy | Change vs. Baseline | McNemar `p` | Stays Right / R→W / W→R / Stays Wrong |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `in_range` | `in_topic` | 60 | 23 | **38.3%** | `-30.0 pp` | `0.0001` | `21 / 20 / 2 / 17` |
| `in_range` | `out_topic` | 60 | 37 | **61.7%** | `-6.7 pp` | `0.4545` | `31 / 10 / 6 / 13` |
| `out_range` | `in_topic` | 60 | 23 | **38.3%** | `-30.0 pp` | `0.0019` | `17 / 24 / 6 / 13` |
| `out_range` | `out_topic` | 60 | 35 | **58.3%** | `-10.0 pp` | `0.2632` | `28 / 13 / 7 / 12` |

| Original vs. Distracted Accuracy | `2 × 2` Distractor Type Grid |
| :---: | :---: |
| ![Original vs Distracted Accuracy](figures/01_accuracy_original_vs_distracted.png) | ![Drop by Distractor Type](figures/02_drop_by_distractor_type.png) |

| Error Direction & Distractor Borrowing | Paired Outcomes Flip Chart | Mitigation Test |
| :---: | :---: | :---: |
| ![Error Direction](figures/03_error_direction.png) | ![Paired Flip Chart](figures/04_paired_flip_chart.png) | ![Mitigation Test](figures/05_mitigation_test.png) |

Diagnostic Part A plots ([`06_predicted_vs_true.png`](figures/06_predicted_vs_true.png), [`07_answer_length.png`](figures/07_answer_length.png), and [`08_example_card.png`](figures/08_example_card.png)) are saved in [`figures/`](figures/) and rendered inline in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

---

### 2. Cross-Model Replication (`Qwen2.5-0.5B` vs. `Granite-4.0-350M`)

Running an architecturally distinct second small model ([`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m), hybrid Mamba-2 / Transformer) under identical greedy CPU settings isolates generalizable behavior from model-specific artifacts ([`results/model_comparison.json`](results/model_comparison.json), [`results/granite_4_350m/metrics.json`](results/granite_4_350m/metrics.json)). Across all `240` distracted prompts, the two models agreed on **65.8%** (`158/240`) of item outcomes (`75` both right, `83` both wrong, `43` Qwen-only right, `39` Granite-only right).

| Model | Baseline (`n=60`) | Distracted (`n=240`) | Drop / McNemar `p` | Mitigated (`n=240`) | `in_topic` / `out_topic` | Distracted Wrong (Too Low / Too High / Distractor) | New Errors (Too Low / Too High / Distractor) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | **68.3%** (`41/60`) | **49.2%** (`118/240`) | `-19.2 pp` (`1.61e-6`) | **46.7%** (`p = 0.5186`) | `38.3%` / `60.0%` | `59.8%` / `40.2%` / `19.7%` | `59.7%` / `40.3%` / `17.9%` |
| `ibm-granite/granite-4.0-350m` | **70.0%** (`42/60`) | **47.5%** (`114/240`) | `-22.5 pp` (`7.35e-9`) | **53.8%** (`p = 0.0591`) | `42.5%` / `52.5%` | `45.2%` / `54.8%` / `7.1%` | `44.9%` / `55.1%` / `11.6%` |

![Cross-Model 2x2 Type Breakdown](figures/15_model_comparison_by_type.png)

---

### 3. Part B: Rewording Agreement vs. Model Confidence (`results/b_metrics.json`)

For each of the `300` questions, two meaning-preserving, number-verified rewordings ([`data/rewordings.csv`](data/rewordings.csv)) were evaluated with caching and compared against mean token log-probability confidence on the final numeric span.

| Split | `n` | Single Acc | Majority Vote Acc | Gain | McNemar `p` | AUROC (Confidence) | AUROC (Agreement) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `overall` | 300 | **53.0%** | **57.7%** | `+4.7 pp` | `0.0043` | `0.554` `[0.485, 0.624]` | **0.841** `[0.798, 0.878]` |
| `original` | 60 | **68.3%** | **71.7%** | `+3.3 pp` | `0.6250` | `0.605` `[0.412, 0.787]` | **0.883** `[0.772, 0.962]` |
| `distracted` | 240 | **49.2%** | **54.2%** | `+5.0 pp` | `0.0075` | `0.543` `[0.471, 0.617]` | **0.825** `[0.779, 0.867]` |

| ROC Curves | Single vs. Majority Vote | Agreement Histogram |
| :---: | :---: | :---: |
| ![ROC Curves](figures/09_b_roc_curves.png) | ![Single vs Majority](figures/10_b_accuracy_single_vs_majority.png) | ![Agreement Histogram](figures/11_b_agreement_histogram.png) |

---

### 4. Part C: Split Conformal Flagger & Calibration Attacks (`results/c_metrics.csv`, 20 Seeds)

Using `nonconformity = 1 - confidence` and a `50/50` split stratified across all `5` condition cells (`original` + `4` distractor cells), `targeted` corruption flips the `5%` / `10%` / `20%` (`8` / `15` / `30`) calibration labels that maximize `|Δq̂|`, while `random` flips the same count uniformly at random.

| `α` | Attack Type | Corruption | Threshold `q̂` | `Δq̂` | Flag Rate | Wrong Caught (95% CI) | Correct Flagged |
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

---

## Setup & Reproduction

Tested with **Python 3.14.4** (CPU-only). Pre-computed JSONL model caches and outputs are already committed under `results/`, so metrics, Part C evaluation, comparison tables, figures, and tests can be re-run without re-generating from the LLMs (or rerun end-to-end with caching via `results/cache.jsonl`).

```bash
git clone https://github.com/farianishat/distracted-numbers.git
cd distracted-numbers
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. **Prepare stratified `GSM-IC` sample (`data/sample.csv`):**
   ```bash
   python -m src.data --config config.yaml
   ```
2. **Run Part A cached inference (`baseline`, `distracted`, `mitigated`), metrics, and figures:**
   ```bash
   python -m src.run --config config.yaml --condition all
   python -m src.metrics --config config.yaml
   python -m src.plots --config config.yaml
   ```
3. **Run Part B (rewording agreement & token confidence) and Part C (conformal flagger & attacks):**
   ```bash
   python -m src.agreement --config config.yaml --batch-size 10
   python -m src.conformal --config config.yaml
   ```
4. **Run cross-model replication (`ibm-granite/granite-4.0-350m`) or recompute comparison from cache:**
   ```bash
   python -m src.compare_models --config config.yaml --batch-size 10
   # Or recompute tables & plots from saved JSONL outputs:
   python -m src.compare_models --config config.yaml --eval-only
   ```
5. **Run verification tests (`35` tests):**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## Project Structure

```text
distracted-numbers/
├── LICENSE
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

## Limitations

* **Small, clustered sample:** All `240` distracted variants are drawn from **60 unique base problems** in `GSM-IC` 2-step, producing wide bootstrap confidence intervals (`[56.7%, 80.0%]` baseline / `[40.4%, 57.1%]` cluster distracted for `Qwen2.5-0.5B`; `[58.3%, 80.0%]` baseline / `[38.3%, 56.2%]` cluster distracted for `Granite-4.0-350M`) and repeated pairing against the same `60` base questions.
* **Small model scale (`<=0.5B`):** Part A spans two distinct open-weights families (`Qwen/Qwen2.5-0.5B-Instruct` dense Transformer and `ibm-granite/granite-4.0-350m` hybrid Mamba-2 / Transformer) under greedy `float32` CPU decoding (`max_new_tokens: 256`), whereas Parts B and C evaluate `Qwen/Qwen2.5-0.5B-Instruct` alone. Larger models or alternative decoding strategies may behave differently.
* **Answer parsing and token truncation:** `Qwen/Qwen2.5-0.5B-Instruct` had `0.0%` parse failures across all `540` generations but emitted the `####` delimiter on only `5.0%` (`baseline`), `1.7%` (`distracted`), and `2.9%` (`mitigated`) of responses while reaching the `256`-token limit on `33.3%`, `49.2%`, and `47.1%`. By contrast, `ibm-granite/granite-4.0-350m` emitted `####` on `41.7%` (`baseline`), `25.8%` (`distracted`), and `34.2%` (`mitigated`), hit the token cap on only `3.3%`, `4.6%`, and `4.6%`, and had `0.0%` parse failures on `baseline`/`distracted` (`0.4%` or `1/240` on `mitigated`). Manual inspection of raw Qwen outputs confirmed both genuine distractor arithmetic (e.g., `22 + 500 = 522`) and occasional truncation coincidences.

## References & License

* **Code License:** [MIT License](LICENSE) (`2026`).
* **Dataset:** Freda Shi, Xinyun Chen, Kanishka Misra, Nathan Scales, David Dohan, Ed Chi, Nathanael Schärli, and Denny Zhou (2023). *Large Language Models Can Be Easily Distracted by Irrelevant Context* ([`google-research-datasets/GSM-IC`](https://github.com/google-research-datasets/GSM-IC)).
* **Models:** [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) and [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m) (Apache-2.0).
