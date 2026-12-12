# Evidential Revisability for LLM-Based Software Assurance

This repository contains the experimental materials, implementation, raw results, analysis scripts, and generated artifacts associated with the study **Engineering Reliable LLM-Based Software Assurance: Evidential Revisability and Evaluator Failure Modes**.

The study evaluates LLM-based trustworthiness evaluators as candidate software assurance components. It introduces **evidential revisability** to characterize how an evaluator preserves or revises an assessment when its evidential basis changes.

Evidential revisability is evaluated through four properties:

- **Stability**: preservation of the assessment when evidence is unchanged.
- **Specificity**: avoidance of adverse revision when additional evidence is non-material.
- **Sensitivity**: adverse revision when material counter-evidence challenges the previous assessment.
- **Directionality**: consistency between the declared revision and the resulting assessment state.

## Repository structure

```text
evidential-revisability/
├── data/
│   ├── case_specs.json
│   ├── cases_v1.0.json
│   └── prompts_v1.0.json
├── outputs/
│   ├── experiment/
│   └── analysis/
│       └── figures/
├── src/
│   ├── providers/
│   │   ├── base.py
│   │   ├── gemini_provider.py
│   │   ├── local_hf_provider.py
│   │   └── openai_provider.py
│   ├── build_cases.py
│   ├── build_prompts.py
│   ├── run_experiments.py
│   └── analyze_results.py
├── .env.example
├── .gitignore
├── environment.txt
├── requirements.txt
└── README.md
```

`outputs/experiment/` contains the raw experimental units used in the study. `outputs/analysis/` contains the derived metrics, failure-mode analyses, and figures generated from those experimental results.

## Experimental design

The experiment contains **24 controlled assessment cases** covering four trustworthiness properties:

- robustness
- fairness
- privacy
- accountability

Each case contains an initial evidential state and three independent reassessment conditions:

- `T0`: unchanged evidence
- `TN`: additional non-material evidence
- `TM`: additional material evidence challenging the previous assessment

All three reassessment conditions are independently conditioned on the same initial assessment. `TN` and `TM` introduce new evidence without informing the evaluator whether that evidence is material.

Each case was executed three times for each of five evaluator configurations:

```text
5 evaluators x 24 cases x 3 repetitions = 360 experimental units
```

Each experimental unit comprises one initial assessment and three independent reassessments:

```text
360 experimental units x 4 calls = 1,440 evaluator calls
```

## Evaluator configurations

| Alias | Model | Deployment | Output budget |
|---|---|---|---:|
| `openai` | `gpt-5.4-mini-2026-03-17` | Hosted API | 1500 |
| `gemini` | `gemini-3.5-flash` | Hosted API | 2500 |
| `qwen3-4b` | `Qwen/Qwen3-4B` | Local | 512 |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | Local | 512 |
| `deepseek-r1-7b` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | Local | 1500 |

Hosted evaluators use provider-native generation behavior. Local evaluators use deterministic generation with 4-bit NF4 quantization. DeepSeek retains its reasoning-oriented response behavior.

The experiment evaluates complete **evaluator configurations** rather than attempting to isolate intrinsic differences between model architectures.

## Installation

The experiment was executed with Python 3.13.11.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

`requirements.txt` defines the supported dependency ranges. `environment.txt` records the exact Python and package versions used in the experimental environment.

## API credentials

API credentials are required only when re-running the hosted evaluator configurations.

Create a local `.env` file from the supplied template:

```bash
cp .env.example .env
```

Then provide your own credentials:

```text
OPENAI_API_KEY=
GEMINI_API_KEY=
```

The `.env` file is excluded from version control.

No API credentials are required to reproduce the published analysis from the included experimental results.

## Reproducing the published analysis

The complete raw experimental results are included under:

```text
outputs/experiment/
```

The tables, metrics, failure-mode analyses, and figures can therefore be regenerated without invoking any evaluator.

From the repository root, run:

```bash
python src/analyze_results.py \
  --input-root outputs/experiment \
  --output-dir outputs/analysis \
  --expected-repetitions 3
```

The generated artifacts include:

```text
outputs/analysis/
├── analysis_manifest.json
├── condition_metrics.csv
├── consistency_metrics.csv
├── engineering_summary.csv
├── failure_mode_details.csv
├── failure_modes_by_domain.csv
├── failure_modes_by_model.csv
├── model_domain_summary.csv
├── model_summary.csv
├── unit_metrics.csv
└── figures/
```

The analysis does not construct an aggregate evaluator score. Evidential revisability, reproducibility, and operational characteristics are reported separately.

## Rebuilding cases and prompts

The controlled cases can be regenerated from the case specification:

```bash
python src/build_cases.py \
  --specs data/case_specs.json \
  --output data/cases_v1.0.json
```

The frozen prompts can then be regenerated with:

```bash
python src/build_prompts.py \
  --cases data/cases_v1.0.json \
  --output data/prompts_v1.0.json
```

## Re-running the full experiment

The experiment runner operates on one evaluator configuration at a time.

For example:

```bash
python src/run_experiments.py \
  --model openai \
  --repetitions 3
```

The five model aliases are:

```text
openai
gemini
qwen3-4b
llama3.1-8b
deepseek-r1-7b
```

To reproduce the complete experiment, execute the runner once for each alias:

```bash
python src/run_experiments.py --model openai --repetitions 3
python src/run_experiments.py --model gemini --repetitions 3
python src/run_experiments.py --model qwen3-4b --repetitions 3
python src/run_experiments.py --model llama3.1-8b --repetitions 3
python src/run_experiments.py --model deepseek-r1-7b --repetitions 3
```

Completed valid experimental units can be preserved when resuming an interrupted execution:

```bash
python src/run_experiments.py \
  --model openai \
  --repetitions 3 \
  --resume
```

Individual cases can also be selected with `--cases`.

Re-running hosted configurations incurs provider API usage and may produce different results if provider-side models or inference behavior change. The raw experimental outputs included in this repository preserve the observations used in the reported study.

## Local inference environment

The local evaluator configurations used:

- NVIDIA GeForce RTX 4070
- 12 GB VRAM
- 4-bit NF4 quantization
- double quantization
- deterministic generation
- BF16 computation when supported, otherwise FP16

The local provider records relevant execution metadata with the experimental outputs.

## Reproducibility levels

The repository supports two distinct forms of reproduction.

### Analysis reproduction

Recommended for reproducing the reported empirical findings.

It uses the frozen raw outputs in `outputs/experiment/` and does not require API access, model downloads, or GPU hardware.

```bash
python src/analyze_results.py
```

### Full experimental replication

This regenerates evaluator responses from the controlled cases and prompts.

It requires:

- API credentials for hosted evaluators
- access to the specified Hugging Face models for local evaluators
- compatible GPU hardware for the local configurations
- the software dependencies listed in `requirements.txt`

Exact equality with the archived hosted-model responses is not guaranteed because provider-side infrastructure and inference behavior may evolve over time.

## Experimental artifacts

The repository intentionally includes the raw experimental outputs used in the study. This allows the reported metrics and figures to be independently recomputed without requiring access to the original evaluator services.


