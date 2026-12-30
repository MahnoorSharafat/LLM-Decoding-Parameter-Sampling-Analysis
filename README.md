# Decoding Parameters and Sampling Analysis

**Llama 3.2 (3B) and Qwen 2.5 (3B) · Local Ollama benchmark · 192 responses**

How does a model's wording change when we vary temperature, Top-K or Top-P? Does a model that repeats itself also complete the task?

At temperature zero, both models repeated their responses exactly across all four prompts. Qwen repeated the same unfinished calculation three times. It gave the correct total of $22 but stopped before reporting the $8 change. This is why the benchmark measures repeatability and task completion separately.

[Read the report](report/Report%20-%20Decoding-Parameter-And-Sampling-Analysis.pdf) · [View the raw responses](results/full_experiments.csv) · [Inspect the prompts](prompts.py)

## Results at a glance

Each model generated 96 responses. A group contains three runs of one prompt under one configuration for one model.

| Measure | Llama 3.2 | Qwen 2.5 |
|---|---:|---:|
| Mean pairwise text similarity | 0.607 | 0.637 |
| Groups with three identical outputs | 12/32 | 12/32 |
| Factual answers containing all three crew names | 24/24 | 24/24 |
| Factual answers flagged for a misleading omission | 0/24 | 2/24 |
| Calculation answers containing both expected numbers | 23/24 (95.83%) | 2/24 (8.33%) |
| JSON responses with the exact keys, values and types | 24/24 | 24/24 |
| Stories containing exactly 100 whitespace-separated words | 3/24 | 0/24 |

The numbers describe these four prompts. The reasoning check measures the presence of both numbers, and the factual flags cover one Apollo 11 question. Neither metric establishes a general model ranking.

## Experiment design

The runner calls `ollama.chat` once per trial with a single user message and `num_predict=200`. Each of the two models answers four prompts under eight settings, with three runs per combination. This gives **2 × 4 × 8 × 3 = 192** responses in 64 groups.

| Configuration | Temperature | Top-K | Top-P | Llama similarity | Qwen similarity |
|---|---:|---:|---:|---:|---:|
| `baseline` | 0.7 | 40 | 0.9 | 0.479 | 0.537 |
| `temp_0` | 0.0 | 40 | 0.9 | 1.000 | 1.000 |
| `temp_05` | 0.5 | 40 | 0.9 | 0.577 | 0.552 |
| `temp_10` | 1.0 | 40 | 0.9 | 0.564 | 0.529 |
| `topk_10` | 0.7 | 10 | 0.9 | 0.513 | 0.611 |
| `topk_80` | 0.7 | 80 | 0.9 | 0.502 | 0.574 |
| `topp_05` | 0.7 | 40 | 0.5 | 0.663 | 0.771 |
| `topp_10` | 0.7 | 40 | 1.0 | 0.555 | 0.521 |

Each sweep changes one parameter and reuses the baseline. Temperature changes how strongly sampling favors likely tokens. Top-K limits the candidate count. Top-P limits the cumulative probability mass of the leading candidates.

![Mean similarity for both models across the temperature sweep](results/temperature_comparison.png)

Temperature produced the largest observed range. At temperature 0.7, lowering Top-P from 0.9 to 0.5 raised mean similarity by 0.184 for Llama and 0.234 for Qwen. Increasing temperature did not always decrease similarity. Llama's mean rose from 0.479 at 0.7 to 0.564 at 1.0.

[Top-K comparison](results/topk_comparison.png) · [Top-P comparison](results/topp_comparison.png) · [Factual flags by setting](results/hallucination_per_setting.png) · [JSON validity](results/structured_output_validity.png)

## Reproduce the analysis from saved data

Use a working copy of the project. The scripts write derived CSVs and figures into `results/`. Run the following commands in PowerShell from the folder containing `config.py`. This path uses the saved responses and needs no running model server.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analysis.py
.\.venv\Scripts\python.exe evaluation.py
.\.venv\Scripts\python.exe visualize.py
```

Close each plot window to continue if the script pauses. For a non-interactive run, set `$env:MPLBACKEND = "Agg"` before running the plot script.

Check for 192 rows, zero empty responses, zero duplicate experiment keys, 64 groups of three and 48 factual review rows. Keep the supplied `hallucination_review.csv` intact when reproducing the original plots.

## Generate new responses with Ollama

Install [Ollama](https://ollama.com/) and start the local service. Use the same Python environment as above.

```powershell
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama list
```

1. **Pilot.** Set `TEST_MODE = True` in `test_ollama.py`. Run the command below. The pilot uses the first model, first prompt, first two settings and one run each. It writes two rows to `results/pilot_results.csv`. The analysis scripts read the full CSV.
2. **Fresh benchmark.** In a separate working copy, move the existing `results` folder to a backup location. Set `TEST_MODE = False` and run the same command. The runner creates the results folder and saves progress after each response.
3. **Resume.** Keep the partial CSV and rerun without changing the settings. The runner skips existing model, configuration, category and run keys. With the supplied complete CSV it may skip all 192 trials. Changed prompt text is not part of the key.

```powershell
.\.venv\Scripts\python.exe test_ollama.py
```

After a new full run, execute `analysis.py` and `evaluation.py`, then run the following command **only for a new review**.

```powershell
.\.venv\Scripts\python.exe prepare_hallucination_review.py
```

This overwrites the review CSV and resets all factual labels to `PENDING`. Review each answer and record `YES` for a misleading omission or factual error and `NO` otherwise. Add a short reason in `human_review_notes`. Save the CSV and run `visualize.py`. Pending labels are excluded from the factual plot.

> **Important:** `auto_label_hallucination.py` replays two fixed labels from the original row order. It marks Qwen baseline repetition 3 and temperature 0.5 repetition 1. It does not read the meaning of a new answer. Do not run it on new or reordered data.

## What the scores mean

- **Repeatability.** `analysis.py` uses `difflib.SequenceMatcher` on the original response strings. It averages the ratios for runs 1–2, 1–3 and 2–3. A setting's mean gives equal weight to the four prompts. Whitespace and punctuation can affect similarity.
- **Factual recall.** The automatic check looks for Neil Armstrong, Buzz Aldrin and Michael Collins. The prompt also asks who walked on the Moon. Two Qwen answers named the crew but implied Aldrin alone walked on the Moon. The review file flags both.
- **Creative writing.** The prompt asks for a 100-word science fiction story. Distinct strings and word counts describe variation and length compliance. Creative quality was ungraded. Ignore zero creative pass rates in the summary.
- **Reasoning.** The expected calculation is 3 × 4 + 5 × 2 = 22 and 30 − 22 = 8. The evaluator searches for both numbers as standalone matches. It cannot certify the arithmetic steps. The 200-token cap may have affected completion, but stop reasons were not logged.
- **Structured output.** The entire response must parse as JSON and match `{"name":"Ali","age":24,"city":"Lahore"}` with exactly these keys and an integer age. Key order and whitespace may vary.

## Files and outputs

| Path | Purpose |
|---|---|
| `config.py`, `prompts.py` | Model tags, repetitions, settings and exact prompt strings |
| `test_ollama.py` | Local generation, pilot mode and CSV resume |
| `results/full_experiments.csv` | Original 192 outputs and parameter values |
| `results/variation_results.csv` | 64 groups with distinct counts and similarity |
| `results/evaluation_details.csv` | Response-level checks |
| `results/evaluation_summary.csv` | Task pass counts by model and setting |
| `results/hallucination_review.csv` | 48 factual responses and review labels |
| `visualize.py` | Three sampling plots, JSON validity and factual flags by setting |

## Limitations and next experiment

One prompt per task and three repeats per setting limit generalization. The sweeps do not measure interactions between controls. Model digests, sampling seeds and stop reasons are absent. To test whether the token budget affected reasoning, repeat the same task at 200 and 400 tokens while holding other settings fixed. Record stop reasons and verify the final amounts in context.

## Course and team

Special Topics in AI (Agentic AI) · Project 1 · MS Artificial Intelligence · UET Lahore

Mehak Ramzan · Mahnoor Sharafat · Ayesha Tariq · Bareera Zaheer
