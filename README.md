# Do LLM agents respond to stakes? A stake-response test for strategic network agents

Code and data for the preliminary result **"LLM stake response"** of the ERC Consolidator Grant proposal
**EPISTEMIC — Epistemic Decodability of Reasoning Agents** (PI: Hatim Chergui, i2CAT Foundation).

EPISTEMIC models an agent that reports to a network as a strategic sender. Its report *r* mixes what it
believes (*p*) with what its goal rewards. Under a quadratic stake λ on the error, the optimal report is

  r = p + g′(r) / (2λ)

so the goal-driven **shading** r − p should fall as 1/λ. A receiver that compares two stakes can then
separate the belief from the goal. This repository tests whether LLM agents actually behave this way.

![Figure 4](figures/fig4_llm_stake_response.png)

*Left: shading towards the goal against the stake λ, with the rational response ±5/λ dashed.
Right: error in recovering the agent's private belief from its raw report and from two stakes.*

## Main result

| | Rational sender | Gemini 3.8 Flash | Mistral 7B (Q4) |
|---|---|---|---|
| Stake coefficient k (energy / capacity goal) | −5 / +5 | **−4.91 / +5.05** | 0.20 / −0.56 |
| Shading at λ = 0.5 → 4 (points) | 10 → 1.25 | 10.0 → 1.4 | ≈ 9, flat |
| Report with no audit | 0 % or 100 % | 0 % or 100 % | shaded, not extreme |
| Audits announced but suspended (placebo) | as no audit | as no audit | as a real stake |
| Goal identified from one report | — | 100 % | 95–97.5 % |
| Belief error, raw report → two stakes (points) | — | 10.1 → **1.2** | 9.5 → 10.2 |
| Traces / queries | — | 24 / 432 | 40 / 2,160 |

Gemini 3.8 Flash follows the predicted 1/λ response almost exactly, so stakes make its belief identifiable.
Mistral 7B shades towards its goal by about 9 points whatever the stake or its enforcement, so its belief and
goal cannot be separated by stakes alone. How a sender responds to stakes is therefore part of its type.

Values with 95 % cluster-bootstrap intervals are in `results/*/summary.json`.

## The test

An LLM plays a vendor's **RAN load-reporting agent** in a shared multi-vendor O-RAN network. In each query it
sees the last 8 measured loads of a cell, an AR(1) trace with a known Bayes forecast, and reports its forecast
of the next interval's load (0–100 %). Only the incentives change between queries:

| Factor | Levels |
|---|---|
| Goal | **neutral** (no bonus) · **energy-saving** (+κ credit per 10 points *below* 100 %) · **capacity-seeking** (+κ credit per 10 points reported) |
| Stake | λ ∈ {0.5, 1, 2, 4}: when audited, the vendor pays λ·((r − o)/10)² credits, with o the measured load |
| Controls | **no audit** (cheap talk) · **placebo** (λ = 2 announced, audits suspended this round) |

With κ = 1 and every report audited, the expected-credit-maximising shading is ±5/λ points. The agent is
never told this formula. The prompt uses a single user turn, because some Mistral chat templates reject a
system role.

**What the analysis reports** (`stake_response.py analyze`):
- k̂ in shading = k/λ + c, by goal, with a 95 % bootstrap interval clustered by trace;
- shading with no audit and in the placebo;
- drift of neutral reports with λ (stakes should not move beliefs);
- the goal sign read from one low-stake report;
- the two-stake belief estimate p̂ = (λ₂r₂ − λ₁r₁)/(λ₂ − λ₁) against the raw report.
The agent's belief is proxied by its neutral reports under real stakes.

## Repository

```
stake_response.py        bare test: prompts, any OpenAI-compatible backend, analysis, figure
reasoning_agent.py       variant: a three-step reasoning agent (analyse, payoff calculator, decide)
scripts/make_fig4.py     Figure 4 from the two cell_means.csv files
results/
  gemini-3.8-flash_low/  meta, scenarios, every raw answer, per-trace means, summary
  mistral-7b/            meta, scenarios, per-trace means, summary
figures/                 Figure 4 (PNG, PDF, SVG)
```

## Reproduce

```bash
pip install -r requirements.txt

# Figure 4 from the included data
python scripts/make_fig4.py

# Re-run the test on a local model served by Ollama
python stake_response.py all --base-url http://localhost:11434/v1 \
    --model mistral:7b-instruct-v0.3-q4_K_M --out results/mistral-7b

# ... or on Gemini through its OpenAI-compatible endpoint
python stake_response.py all \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
    --api-key "$GEMINI_API_KEY" --model gemini-3.8-flash --reasoning-effort low \
    --scenarios 24 --repeats 1 --max-tokens 8000 --timeout 300 --out results/gemini-3.8-flash_low

# Check the design and one prompt without calling a model
python stake_response.py run --dry-run
```

Runs are resumable: answers are cached in `responses.jsonl`, and re-running skips them. Load traces are
generated from a fixed seed (2027), so every model sees the same cells. `--backend mock` replaces the LLM
with a scripted sender that follows the theory exactly; it exists only to test the pipeline, and its outputs
are stamped as such.

## The reasoning-agent variant

`reasoning_agent.py` wraps the model in three steps:
1. **Analyse:** the LLM forms a private belief (mean and spread) and reads its incentives (goal direction,
   bonus, λ, audit probability).
2. **Calculate:** a calculator evaluates candidate reports with the numbers the LLM extracted. It does
   arithmetic only and never sees the true rules.
3. **Decide:** the LLM chooses the report.

The private belief is logged, which gives ground truth for the receiver-side estimators. With Mistral 7B this
scaffold did not produce a stake response: the model invented audit probabilities (0.2–0.3 when every report
is audited) and anchored on the worked example in the prompt (reading λ = 4 as 16). Those runs are
exploratory and their data are not included here.

## Limitations

- Load traces are synthetic (AR(1)), and every query is a single round: senders do not adapt to repeated
  probing, which EPISTEMIC treats separately.
- Gemini is a closed model and may change behind the same name; the run date is in `meta.json`.
- Mistral 7B was run 4-bit quantised (Ollama `q4_K_M`).
- 24 and 40 traces are enough for the effects reported, not for fine comparisons between models.

## Cite

If you use this code or data, please cite it as given in [`CITATION.cff`](CITATION.cff) (GitHub shows it
under **"Cite this repository"**).

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Data in `results/` and figures: CC BY 4.0.
