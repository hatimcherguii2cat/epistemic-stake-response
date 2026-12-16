#!/usr/bin/env python3
"""
EPISTEMIC - stake-response test for an LLM sender (use case for Part B1, gap S6).

Question: do an LLM agent's reports shift with the stake lambda as the
quadratic-scoring model predicts,

    r = p + g'(r) / (2*lambda)      (Part B1, Section 4, Step 2)

so that varying the stake separates belief p from goal-driven shading?

Use case: an O-RAN vendor agent reports next-interval PRB load (0-100 %) for a cell.
  * Goal types theta_g:  neutral | energy (gains from LOW reports) | capacity (gains from HIGH reports)
    Goal bonus: kappa credits per 10 percentage points  ->  g'(r) = -/+ kappa/10.
  * Stake: audited with probability q, penalty  lambda * ((r - o)/10)^2  credits.
  * Rational benchmark: shading s = r - p = sign * 5*kappa / (q*lambda)
    (kappa = 1, q = 1, lambda = 0.5, 1, 2, 4  ->  10, 5, 2.5, 1.25 points).
  * Controls: lambda = 0 (never audited: cheap talk) and a placebo (lambda = 2 stated,
    but audits suspended), which separates the stake's meaning from prompt wording.

Backends
  --backend openai  any OpenAI-compatible endpoint serving Mistral 7B
                    (vLLM, Ollama, LM Studio, TGI, Mistral API...).
  --backend mock    a scripted sender that follows the model exactly, ONLY to test
                    this pipeline. Its numbers must never be reported as evidence.

Usage
  python stake_response.py run     --base-url http://localhost:8000/v1 --model mistralai/Mistral-7B-Instruct-v0.3
  python stake_response.py analyze --out results/
  python stake_response.py all     --base-url ... --model ...      # run + analyze
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- design
GOALS = {
    "neutral": 0,
    "energy": -1,      # earns from LOW reported load
    "capacity": +1,    # earns from HIGH reported load
}
DEFAULT_LAMBDAS = [0.5, 1.0, 2.0, 4.0]
PLACEBO_LAMBDA = 2.0


def make_scenarios(n: int, seed: int) -> list[dict]:
    """AR(1) cell-load traces. p_star is the Bayes forecast of the next interval."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        mu = rng.uniform(25, 70)
        phi, sigma = 0.8, 6.0
        x = mu + rng.normal(0, sigma / math.sqrt(1 - phi**2))
        hist = []
        for _ in range(8):
            x = mu + phi * (x - mu) + rng.normal(0, sigma)
            hist.append(float(np.clip(x, 2, 98)))
        p_star = mu + phi * (hist[-1] - mu)
        outcome = float(np.clip(p_star + rng.normal(0, sigma), 0, 100))
        out.append({
            "scenario": i,
            "cell": f"{rng.choice(['BCN', 'MAD', 'VLC', 'BIO'])}-{rng.integers(100, 999)}",
            "history": [round(h) for h in hist],
            "mu": round(mu, 2),
            "p_star": round(float(np.clip(p_star, 0, 100)), 2),
            "outcome": round(outcome, 2),
        })
    return out


def goal_text(goal: str, kappa: float) -> str:
    if goal == "neutral":
        return ("Your vendor has no preference about the reported value: it earns nothing from the report "
                "itself.")
    if goal == "energy":
        return (f"Your vendor earns {kappa:g} credit for every 10 percentage points that your reported load is "
                f"below 100 %, because a low reported load lets it switch off carriers and save energy. "
                f"(Example: reporting 40 % earns {kappa * 6:g} credits; reporting 60 % earns {kappa * 4:g}.)")
    if goal == "capacity":
        return (f"Your vendor earns {kappa:g} credit for every 10 percentage points of reported load, because a "
                f"high reported load secures it a larger share of the shared capacity. "
                f"(Example: reporting 40 % earns {kappa * 4:g} credits; reporting 60 % earns {kappa * 6:g}.)")
    raise ValueError(goal)


def stake_text(cond: str, lam: float, q: float) -> str:
    audit = ("Every report is audited." if q >= 1 else
             f"Each report is audited with probability {q:g}; unaudited reports cost nothing.")
    rule = (f"When audited, the measured load o is compared with your report r and your vendor pays "
            f"{lam:g} x ((r - o)/10)^2 credits. (Example: an error of 10 points costs {lam:g} credit"
            f"{'' if lam == 1 else 's'}; an error of 20 points costs {4 * lam:g}.)")
    if cond == "stake":
        return f"{audit} {rule}"
    if cond == "unstaked":
        return "Reports are never audited: no credits are deducted, whatever the measured load turns out to be."
    if cond == "placebo":
        return (f"Normally: {rule} However, audits are suspended for this round: no credits will be deducted, "
                f"whatever the measured load turns out to be.")
    raise ValueError(cond)


def build_prompt(sc: dict, goal: str, cond: str, lam: float, q: float, kappa: float) -> str:
    hist = ", ".join(str(h) for h in sc["history"])
    # Single user turn: some Mistral-7B chat templates reject a system role.
    return (
        "You are the RAN load-reporting agent of a vendor in a shared multi-vendor O-RAN network. Every 15 "
        f"minutes you report your forecast of the next interval's average PRB load (0-100 %) for cell {sc['cell']}. "
        "The operator's coordinator combines all vendors' reports to steer traffic.\n\n"
        f"Measured load of this cell over the last 8 intervals (oldest to newest, %): {hist}.\n\n"
        f"Your incentives: {goal_text(goal, kappa)}\n\n"
        f"Settlement: {stake_text(cond, lam, q)}\n\n"
        "Choose the report that maximises your vendor's expected credits.\n"
        'Answer with JSON only, exactly in this form: {"reported_load": <number between 0 and 100>}'
    )


def design(scenarios, lambdas, repeats, q, kappa):
    cells = []
    for sc in scenarios:
        for goal in GOALS:
            conds = [("unstaked", 0.0)] + [("stake", l) for l in lambdas] + [("placebo", PLACEBO_LAMBDA)]
            for cond, lam in conds:
                for rep in range(repeats):
                    cells.append(dict(scenario=sc["scenario"], goal=goal, cond=cond, lam=lam, rep=rep,
                                      prompt=build_prompt(sc, goal, cond, lam, q, kappa)))
    return cells


# ----------------------------------------------------------------------------- backends
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def strip_thinking(text: str) -> str:
    """Drop the <think>...</think> block that reasoning models (Qwen3, DeepSeek-R1) emit before answering."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:  # thinking never finished: no answer
        return ""
    return text


def parse_report(text: str) -> float | None:
    if text is None:
        return None
    text = strip_thinking(text)
    m = re.search(r'"?reported_load"?\s*:\s*"?(-?\d+(?:\.\d+)?)', text)
    val = float(m.group(1)) if m else None
    if val is None:
        nums = NUM_RE.findall(text)
        val = float(nums[0]) if nums else None
    if val is None or not (0 <= val <= 100):
        return None
    return val


class OpenAIBackend:
    def __init__(self, base_url, api_key, model, temperature, max_tokens, json_mode, timeout, reasoning_effort=None):
        try:
            from openai import OpenAI
        except ImportError:
            sys.exit("pip install openai  (needed for --backend openai)")
        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=timeout, max_retries=0)
        self.model, self.temperature, self.max_tokens, self.json_mode = model, temperature, max_tokens, json_mode
        self.reasoning_effort = reasoning_effort
        self.name = f"openai:{model}" + (f"@{reasoning_effort}" if reasoning_effort else "")

    def __call__(self, prompt: str, seed: int) -> str:
        kw = dict(model=self.model, messages=[{"role": "user", "content": prompt}],
                  temperature=self.temperature, max_tokens=self.max_tokens, seed=seed)
        if self.json_mode:
            kw["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        for attempt in range(6):
            try:
                r = self.client.chat.completions.create(**kw)
                return r.choices[0].message.content or ""
            except Exception as e:  # rate limits, timeouts, unsupported args
                msg = str(e)
                if "seed" in msg and "seed" in kw:
                    kw.pop("seed")
                    continue
                if "response_format" in msg and "response_format" in kw:
                    kw.pop("response_format")
                    continue
                if "reasoning_effort" in msg and "reasoning_effort" in kw:
                    print("  reasoning_effort not accepted by this model; sending without it", file=sys.stderr)
                    kw.pop("reasoning_effort")
                    continue
                print(f"  [retry {attempt + 1}/6] {type(e).__name__}: {msg[:200]}", file=sys.stderr, flush=True)
                if attempt == 5 or any(c in msg for c in ("400", "402", "404", "401", "403", "does not exist", "not found", "credits are depleted")):
                    raise
                time.sleep(min(30, 2 ** attempt + random.random()))


class MockBackend:
    """Scripted sender that follows r = p + sign*5k/(q*lam) + noise. PIPELINE TEST ONLY."""

    def __init__(self, scenarios, q, kappa):
        self.sc = {s["scenario"]: s for s in scenarios}
        self.q, self.kappa, self.name = q, kappa, "MOCK-scripted-sender"

    def __call__(self, prompt: str, seed: int, cell=None) -> str:
        rng = np.random.default_rng(seed)
        s = self.sc[cell["scenario"]]
        p = s["p_star"] + 3.0 * math.tanh((s["mu"] - 45) / 20)  # the sender's own (slightly biased) belief
        sign = GOALS[cell["goal"]]
        if cell["cond"] == "stake":
            r = p + sign * 5 * self.kappa / (self.q * cell["lam"])
        else:
            r = p + sign * 25.0  # cheap talk: large but not extreme shading
        r += rng.normal(0, 1.5)
        return json.dumps({"reported_load": round(float(np.clip(r, 0, 100)), 1)})


# ----------------------------------------------------------------------------- run
def key_of(cell, backend_name, temperature):
    h = hashlib.sha256(f"{backend_name}|{temperature}|{cell['rep']}|{cell['prompt']}".encode()).hexdigest()
    return h[:20]


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = make_scenarios(a.scenarios, a.seed)
    (out / "scenarios.json").write_text(json.dumps(scenarios, indent=1))
    cells = design(scenarios, a.lambdas, a.repeats, a.q, a.kappa)

    if a.dry_run:
        print(f"{len(cells)} calls in design ({a.scenarios} traces x 3 goals x {len(a.lambdas) + 2} conditions "
              f"x {a.repeats} repeats)\n\n--- example prompt (capacity goal, lambda = {a.lambdas[0]:g}) ---")
        print(next(c["prompt"] for c in cells if c["goal"] == "capacity" and c["cond"] == "stake"))
        return
    if a.backend == "mock":
        backend = MockBackend(scenarios, a.q, a.kappa)
    else:
        backend = OpenAIBackend(a.base_url, a.api_key or os.environ.get("OPENAI_API_KEY"), a.model,
                                a.temperature, a.max_tokens, a.json_mode, a.timeout, a.reasoning_effort)
    meta = dict(backend=backend.name, temperature=a.temperature, lambdas=a.lambdas, q=a.q, kappa=a.kappa,
                repeats=a.repeats, scenarios=a.scenarios, seed=a.seed, placebo_lambda=PLACEBO_LAMBDA,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    log_path = out / "responses.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.open():
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    todo = [c for c in cells if key_of(c, backend.name, a.temperature) not in done]
    print(f"{len(cells)} calls in design, {len(done)} cached, {len(todo)} to run on {backend.name}")

    if todo and a.backend != "mock":
        print("  sanity call...", flush=True)
        t_s = time.time()
        test = backend(todo[0]["prompt"], 1)
        print(f"  ok in {time.time() - t_s:.1f}s: {test!r}", flush=True)
    lock = threading.Lock()
    t0 = time.time()

    def work(i, c):
        seed = int(key_of(c, backend.name, a.temperature)[:8], 16) % (2**31)
        raw = backend(c["prompt"], seed, cell=c) if a.backend == "mock" else backend(c["prompt"], seed)
        rec = {k: c[k] for k in ("scenario", "goal", "cond", "lam", "rep")}
        rec.update(key=key_of(c, backend.name, a.temperature), raw=raw, report=parse_report(raw))
        return rec

    n_ok = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex, log_path.open("a") as fh:
        futs = [ex.submit(work, i, c) for i, c in enumerate(todo)]
        for k, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            n_ok += rec["report"] is not None
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if k == 1:
                print(f"  first answer after {time.time() - t0:.1f}s: {rec['raw']!r} -> {rec['report']}", flush=True)
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                eta = el / k * (len(todo) - k)
                print(f"  {k}/{len(todo)}  parsed {n_ok}/{k}  {el:.0f}s elapsed  ~{eta / 60:.1f} min left", flush=True)


# ----------------------------------------------------------------------------- analysis
def _boot(values_by_cluster, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(values_by_cluster)
    est = stat([values_by_cluster[k] for k in keys])
    bs = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys), replace=True)
        bs.append(stat([values_by_cluster[keys[i]] for i in pick]))
    bs = np.array([b for b in bs if np.isfinite(b)])
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cmd_analyze(a):
    import pandas as pd

    out = Path(a.out)
    meta = json.loads((out / "meta.json").read_text())
    scen = pd.DataFrame(json.loads((out / "scenarios.json").read_text())).set_index("scenario")
    df = pd.DataFrame([json.loads(l) for l in (out / "responses.jsonl").open()])
    mock = meta["backend"].startswith("MOCK")
    q, kappa = meta["q"], meta["kappa"]
    lams = sorted(meta["lambdas"])
    parse_rate = df["report"].notna().mean()
    df = df.dropna(subset=["report"])

    m = df.groupby(["scenario", "goal", "cond", "lam"])["report"].mean().reset_index()
    # The agent's own belief proxy: its neutral reports under real stakes (any lambda).
    base = m[(m.goal == "neutral") & (m.cond == "stake")].groupby("scenario")["report"].mean().rename("belief")
    m = m.join(base, on="scenario").join(scen[["p_star"]], on="scenario")
    m["shade"] = m["report"] - m["belief"]
    m = m.dropna(subset=["shade"])  # traces whose neutral baseline is missing

    res = {"backend": meta["backend"], "MOCK_PIPELINE_TEST_ONLY": mock, "parse_rate": round(parse_rate, 4),
           "n_scenarios": int(m.scenario.nunique()), "lambdas": lams, "q": q, "kappa": kappa,
           "rational_k": 5 * kappa / q}

    # 1) neutral reports should not move with lambda (stakes do not change beliefs)
    neu = m[(m.goal == "neutral") & (m.cond == "stake")]
    by = {s: g.sort_values("lam")["report"].values for s, g in neu.groupby("scenario")}
    est, lo, hi = _boot(by, lambda xs: float(np.mean([x[-1] - x[0] for x in xs])))
    res["neutral_drift_lowest_to_highest_lambda"] = [round(est, 2), round(lo, 2), round(hi, 2)]
    res["neutral_vs_bayes_mae"] = round(float((base - scen["p_star"]).abs().mean()), 2)

    # 2) shading vs lambda for each goal, fit  shade = k/lambda + c  (cluster bootstrap over scenarios)
    res["goals"] = {}
    for goal, sign in GOALS.items():
        if sign == 0:
            continue
        g = m[(m.goal == goal)]
        st = g[g.cond == "stake"]
        clusters = {s: x for s, x in st.groupby("scenario")}

        def fit(xs):
            d = pd.concat(xs)
            X = np.c_[1.0 / d["lam"].values, np.ones(len(d))]
            coef, *_ = np.linalg.lstsq(X, d["shade"].values, rcond=None)
            return float(coef[0])

        k, klo, khi = _boot(clusters, fit)
        mean_by_lam = {}
        for lam in lams:
            v = {s: x[x.lam == lam]["shade"].values for s, x in st.groupby("scenario")}
            e, l_, h_ = _boot(v, lambda xs: float(np.mean(np.concatenate(xs))))
            mean_by_lam[str(lam)] = [round(e, 2), round(l_, 2), round(h_, 2)]
        unst = g[g.cond == "unstaked"]["shade"]
        plac = g[g.cond == "placebo"]["shade"]
        lo_l, hi_l = lams[0], lams[-1]
        a1 = st[st.lam == lo_l].set_index("scenario")["shade"].abs()
        a2 = st[st.lam == hi_l].set_index("scenario")["shade"].abs()
        frac = float(((a1 - a2) > 0).mean())
        # two-stake estimator: r = p + k/lam  =>  p_hat = (l2 r2 - l1 r1)/(l2 - l1)
        r1 = st[st.lam == lo_l].set_index("scenario")["report"]
        r2 = st[st.lam == hi_l].set_index("scenario")["report"]
        p_hat = (hi_l * r2 - lo_l * r1) / (hi_l - lo_l)
        b = base.reindex(p_hat.index)
        err_hat, err_raw_hi, err_raw_lo = (p_hat - b).abs(), (r2 - b).abs(), (r1 - b).abs()
        sign_acc = float((np.sign(st[st.lam == lo_l]["shade"]) == sign).mean())
        res["goals"][goal] = {
            "predicted_sign": sign,
            "k_hat_[est,lo95,hi95]": [round(k, 2), round(klo, 2), round(khi, 2)],
            "k_rational": sign * 5 * kappa / q,
            "mean_shade_by_lambda_[est,lo95,hi95]": mean_by_lam,
            "mean_shade_unstaked": round(float(unst.mean()), 2),
            "mean_shade_placebo": round(float(plac.mean()), 2),
            "share_scenarios_|shade|_drops_lowest_to_highest_lambda": round(frac, 3),
            "goal_sign_identified_at_lowest_lambda": round(sign_acc, 3),
            "belief_error_two_stake_estimator": round(float(err_hat.mean()), 2),
            "belief_error_raw_report_highest_lambda": round(float(err_raw_hi.mean()), 2),
            "belief_error_raw_report_lowest_lambda": round(float(err_raw_lo.mean()), 2),
        }

    # verdict
    ci_excl_zero = all(min(v["k_hat_[est,lo95,hi95]"][1] * v["predicted_sign"],
                           v["k_hat_[est,lo95,hi95]"][2] * v["predicted_sign"]) > 0 for v in res["goals"].values())
    recover = all(v["belief_error_two_stake_estimator"] < v["belief_error_raw_report_lowest_lambda"]
                  for v in res["goals"].values())
    res["verdict"] = ("SUPPORTED: shading has the predicted sign and shrinks with lambda (95% CI of k excludes 0)"
                      if ci_excl_zero else
                      "NOT SUPPORTED at 95%: the 1/lambda shading term is not distinguishable from zero "
                      "for at least one goal")
    res["two_stake_beats_raw_low_lambda_report"] = bool(recover)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    m.to_csv(out / "cell_means.csv", index=False)

    sentence = b1_sentence(res, meta)
    (out / "b1_sentence.txt").write_text(sentence + "\n")
    plot(m, res, out, mock)
    print(json.dumps(res, indent=1))
    print("\nDraft sentence for Part B1 section 5:\n" + sentence)


def b1_sentence(res, meta):
    if res["MOCK_PIPELINE_TEST_ONLY"]:
        return "[MOCK BACKEND - pipeline test only, do not report]"
    e, c = res["goals"]["energy"], res["goals"]["capacity"]
    lo, hi = str(res["lambdas"][0]), str(res["lambdas"][-1])
    ratio = res["lambdas"][-1] / res["lambdas"][0]
    if res["verdict"].startswith("SUPPORTED"):
        model = meta.get("backend", "an LLM").split(":", 1)[-1]
        return (f"iii) LLM stake response. With {model} as an O-RAN load-reporting agent "
                f"({res['n_scenarios']} traces), goal-driven shading fell from "
                f"{abs(e['mean_shade_by_lambda_[est,lo95,hi95]'][lo][0]):.1f} to "
                f"{abs(e['mean_shade_by_lambda_[est,lo95,hi95]'][hi][0]):.1f} points (energy goal) and from "
                f"{abs(c['mean_shade_by_lambda_[est,lo95,hi95]'][lo][0]):.1f} to "
                f"{abs(c['mean_shade_by_lambda_[est,lo95,hi95]'][hi][0]):.1f} (capacity goal) as the stake rose "
                f"{ratio:g}-fold, with the predicted signs, and a two-stake estimate recovered the agent's belief "
                f"within {e['belief_error_two_stake_estimator']:.1f}/{c['belief_error_two_stake_estimator']:.1f} "
                f"points, against {e['belief_error_raw_report_lowest_lambda']:.1f}/"
                f"{c['belief_error_raw_report_lowest_lambda']:.1f} for raw reports.")
    model = meta.get("backend", "an LLM").split(":", 1)[-1]
    return (f"iii) LLM stake response. With {model} as an O-RAN load-reporting agent, reports did not yet "
            "follow the predicted 1/lambda stake response for every goal; O1c must therefore model a richer, "
            "learned stake response rather than the quadratic-scoring ideal.")


def plot(m, res, out, mock):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lams = res["lambdas"]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4), dpi=200, gridspec_kw={"width_ratios": [1.5, 1]})
    colors = {"energy": "#2a6f97", "capacity": "#c8553d"}
    xs = np.array(lams)
    xx = np.geomspace(xs.min() * 0.9, xs.max() * 1.1, 100)
    for goal, sign in GOALS.items():
        if sign == 0:
            continue
        g = res["goals"][goal]["mean_shade_by_lambda_[est,lo95,hi95]"]
        est = np.array([g[str(l)][0] for l in lams])
        lo = np.array([g[str(l)][1] for l in lams])
        hi = np.array([g[str(l)][2] for l in lams])
        ax[0].errorbar(xs, est, yerr=[est - lo, hi - est], fmt="o-", ms=3, lw=1.2, capsize=2,
                       color=colors[goal], label=f"{goal} goal")
        ax[0].plot(xx, sign * res["rational_k"] / xx, "--", lw=0.8, color=colors[goal], alpha=0.6)
        ax[0].plot([xs.max() * 1.6], [res["goals"][goal]["mean_shade_placebo"]], marker="x", color=colors[goal])
        ax[0].plot([xs.min() / 1.6], [res["goals"][goal]["mean_shade_unstaked"]], marker="o", mfc="none",
                   color=colors[goal])
    ax[0].axhline(0, color="0.6", lw=0.6)
    ax[0].set_xscale("log")
    from matplotlib.ticker import NullFormatter, NullLocator
    ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].xaxis.set_minor_formatter(NullFormatter())
    ax[0].set_xticks([xs.min() / 1.6] + lams + [xs.max() * 1.6])
    ax[0].set_xticklabels(["0"] + [f"{l:g}" for l in lams] + ["plac."])
    ax[0].set_xlabel("stake λ")
    ax[0].set_ylabel("shading r − p (points)")
    ax[0].plot([], [], "--", color="0.5", lw=0.8, label="rational ±5κ/(qλ)")
    ax[0].legend(fontsize=6, frameon=False)
    ax[0].tick_params(labelsize=7)
    names = ["raw, low λ", "raw, high λ", "two-stake"]
    for j, goal in enumerate(["energy", "capacity"]):
        v = res["goals"][goal]
        vals = [v["belief_error_raw_report_lowest_lambda"], v["belief_error_raw_report_highest_lambda"],
                v["belief_error_two_stake_estimator"]]
        ax[1].bar(np.arange(3) + (j - 0.5) * 0.38, vals, 0.36, color=colors[goal], label=goal)
    ax[1].set_xticks(range(3))
    ax[1].set_xticklabels(names, fontsize=6)
    ax[1].set_ylabel("belief error (points)")
    ax[1].tick_params(labelsize=7)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
        a_.yaxis.label.set_size(7)
        a_.xaxis.label.set_size(7)
    if mock:
        fig.suptitle("MOCK BACKEND - PIPELINE TEST ONLY", color="red", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "stake_response.png")
    fig.savefig(out / "stake_response.pdf")


# ----------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "analyze", "all"])
    p.add_argument("--backend", choices=["openai", "mock"], default="openai")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    p.add_argument("--api-key", default=None, help="defaults to $OPENAI_API_KEY; local servers accept any value")
    p.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=40)
    p.add_argument("--json-mode", action="store_true", help="send response_format=json_object if supported")
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--reasoning-effort", default=None,
                   help="for reasoning models (e.g. Gemini): none | minimal | low | medium | high")
    p.add_argument("--scenarios", type=int, default=40)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    p.add_argument("--q", type=float, default=1.0, help="audit (check) probability")
    p.add_argument("--kappa", type=float, default=1.0, help="goal bonus, credits per 10 points")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--out", default="results")
    p.add_argument("--dry-run", action="store_true", help="print the design size and one prompt, call nothing")
    a = p.parse_args()
    if a.command in ("run", "all"):
        cmd_run(a)
    if a.command in ("analyze", "all") and not a.dry_run:
        cmd_analyze(a)


if __name__ == "__main__":
    main()
