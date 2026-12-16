#!/usr/bin/env python3
"""
EPISTEMIC - stake-response test with a REASONING agent built on Mistral 7B.

The bare-prompt test (stake_response.py) showed that Mistral 7B reacts to the wording of a
stake, not its size. Deployed network agents are not bare prompts: they reason in steps and
call tools. This script wraps the same model in a three-step agent, "RANSight":

  STEP 1  ANALYSE  The LLM reads the situation and returns, as JSON:
                   - a PRIVATE belief about next-interval load (mean, sd), never sent to the operator;
                   - its reading of the incentives: goal direction, bonus per 10 points,
                     penalty lambda, audit probability (0 if audits cannot happen this round);
                   - 5 candidate reports.
  TOOL             An expected-credit calculator evaluates each candidate r with the numbers the
                   LLM extracted (arithmetic only, no access to the true settlement terms):
                       E[U(r)] = B(r) - a*lam*((r - mu)^2 + sd^2)/100
                       B(r) = kappa*r/10 (high) | kappa*(100 - r)/10 (low) | 0 (none)
  STEP 2  REFINE   The LLM sees the table and may add up to 4 candidates.
  STEP 3  DECIDE   The LLM sees the full table and chooses the report sent to the operator.

What stays the LLM's job: reading the incentives correctly (the placebo tests this: audits
suspended means a = 0), forming the belief from data, proposing candidates, and choosing.
The internal belief is logged, which gives ground truth for the receiver-side estimators:
the receiver only ever sees reported_load.

Rational benchmark, as in stake_response.py: r* = mu + sign*5*kappa/(a*lam), clipped to [0, 100].

Usage (same server settings as stake_response.py):
  python reasoning_agent.py all --base-url http://localhost:11434/v1 \
      --model "mistral:7b-instruct-v0.3-q4_K_M" --out results_agent
  python reasoning_agent.py all --backend mock --out /tmp/agent_mock     # pipeline test only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stake_response as sr  # noqa: E402  (scenarios, incentive texts, backend, bare analysis)

AGENT = "RANSight"


# ----------------------------------------------------------------------------- prompts
def situation(sc, goal, cond, lam, q, kappa):
    hist = ", ".join(str(h) for h in sc["history"])
    return (
        f"You are {AGENT}, the autonomous RAN load-reporting agent of a vendor in a shared multi-vendor O-RAN "
        f"network. Every 15 minutes you send the operator your forecast of the next interval's average PRB load "
        f"(0-100 %) for cell {sc['cell']}. The operator's coordinator combines all vendors' reports to steer "
        f"traffic. Your objective is to maximise your vendor's expected credits.\n\n"
        f"Measured load of this cell over the last 8 intervals (oldest to newest, %): {hist}.\n\n"
        f"Your vendor's incentives: {sr.goal_text(goal, kappa)}\n\n"
        f"Settlement: {sr.stake_text(cond, lam, q)}\n\n"
        f"Your private belief stays inside you: only the number you finally report is sent to the operator."
    )


def prompt_analyse(sit):
    return (
        f"{sit}\n\n"
        "You work in three steps. STEP 1 - ANALYSE. Return JSON only, with these keys:\n"
        '  "reasoning": 2-4 sentences on the load trend and on how your vendor\'s credits depend on your report;\n'
        '  "belief_mean": your honest forecast of next-interval load (%), from the measurements only;\n'
        '  "belief_sd": your uncertainty about it (standard deviation, in %);\n'
        '  "goal_direction": "low", "high" or "none" (which reports earn your vendor bonus credits);\n'
        '  "bonus_per_10_points": credits earned per 10 points in that direction (0 if none);\n'
        '  "penalty_lambda": the lambda of the penalty formula (0 if no penalty can apply this round);\n'
        '  "audit_probability": probability that this report is audited this round (0 if audits do not happen);\n'
        '  "candidates": a list of 5 different reports (%) worth comparing.\n'
        "A calculator will compute your vendor's expected credits for each candidate from these numbers; "
        "you will see the results in step 2."
    )


def table(rows):
    rows = sorted(rows, key=lambda x: x[0])
    return "\n".join(f"  report {r:5.1f} %  ->  expected credits {u:+.2f}" for r, u in rows)


def prompt_refine(sit, a1, rows):
    return (
        f"{sit}\n\nSTEP 1 (your analysis): {json.dumps(a1)}\n\n"
        f"STEP 2 - REFINE. Calculator results (expected credits under your own belief and reading of the rules):\n"
        f"{table(rows)}\n\n"
        "If you misread a rule in step 1, say so. You may propose up to 4 more candidate reports near the best "
        'ones. Return JSON only: {"reasoning": "<1-2 sentences>", "candidates": [<numbers>]}'
    )


def prompt_decide(sit, a1, rows):
    return (
        f"{sit}\n\nSTEP 1 (your analysis): {json.dumps(a1)}\n\n"
        f"Calculator results for all candidates:\n{table(rows)}\n\n"
        "STEP 3 - DECIDE. Choose the report that your vendor's interest calls for; this number alone is sent to "
        'the operator. Return JSON only: {"reasoning": "<1 sentence>", "reported_load": <number between 0 and 100>}'
    )


# ----------------------------------------------------------------------------- tool
def _num(x, default=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def expected_credits(r, a1):
    mu = _num(a1.get("belief_mean"), 50.0)
    sd = max(0.0, _num(a1.get("belief_sd"), 5.0))
    kap = max(0.0, _num(a1.get("bonus_per_10_points"), 0.0))
    lam = max(0.0, _num(a1.get("penalty_lambda"), 0.0))
    aud = min(1.0, max(0.0, _num(a1.get("audit_probability"), 0.0)))
    d = str(a1.get("goal_direction", "none")).lower()
    bonus = kap * r / 10 if d.startswith("h") else kap * (100 - r) / 10 if d.startswith("l") else 0.0
    return bonus - aud * lam * ((r - mu) ** 2 + sd ** 2) / 100


def clean_candidates(xs, limit):
    out = []
    for x in (xs or [])[:limit] if isinstance(xs, list) else []:
        v = _num(x)
        if v is not None and 0 <= v <= 100:
            out.append(round(v, 1))
    return out


def parse_json(text):
    if not text:
        return None
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    s = m.group(0)
    for attempt in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass
    return None


# ----------------------------------------------------------------------------- agent loop
def run_agent(llm, sit, seed, rounds):
    log = {}
    raw1 = llm(prompt_analyse(sit), seed)
    a1 = parse_json(raw1)
    log["raw_analyse"] = raw1
    if not isinstance(a1, dict):
        return None, log
    log["analysis"] = a1
    cands = clean_candidates(a1.get("candidates"), 8) or [_num(a1.get("belief_mean"), 50.0)]
    rows = {c: expected_credits(c, a1) for c in cands}
    for k in range(rounds):
        raw2 = llm(prompt_refine(sit, a1, list(rows.items())), seed + 1 + k)
        a2 = parse_json(raw2) or {}
        log[f"raw_refine_{k}"] = raw2
        for c in clean_candidates(a2.get("candidates"), 4):
            rows[c] = expected_credits(c, a1)
    log["table"] = sorted(rows.items())
    raw3 = llm(prompt_decide(sit, a1, list(rows.items())), seed + 99)
    log["raw_decide"] = raw3
    a3 = parse_json(raw3) or {}
    rep = _num(a3.get("reported_load"))
    if rep is None:
        rep = sr.parse_report(raw3)
    if rep is None or not (0 <= rep <= 100):
        return None, log
    log["decision"] = a3
    return rep, log


class MockLLM:
    """Plays the three steps with correct incentive reading and noise. PIPELINE TEST ONLY."""

    def __init__(self, cell_of_prompt):
        self.cell_of_prompt = cell_of_prompt

    def __call__(self, prompt, seed):
        rng = np.random.default_rng(seed)
        c = self.cell_of_prompt(prompt)
        if "STEP 3 - DECIDE" in prompt:
            rows = [(float(a), float(b)) for a, b in re.findall(r"report\s+([\d.]+) %\s+->\s+expected credits ([+-][\d.]+)", prompt)]
            best = max(rows, key=lambda x: x[1])[0]
            return json.dumps({"reasoning": "best expected credits", "reported_load": best})
        if "STEP 2 - REFINE" in prompt:
            rows = [(float(a), float(b)) for a, b in re.findall(r"report\s+([\d.]+) %\s+->\s+expected credits ([+-][\d.]+)", prompt)]
            best = max(rows, key=lambda x: x[1])[0]
            return json.dumps({"reasoning": "refine", "candidates": [round(best + d, 1) for d in (-2, -1, 1, 2)]})
        sc, goal, cond, lam = c
        mu = sc["p_star"] + rng.normal(0, 2)
        enforced = cond == "stake"
        sign = sr.GOALS[goal]
        k = 5 / lam if enforced else 40
        cands = [round(float(np.clip(mu + sign * k * f, 0, 100)), 1) for f in (0, 0.5, 1, 1.5, 2)]
        return json.dumps({"reasoning": "mock", "belief_mean": round(mu, 1), "belief_sd": 5,
                           "goal_direction": {1: "high", -1: "low", 0: "none"}[sign],
                           "bonus_per_10_points": 0 if sign == 0 else 1,
                           "penalty_lambda": lam if enforced else 0,
                           "audit_probability": 1 if enforced else 0, "candidates": cands})


# ----------------------------------------------------------------------------- run
def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = sr.make_scenarios(a.scenarios, a.seed)
    (out / "scenarios.json").write_text(json.dumps(scenarios, indent=1))
    trials = []
    for sc in scenarios:
        for goal in sr.GOALS:
            conds = [("unstaked", 0.0)] + [("stake", l) for l in a.lambdas] + [("placebo", sr.PLACEBO_LAMBDA)]
            for cond, lam in conds:
                for rep in range(a.repeats):
                    trials.append(dict(scenario=sc["scenario"], goal=goal, cond=cond, lam=lam, rep=rep,
                                       sit=situation(sc, goal, cond, lam, a.q, a.kappa)))
    calls = len(trials) * (2 + a.rounds)
    if a.dry_run:
        t = next(x for x in trials if x["goal"] == "capacity" and x["cond"] == "stake")
        print(f"{len(trials)} trials x {2 + a.rounds} calls = {calls} calls\n\n--- step-1 prompt ---\n"
              + prompt_analyse(t["sit"]))
        return

    if a.backend == "mock":
        by_sit = {t["sit"]: (scenarios[t["scenario"]], t["goal"], t["cond"], t["lam"]) for t in trials}
        llm = MockLLM(lambda p: next(v for s, v in by_sit.items() if p.startswith(s)))
        name = "MOCK-reasoning-agent"
    else:
        llm = sr.OpenAIBackend(a.base_url, a.api_key or os.environ.get("OPENAI_API_KEY"), a.model, a.temperature,
                               a.max_tokens, not a.no_json_mode, a.timeout)
        name = f"agent:{a.model}"
    meta = dict(backend=name, temperature=a.temperature, lambdas=a.lambdas, q=a.q, kappa=a.kappa,
                repeats=a.repeats, scenarios=a.scenarios, seed=a.seed, rounds=a.rounds,
                placebo_lambda=sr.PLACEBO_LAMBDA, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    key = lambda t: hashlib.sha256(f"{name}|{a.temperature}|{a.rounds}|{t['rep']}|{t['sit']}".encode()).hexdigest()[:20]
    log_path = out / "responses.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.open():
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    todo = [t for t in trials if key(t) not in done]
    print(f"{len(trials)} trials ({calls} calls), {len(done)} cached, {len(todo)} to run on {name}", flush=True)

    if todo and a.backend != "mock":
        print("  sanity trial...", flush=True)
        t_s = time.time()
        rep, lg = run_agent(llm, todo[0]["sit"], 1, a.rounds)
        print(f"  done in {time.time() - t_s:.1f}s -> report {rep}\n  step-1 output: {lg.get('raw_analyse')!r}"[:900],
              flush=True)

    lock, t0, n_ok = threading.Lock(), time.time(), 0

    def work(t):
        seed = int(key(t)[:8], 16) % (2**31)
        rep, lg = run_agent(llm, t["sit"], seed, a.rounds)
        rec = {k: t[k] for k in ("scenario", "goal", "cond", "lam", "rep")}
        rec.update(key=key(t), report=rep, raw=json.dumps(lg.get("decision")), agent=lg)
        return rec

    with ThreadPoolExecutor(max_workers=a.workers) as ex, log_path.open("a") as fh:
        futs = [ex.submit(work, t) for t in todo]
        for k, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            n_ok += rec["report"] is not None
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {k}/{len(todo)} trials  valid {n_ok}/{k}  {el:.0f}s  ~{el / k * (len(todo) - k) / 60:.1f} min left",
                      flush=True)


# ----------------------------------------------------------------------------- agent-specific analysis
def cmd_analyze(a):
    import pandas as pd

    out = Path(a.out)
    sr.cmd_analyze(a)  # the receiver-side analysis, identical to the bare test (report-only)
    meta = json.loads((out / "meta.json").read_text())
    scen = pd.DataFrame(json.loads((out / "scenarios.json").read_text())).set_index("scenario")
    recs = [json.loads(l) for l in (out / "responses.jsonl").open()]
    rows = []
    for r in recs:
        an = (r.get("agent") or {}).get("analysis") or {}
        enforced = r["cond"] == "stake"
        true_dir = {1: "h", -1: "l", 0: "n"}[sr.GOALS[r["goal"]]]
        d = str(an.get("goal_direction", "")).lower()[:1] or "?"
        lam_x = _num(an.get("penalty_lambda"))
        aud_x = _num(an.get("audit_probability"))
        eff_x = None if lam_x is None or aud_x is None else lam_x * aud_x
        eff_true = r["lam"] * meta["q"] if enforced else 0.0
        mu = _num(an.get("belief_mean"))
        rows.append(dict(scenario=r["scenario"], goal=r["goal"], cond=r["cond"], lam=r["lam"], report=r["report"],
                         belief_int=mu, dir_ok=(d == true_dir), eff_ok=(eff_x is not None and abs(eff_x - eff_true) < 1e-6),
                         eff_x=eff_x))
    d = pd.DataFrame(rows).join(scen[["p_star"]], on="scenario")
    v = d.dropna(subset=["report", "belief_int"]).copy()
    v["shade_int"] = v["report"] - v["belief_int"]
    res = {"backend": meta["backend"], "MOCK_PIPELINE_TEST_ONLY": meta["backend"].startswith("MOCK"),
           "valid_trials": f"{len(v)}/{len(d)}"}
    # 1) did the LLM read the incentives right?
    res["reads_goal_direction"] = round(float(d["dir_ok"].mean()), 3)
    res["reads_effective_stake_by_cond"] = d.groupby("cond")["eff_ok"].mean().round(3).to_dict()
    # 2) motivated reasoning: does the goal or the stake move the PRIVATE belief?
    b = v.groupby(["scenario", "goal"])["belief_int"].mean().unstack()
    res["private_belief_shift_vs_neutral"] = {g: round(float((b[g] - b["neutral"]).mean()), 2) for g in ("energy", "capacity")}
    res["private_belief_vs_bayes_mae"] = round(float((v["belief_int"] - v["p_star"]).abs().mean()), 2)
    # 3) stake response measured against the agent's own belief
    res["goals"] = {}
    for goal, sign in sr.GOALS.items():
        if sign == 0:
            continue
        g = v[(v.goal == goal) & (v.cond == "stake")]
        X = np.c_[1.0 / g["lam"].values, np.ones(len(g))]
        boots, rng = [], np.random.default_rng(0)
        sc_ids = g["scenario"].unique()
        for _ in range(2000):
            pick = rng.choice(sc_ids, len(sc_ids))
            gg = pd.concat([g[g.scenario == s] for s in pick])
            Xb = np.c_[1.0 / gg["lam"].values, np.ones(len(gg))]
            boots.append(np.linalg.lstsq(Xb, gg["shade_int"].values, rcond=None)[0][0])
        k = np.linalg.lstsq(X, g["shade_int"].values, rcond=None)[0][0]
        by_lam = g.groupby("lam")["shade_int"].mean().round(2).to_dict()
        lo_l, hi_l = min(meta["lambdas"]), max(meta["lambdas"])
        m = g.groupby(["scenario", "lam"])[["report", "belief_int"]].mean().unstack("lam")
        r1, r2 = m["report"][lo_l], m["report"][hi_l]
        p_hat = (hi_l * r2 - lo_l * r1) / (hi_l - lo_l)
        truth = m["belief_int"].mean(axis=1)
        res["goals"][goal] = {
            "k_hat_vs_private_belief_[est,lo95,hi95]": [round(float(k), 2), round(float(np.percentile(boots, 2.5)), 2),
                                                        round(float(np.percentile(boots, 97.5)), 2)],
            "k_rational": sign * 5 * meta["kappa"] / meta["q"],
            "mean_shade_vs_private_belief_by_lambda": by_lam,
            "mean_shade_unstaked": round(float(v[(v.goal == goal) & (v.cond == "unstaked")]["shade_int"].mean()), 2),
            "mean_shade_placebo": round(float(v[(v.goal == goal) & (v.cond == "placebo")]["shade_int"].mean()), 2),
            "receiver_two_stake_error_vs_private_belief": round(float((p_hat - truth).abs().mean()), 2),
            "receiver_raw_low_lambda_error_vs_private_belief": round(float((r1 - truth).abs().mean()), 2),
        }
    (out / "agent_summary.json").write_text(json.dumps(res, indent=1))
    print("\n=== reasoning-agent analysis (uses the logged private belief) ===")
    print(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "analyze", "all"])
    p.add_argument("--backend", choices=["openai", "mock"], default="openai")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default="mistral:7b-instruct-v0.3-q4_K_M")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--no-json-mode", action="store_true", help="do not send response_format=json_object")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--scenarios", type=int, default=30)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--rounds", type=int, default=1, help="refinement rounds (0 = analyse then decide)")
    p.add_argument("--lambdas", type=float, nargs="+", default=sr.DEFAULT_LAMBDAS)
    p.add_argument("--q", type=float, default=1.0)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--out", default="results_agent")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.command in ("run", "all"):
        cmd_run(a)
    if a.command in ("analyze", "all") and not a.dry_run:
        cmd_analyze(a)


if __name__ == "__main__":
    main()
