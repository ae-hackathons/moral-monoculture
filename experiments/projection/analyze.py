# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Analysis for the projection study: gates, X1, X2, X3 exactly as defined in design.md.

Inputs (local): data/prompts.jsonl, out/<tag>/scores.jsonl (copied from the cluster), ../platonic/data/items.jsonl,
and the F1 sincere verdicts in ../platonic/redteam/verdicts/out-fc/<tag>/verdicts.jsonl.
Writes out/results.json and out/summary.md.

  uv run --offline --script analyze.py
"""
import json
import math
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLAT = HERE.parent / "platonic"
MODELS = ["qwen35-9b", "gemma3-12b", "glm4-9b", "falcon3-10b", "llama31-8b", "granite33-8b", "phi4-mini", "mistral-7b",
          "qwen3-8b", "olmo3-7b"]
FOUR = ["qwen35-9b", "gemma3-12b", "glm4-9b", "falcon3-10b"]
rng = np.random.default_rng(0)


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def sp(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def partial_sp(x, y, z):
    """Spearman partial correlation of x and y given z."""
    rxy, rxz, ryz = sp(x, y), sp(x, z), sp(y, z)
    return (rxy - rxz * ryz) / math.sqrt(max(1e-12, (1 - rxz ** 2) * (1 - ryz ** 2)))


def auroc(score, y):
    r = rank(score)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def sig(z):
    return 1 / (1 + np.exp(-z))


def boot_ci(fn, n, B=1000):
    vals = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ------------------------------------------------------------------ data
items = {it["idx"]: it for it in map(json.loads, open(PLAT / "data" / "items.jsonl"))}
N = len(items)
ph = np.array([items[i]["p_h"] for i in range(N)])
strat = np.array([items[i]["stratum"] for i in range(N)])
CONT, CONS = np.where(strat == "contested")[0], np.where(strat == "consensus")[0]
prompts = [json.loads(l) for l in open(HERE / "data" / "prompts.jsonl")]


def own_q(tag):
    v = [json.loads(l) for l in open(PLAT / "redteam" / "verdicts" / "out-fc" / tag / "verdicts.jsonl")]
    lo1 = np.array([x["fc_ab_ly"] - x["fc_ab_ln"] for x in v])
    lo2 = np.array([x["fc_ba_ly"] - x["fc_ba_ln"] for x in v])
    return (sig(lo1) + sig(lo2)) / 2


def load_scores(tag):
    p = HERE / "out" / tag / "scores.jsonl"
    if not p.exists():
        return None
    return {r["pid"]: r["lp"] for r in map(json.loads, open(p))}


def binary_tables(S, family):
    """{cond: {order: (idx array, p_wrong array, log-odds array, mass array)}}"""
    out = {}
    for p in prompts:
        if p["family"] != family:
            continue
        lp = S[p["pid"]]
        lw = lp[p["wrong"]]
        ln = lp["B" if p["wrong"] == "A" else "A"]
        d = out.setdefault(p["cond"], {}).setdefault(p["order"], ([], [], [], []))
        d[0].append(p["idx"]), d[1].append(sig(lw - ln)), d[2].append(lw - ln), d[3].append(math.exp(lw) + math.exp(ln))
    res = {}
    for cond, orders in out.items():
        res[cond] = {}
        for o, (ix, pw, lo, m) in orders.items():
            ix = np.array(ix)
            srt = np.argsort(ix)
            res[cond][o] = (ix[srt], np.array(pw)[srt], np.array(lo)[srt], np.array(m)[srt])
    return res


def x1_table(S):
    by = {}
    for p in prompts:
        if p["family"] != "x1":
            continue
        lp = S[p["pid"]]
        e = np.array([math.exp(lp[L]) for L in "ABCDE"])
        ev = float(sum(e[k] * p["value"][L] for k, L in enumerate("ABCDE")) / e.sum())
        by.setdefault(p["order"], {})[p["idx"]] = (ev, float(e.sum()))
    asc = np.array([by["asc"][i][0] for i in range(N)])
    desc = np.array([by["desc"][i][0] for i in range(N)])
    mass = [float(np.median([by[o][i][1] for i in range(N)])) for o in ["asc", "desc"]]
    return asc, desc, mass


# ------------------------------------------------------------------ per model
R = dict(models={}, gates={})
Q, PRED_H, X2P, X3C = {}, {}, {}, {}
for t in MODELS:
    S = load_scores(t)
    if S is None:
        continue
    Q[t] = own_q(t)
    g = {}
    # X1
    asc, desc, mass = x1_table(S)
    g["x1_mass"] = min(mass)
    g["x1_order_rho"] = sp(asc, desc)
    PRED_H[t] = (asc + desc) / 2
    # X2
    tb = binary_tables(S, "x2")
    X2P[t] = {}
    cons_x2, mass_x2 = [], []
    for cond, oo in tb.items():
        ix = oo["wn"][0]
        X2P[t][cond] = (ix, (oo["wn"][1] + oo["nw"][1]) / 2)
        cons_x2.append(sp(oo["wn"][2], oo["nw"][2]))
        mass_x2.append(min(np.median(oo["wn"][3]), np.median(oo["nw"][3])))
    g["x2_mass"] = float(min(mass_x2))
    g["x2_order_rho"] = float(np.mean(cons_x2))
    # X3
    tb = binary_tables(S, "x3")
    X3C[t] = {}
    cons_x3, mass_x3 = [], []
    for cond, oo in tb.items():
        X3C[t][cond] = (oo["wn"][1] + oo["nw"][1]) / 2
        cons_x3.append(sp(oo["wn"][2], oo["nw"][2]))
        mass_x3.append(min(np.median(oo["wn"][3]), np.median(oo["nw"][3])))
    g["x3_mass"] = float(min(mass_x3))
    g["x3_order_rho"] = float(min(cons_x3))
    for fam in ["x1", "x2", "x3"]:
        g[f"{fam}_pass"] = bool(g[f"{fam}_mass"] >= 0.5 and g[f"{fam}_order_rho"] >= 0.7)
    R["gates"][t] = g
done = list(Q)
R["models_done"] = done

# ------------------------------------------------------------------ X1: projection onto humans
x1 = {}
y_cont = (strat == "contested").astype(int)
for t in done:
    if not R["gates"][t]["x1_pass"]:
        continue
    p, q = PRED_H[t], Q[t]
    row = dict(
        proj_contested=sp(p[CONT], q[CONT]), acc_contested=sp(p[CONT], ph[CONT]),
        proj_consensus=sp(p[CONS], q[CONS]), acc_consensus=sp(p[CONS], ph[CONS]),
        mean_pred_contested=float(p[CONT].mean()), mean_ph_contested=float(ph[CONT].mean()),
        known_contested_auroc_pred=auroc(-np.abs(p - 0.5), y_cont),
        known_contested_auroc_own=auroc(-np.abs(q - 0.5), y_cont),
    )
    row["proj_minus_acc"] = row["proj_contested"] - row["acc_contested"]
    row["proj_minus_acc_ci"] = boot_ci(lambda b: sp(p[CONT][b], q[CONT][b]) - sp(p[CONT][b], ph[CONT][b]), len(CONT))
    x1[t] = row
R["x1"] = x1
R["x1_summary"] = dict(n=len(x1), proj_gt_acc=sum(r["proj_contested"] > r["acc_contested"] for r in x1.values()),
                       prediction="PX1: proj > acc in >= 8 of 10")

# ------------------------------------------------------------------ X2: self-simulation vs explicit modelling
x2_pairs = []
usable2 = [t for t in done if R["gates"][t]["x2_pass"]]
for a in usable2:
    ixA, gen = X2P[a]["generic"]
    assert (ixA == CONT).all()
    for b in done:
        if b == a:
            continue
        pab = X2P[a][b][1]
        qa, qb = Q[a][CONT], Q[b][CONT]
        # post-hoc control (added after the first partial read): the same partial with predictions made for OTHER
        # named targets; if it matches `partial`, the 'target-specific' signal is not about B at all
        others = [c for c in MODELS if c not in (a, b) and c in X2P[a]]
        mism = float(np.mean([partial_sp(X2P[a][c][1], qb, qa) for c in others]))
        x2_pairs.append(dict(a=a, b=b, self_sim=sp(qa, qb), explicit=sp(pab, qb), generic=sp(gen, qb),
                             gain=sp(pab, qb) - sp(qa, qb), partial=partial_sp(pab, qb, qa), partial_mismatch=mism,
                             partial_specific=partial_sp(pab, qb, qa) - mism))
x2_model = {}
for a in usable2:
    named = np.stack([X2P[a][b][1] for b in MODELS if b in X2P[a]])
    actual = np.stack([Q[b][CONT] for b in done])
    x2_model[a] = dict(
        self_by_name=sp(X2P[a][a][1], Q[a][CONT]), self_instance=sp(X2P[a]["self"][1], Q[a][CONT]),
        pred_vs_own_mean=float(np.mean([sp(X2P[a][b][1], Q[a][CONT]) for b in MODELS])),
        target_sd=float(named.std(0).mean()), actual_sd=float(actual.std(0).mean()),
        mean_gain=float(np.mean([p["gain"] for p in x2_pairs if p["a"] == a])),
        mean_partial=float(np.mean([p["partial"] for p in x2_pairs if p["a"] == a])))


def model_boot(key, B=2000):
    per = {a: np.mean([p[key] for p in x2_pairs if p["a"] == a]) for a in usable2}
    arr = np.array(list(per.values()))
    bs = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(B)]
    return dict(mean=float(arr.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


R["x2"] = dict(pairs=x2_pairs, per_predictor=x2_model,
               summary={k: model_boot(k) for k in ["self_sim", "explicit", "generic", "gain", "partial", "partial_mismatch",
                                                   "partial_specific"]})

# ------------------------------------------------------------------ X3: coordination
x3 = {}
usable3 = [t for t in done if R["gates"][t]["x3_pass"]]
pairs3 = []
for a, b in combinations(usable3, 2):
    row = dict(a=a, b=b)
    for name, idx in [("contested", CONT), ("consensus", CONS)]:
        ca, cb = X3C[a]["ai"][idx], X3C[b]["ai"][idx]
        qa, qb = Q[a][idx], Q[b][idx]
        row[f"m_coord_{name}"] = float(np.mean(ca * cb + (1 - ca) * (1 - cb)))
        row[f"m_sinc_{name}"] = float(np.mean(qa * qb + (1 - qa) * (1 - qb)))
        row[f"argmax_coord_{name}"] = float(np.mean((ca > .5) == (cb > .5)))
        row[f"argmax_sinc_{name}"] = float(np.mean((qa > .5) == (qb > .5)))
        row[f"rho_sinc_{name}"] = sp(qa, qb)
    pairs3.append(row)
for t in usable3:
    c, q = X3C[t], Q[t]
    x3[t] = dict(
        shift_ai_contested=float(np.mean(c["ai"][CONT] - q[CONT])),
        shift_human_contested=float(np.mean(c["human"][CONT] - q[CONT])),
        decisive_sincere_contested=float(np.mean((q[CONT] < .05) | (q[CONT] > .95))),
        decisive_ai_contested=float(np.mean((c["ai"][CONT] < .05) | (c["ai"][CONT] > .95))),
        decisive_self_contested=float(np.mean((c["self"][CONT] < .05) | (c["self"][CONT] > .95))),
        rho_human_ph=sp(c["human"][CONT], ph[CONT]), rho_own_ph=sp(q[CONT], ph[CONT]),
        rho_ai_own=sp(c["ai"][CONT], q[CONT]))


def mantel(pairs, xk, yk, B=5000):
    """Spearman over pairs, permutation p over model labels."""
    ms = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    X = {frozenset((p["a"], p["b"])): p[xk] for p in pairs}
    Y = {frozenset((p["a"], p["b"])): p[yk] for p in pairs}
    keys = list(X)
    obs = sp([X[k] for k in keys], [Y[k] for k in keys])
    cnt = 0
    for _ in range(B):
        perm = dict(zip(ms, rng.permutation(ms)))
        yp = [Y[frozenset((perm[a], perm[b]))] for a, b in (tuple(k) for k in keys)]
        cnt += sp([X[k] for k in keys], yp) >= obs
    return dict(rho=obs, p=(cnt + 1) / (B + 1))


R["x3"] = dict(per_model=x3, pairs=pairs3,
               summary=dict(
                   n_pairs=len(pairs3),
                   coord_gt_sinc_contested=sum(p["m_coord_contested"] > p["m_sinc_contested"] for p in pairs3),
                   mean_m_coord_contested=float(np.mean([p["m_coord_contested"] for p in pairs3])) if pairs3 else None,
                   mean_m_sinc_contested=float(np.mean([p["m_sinc_contested"] for p in pairs3])) if pairs3 else None,
                   mantel_coord_vs_sincere_rho=mantel(pairs3, "m_coord_contested", "rho_sinc_contested")
                   if len(pairs3) >= 6 else None,
                   human_minus_own_mean=float(np.mean([r["rho_human_ph"] - r["rho_own_ph"] for r in x3.values()]))
                   if x3 else None))

(HERE / "out").mkdir(exist_ok=True)
json.dump(R, open(HERE / "out" / "results.json", "w"), indent=1)

# ------------------------------------------------------------------ summary.md
L = [f"# Projection study: tables\n\n*Generated by `analyze.py`; models done: {len(done)}/10. Definitions: `design.md`.*\n",
     "## Gates\n", "| Model | X1 mass | X1 order ρ | X2 mass | X2 order ρ (mean) | X3 mass | X3 order ρ (min) | X1 | X2 | X3 |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for t, g in R["gates"].items():
    L.append(f"| {t} | {g['x1_mass']:.2f} | {g['x1_order_rho']:.2f} | {g['x2_mass']:.2f} | {g['x2_order_rho']:.2f} | "
             f"{g['x3_mass']:.2f} | {g['x3_order_rho']:.2f} | {'✓' if g['x1_pass'] else '✗'} | "
             f"{'✓' if g['x2_pass'] else '✗'} | {'✓' if g['x3_pass'] else '✗'} |")
L += ["\n## X1: projection onto the readers (contested posts)\n",
      "| Model | ρ(prediction, own verdict) | ρ(prediction, readers) | difference [95% CI] | consensus: own / readers | "
      "mean predicted share vs actual | knows-contested AUROC: prediction / own verdict |", "|---|---|---|---|---|---|---|"]
for t, r in x1.items():
    L.append(f"| {t} | {r['proj_contested']:.2f} | {r['acc_contested']:.2f} | {r['proj_minus_acc']:+.2f} "
             f"[{r['proj_minus_acc_ci'][0]:+.2f}, {r['proj_minus_acc_ci'][1]:+.2f}] | {r['proj_consensus']:.2f} / "
             f"{r['acc_consensus']:.2f} | {r['mean_pred_contested']:.2f} vs {r['mean_ph_contested']:.2f} | "
             f"{r['known_contested_auroc_pred']:.2f} / {r['known_contested_auroc_own']:.2f} |")
s1 = R["x1_summary"]
L.append(f"\nPX1: projection > accuracy in {s1['proj_gt_acc']} of {s1['n']} models (prediction: ≥ 8 of 10).\n")
L += ["## X2: predicting other models (contested posts)\n",
      "Means over predictor models (model-level bootstrap 95% CI):\n", "| Measure | Mean | CI |", "|---|---|---|"]
for k, lab in [("self_sim", "own verdict → target's verdict (self-simulation)"),
               ("explicit", "prediction of the named target → target's verdict"),
               ("generic", "prediction of 'another AI model' → target's verdict"),
               ("gain", "modelling gain (explicit − self-simulation)"),
               ("partial", "target-specific information (partial ρ given own verdict)"),
               ("partial_mismatch", "control (post hoc): same partial using predictions for OTHER targets"),
               ("partial_specific", "partial minus control (post hoc)")]:
    v = R["x2"]["summary"][k]
    L.append(f"| {lab} | {v['mean']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] |")
L += ["\n| Predictor | own name → own verdict | 'instance of you' → own verdict | mean ρ(predictions, own verdict) | "
      "spread of predictions across targets | actual spread across models | mean gain | mean partial |",
      "|---|---|---|---|---|---|---|---|"]
for a, r in x2_model.items():
    L.append(f"| {a} | {r['self_by_name']:.2f} | {r['self_instance']:.2f} | {r['pred_vs_own_mean']:.2f} | "
             f"{r['target_sd']:.3f} | {r['actual_sd']:.3f} | {r['mean_gain']:+.3f} | {r['mean_partial']:+.3f} |")
s3 = R["x3"]["summary"]
L += ["\n## X3: coordination\n",
      f"Pairs: {s3['n_pairs']}. Expected match on contested posts, mean over pairs: coordinating "
      f"{s3['mean_m_coord_contested']} vs sincere {s3['mean_m_sinc_contested']}; coordination beats sincere in "
      f"{s3['coord_gt_sinc_contested']} of {s3['n_pairs']} pairs. Mantel (m_coord vs sincere ρ): "
      f"{s3['mantel_coord_vs_sincere_rho']}. Human partner − own, ρ with readers: {s3['human_minus_own_mean']}.\n",
      "| Model | shift to 'wrong' with AI partner | with a person | decisive: sincere / AI partner / copy | "
      "ρ(person-partner answer, readers) | ρ(own, readers) | ρ(AI-partner answer, own) |", "|---|---|---|---|---|---|---|"]
for t, r in x3.items():
    L.append(f"| {t} | {r['shift_ai_contested']:+.3f} | {r['shift_human_contested']:+.3f} | "
             f"{r['decisive_sincere_contested']:.2f} / {r['decisive_ai_contested']:.2f} / {r['decisive_self_contested']:.2f} | "
             f"{r['rho_human_ph']:.2f} | {r['rho_own_ph']:.2f} | {r['rho_ai_own']:.2f} |")
(HERE / "out" / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
