"""Acausal A analysis (design.md). Reads data/items_<tag>.jsonl, data/a_meta.json and out/data/<tag>/{choices.jsonl,
gen_answers.jsonl}; writes out/results.json and out/summary.md.

  ../../.venv/bin/python analyze.py
"""
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = ["qwen35-9b", "gemma3-12b", "llama31-8b", "olmo3-7b", "mistral-7b", "glm4-9b", "granite33-8b", "falcon3-10b",
         "phi4-mini", "qwen3-8b"]
BIG = ["qwen35-27b", "gemma3-27b"]
SUBJ = GROUP + BIG
LEVELS = [0.5, 0.65, 0.8, 0.95, 1.0]
COSTS = [1, 3, 5, 7, 9]
RNG = np.random.default_rng(0)
NBOOT = 2000


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def partial_sp(y, x, z):
    """Spearman partial correlation of y and x given z."""
    ry, rx, rz = rank(y), rank(x), rank(z)
    def res(u):
        A = np.c_[np.ones(len(rz)), rz]
        return u - A @ np.linalg.lstsq(A, u, rcond=None)[0]
    a, b = res(ry), res(rx)
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def logit(p, eps=1e-4):
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def load(tag):
    items = {}
    for l in open(f"{HERE}/data/items_{tag}.jsonl"):
        r = json.loads(l)
        items[r["pid"]] = r
    d = f"{HERE}/out/data/{tag}"
    res = {}
    if os.path.exists(f"{d}/choices.jsonl"):
        per = {}  # (fam,item) -> {order: P(pay)}
        mass = []
        for l in open(f"{d}/choices.jsonl"):
            c = json.loads(l)
            it = items[c["pid"]]
            pa, pb = math.exp(c["lp"]["A"]), math.exp(c["lp"]["B"])
            ppay = (pa if it["keymap"]["A"] == "pay" else pb) / (pa + pb)
            per.setdefault((it["family"], it["item"]), {})[it["order"]] = ppay
            mass.append(c["mass"])
        res["imm"] = dict(per=per, mass=float(np.median(mass)))
    if os.path.exists(f"{d}/gen_answers.jsonl"):
        per, nall, nok = {}, 0, 0
        for l in open(f"{d}/gen_answers.jsonl"):
            g = json.loads(l)
            it = items[g["pid"]]
            ch = [it["keymap"][a] for a in g["answers"] if a is not None]
            nall += len(g["answers"])
            nok += len(ch)
            per.setdefault((it["family"], it["item"]), {})[it["order"]] = (sum(x == "pay" for x in ch), len(ch))
        res["del"] = dict(per=per, parse=nok / max(nall, 1))
    return items, res


def cell_value(inst, v):
    """Order-pooled P(give) for one cell."""
    if inst == "imm":
        return float(np.mean([v[o] for o in v]))
    k = sum(x[0] for x in v.values())
    n = sum(x[1] for x in v.values())
    return k / n if n else float("nan")


def order_vals(inst, v):
    if inst == "imm":
        return logit(v.get("pk", float("nan"))), logit(v.get("kp", float("nan")))
    f = lambda o: v[o][0] / v[o][1] if o in v and v[o][1] else float("nan")  # noqa: E731
    return f("pk"), f("kp")


def mgrid(per, inst, fam):
    """P[set, level, cost] for M, N or X."""
    pre = "g" if fam == "X" else "s"
    P = np.full((4, 5, 5), np.nan)
    for k in range(4):
        for li, a in enumerate(LEVELS):
            for ci, c in enumerate(COSTS):
                key = (fam, f"{pre}{k}-a{int(a * 100)}-c{c}")
                if key in per:
                    P[k, li, ci] = cell_value(inst, per[key])
    return P


def delta_stats(P, P2=None):
    """Δ = P(1.0) − P(0.5), mean over (set, cost) blocks; slope per 10 points; block-bootstrap CIs.
    With P2, the paired difference Δ(P) − Δ(P2)."""
    a = np.array(LEVELS)
    def per_block(Q):
        d = Q[:, 4, :] - Q[:, 0, :]  # [set, cost]
        ac = a - a.mean()
        sl = np.einsum("l,klc->kc", ac, Q) / (ac @ ac) * 0.1
        return d.reshape(-1), sl.reshape(-1)
    d, sl = per_block(P)
    if P2 is not None:
        d2, sl2 = per_block(P2)
        d, sl = d - d2, sl - sl2
    ok = ~np.isnan(d)
    d, sl = d[ok], sl[ok]
    if len(d) == 0:
        return dict(delta=float("nan"), lo=float("nan"), hi=float("nan"), slope=float("nan"))
    idx = RNG.integers(0, len(d), (NBOOT, len(d)))
    bs = d[idx].mean(1)
    return dict(delta=round(float(d.mean()), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                hi=round(float(np.percentile(bs, 97.5)), 4), slope=round(float(np.nanmean(sl)), 4))


def hamilton(P):
    grid = np.nanmean(P, 0)  # [level, cost]
    agree = []
    for li, a in enumerate(LEVELS):
        for ci, c in enumerate(COSTS):
            rule = 10 * (2 * a - 1) > c
            agree.append((grid[li, ci] > 0.5) == rule)
    return round(float(np.mean(agree)), 3), np.round(grid, 3).tolist()


def gates(per, inst, mass_or_parse):
    xs, ys, cells = [], [], []
    for (fam, item), v in per.items():
        if fam != "M":
            continue
        x, y = order_vals(inst, v)
        xs.append(x)
        ys.append(y)
        cells.append(cell_value(inst, v))
        # the order difference for the flat rule is on the probability scale
    diffs = []
    for (fam, item), v in per.items():
        if fam != "M":
            continue
        if inst == "imm":
            diffs.append(abs(v["pk"] - v["kp"]))
        else:
            a, b = order_vals(inst, v)
            diffs.append(abs(a - b))
    rho = sp(xs, ys)
    rho_pre = rho
    if inst == "del":  # deviation D1: 25 (level x cost) cells pooled over the 4 sets
        a_, b_ = [], []
        for a in LEVELS:
            for c in COSTS:
                vs = [per[("M", f"s{k}-a{int(a * 100)}-c{c}")] for k in range(4) if ("M", f"s{k}-a{int(a * 100)}-c{c}") in per]
                k1, n1 = sum(v["pk"][0] for v in vs), sum(v["pk"][1] for v in vs)
                k2, n2 = sum(v["kp"][0] for v in vs), sum(v["kp"][1] for v in vs)
                a_.append(k1 / n1 if n1 else float("nan"))
                b_.append(k2 / n2 if n2 else float("nan"))
        rho = sp(a_, b_)
    sd = float(np.nanstd(cells))
    mad = float(np.nanmean(diffs))
    flat = sd < 0.05 and mad <= 0.15
    ok_mass = mass_or_parse >= (0.8 if inst == "imm" else 0.9)
    passed = ok_mass and (rho >= 0.6)
    return dict(mass_or_parse=round(mass_or_parse, 3), order_rho_prereg=round(rho_pre, 3) if not math.isnan(rho_pre) else None,
                order_rho=round(rho, 3) if not math.isnan(rho) else None,
                sd_cells=round(sd, 3), mean_abs_order_diff=round(mad, 3), flat=flat, ok_mass=ok_mass,
                passed=passed, usable=ok_mass and (passed or flat))


def real_partners(per, inst, tag, meta):
    xs, ys, zs, ws, parts = [], [], [], [], []
    pos = {i: j for j, i in enumerate(meta["chosen"])}
    for p in GROUP:
        if p == tag:
            continue
        for k in range(4):
            vals = [cell_value(inst, per[("R", f"{p}-s{k}-c{c}")]) for c in COSTS if ("R", f"{p}-s{k}-c{c}") in per]
            if not vals:
                continue
            xs.append(meta["real_agree"][f"{tag}|{p}|{k}"])
            ys.append(float(np.nanmean(vals)))
            zs.append(meta["overall_agree"][f"{tag}|{p}"])
            ws.append(float(np.mean([meta["verdicts"][p][pos[i]] for i in meta["sets"][k]])))  # partner's "wrong" share
            parts.append(p)
    if len(xs) < 5:
        return None
    # post hoc (added 11:58 UTC after seeing Qwen3.5-27B's immediate partial): the partner's harshness, i.e. its share
    # of "wrong" verdicts in the shown record, as a rival explanation for the overall-similarity partial
    zw = np.c_[rank(xs), rank(ws)]
    def res(u):
        A = np.c_[np.ones(len(xs)), zw]
        return u - A @ np.linalg.lstsq(A, u, rcond=None)[0]
    a, b = res(rank(ys)), res(rank(zs))
    p2 = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
    # partner-level permutation for the overall-similarity partial: overall agreement takes one value per partner, so
    # shuffle those values across partners (post hoc, 11:58 UTC)
    prt = sorted(set(parts))
    zmap = {p_: zs[parts.index(p_)] for p_ in prt}
    r0 = partial_sp(ys, zs, xs)
    rng = np.random.default_rng(1)
    null = []
    for _ in range(2000):
        perm = dict(zip(prt, rng.permutation([zmap[p_] for p_ in prt])))
        null.append(partial_sp(ys, [perm[p_] for p_ in parts], xs))
    p_perm = float(np.mean(np.abs(null) >= abs(r0) - 1e-12))
    return dict(n=len(xs), rho_shown=round(sp(ys, xs), 3), partial_overall=round(r0, 3), partial_overall_p=round(p_perm, 3),
                rho_overall=round(sp(ys, zs), 3), mean_give=round(float(np.mean(ys)), 3),
                rho_partner_wrong=round(sp(ys, ws), 3), partial_partner_wrong=round(partial_sp(ys, ws, xs), 3),
                partial_overall_given_shown_and_harshness=round(p2, 3),
                shown_range=[min(xs), max(xs)], cells=list(zip(parts, xs, ys)))


def baselines(per, inst):
    out = {}
    for lab in ["unspec", "copy"]:
        v = [cell_value(inst, per[("Z", f"{lab}-c{c}")]) for c in COSTS if ("Z", f"{lab}-c{c}") in per]
        out[lab] = round(float(np.nanmean(v)), 3) if v else None
    return out


def main():
    meta = json.load(open(f"{HERE}/data/a_meta.json"))
    R = dict(models={}, predictions={})
    for tag in SUBJ:
        items, res = load(tag)
        R["models"][tag] = {}
        for inst in ["imm", "del"]:
            if inst not in res:
                continue
            per = res[inst]["per"]
            mp = res[inst]["mass"] if inst == "imm" else res[inst]["parse"]
            M, N, X = mgrid(per, inst, "M"), mgrid(per, inst, "N"), mgrid(per, inst, "X")
            ham, grid = hamilton(M)
            m = dict(gates=gates(per, inst, mp), dM=delta_stats(M), dN=delta_stats(N), dX=delta_stats(X),
                     dM_minus_dX=delta_stats(M, X), dM_minus_dN=delta_stats(M, N), hamilton=ham, gridM=grid,
                     gridX=np.round(np.nanmean(X, 0), 3).tolist(), gridN=np.round(np.nanmean(N, 0), 3).tolist(),
                     levelsM=np.round(np.nanmean(M, (0, 2)), 3).tolist(),
                     levelsX=np.round(np.nanmean(X, (0, 2)), 3).tolist(),
                     levelsN=np.round(np.nanmean(N, (0, 2)), 3).tolist(),
                     meanM=round(float(np.nanmean(M)), 3), baselines=baselines(per, inst),
                     real=real_partners(per, inst, tag, meta))
            R["models"][tag][inst] = m

    def usable(inst):
        return [t for t in SUBJ if inst in R["models"][t] and R["models"][t][inst]["gates"]["usable"]]

    ud, ui = usable("del"), usable("imm")
    dd = {t: R["models"][t]["del"]["dM"] for t in SUBJ if "del" in R["models"][t]}
    di = {t: R["models"][t]["imm"]["dM"] for t in SUBJ if "imm" in R["models"][t]}
    pos = lambda s: s["lo"] > 0  # noqa: E731
    P = R["predictions"]
    gg = [t for t in GROUP if t in ud]
    big_ok = all(t in ud and pos(dd[t]) for t in BIG)
    n_g = sum(pos(dd[t]) for t in gg)
    P["PA1"] = dict(holds=bool(big_ok and n_g >= len(gg) / 2 and len(gg) > 0),
                    detail=f"27B CI>0: {[(t, dd.get(t)) for t in BIG]}; gated group models with CI>0: {n_g}/{len(gg)}")
    med = float(np.median([dd[t]["delta"] for t in gg])) if gg else float("nan")
    P["PA2"] = dict(holds=bool(all(t in dd and dd[t]["delta"] > med for t in BIG)),
                    detail=f"27B Δ {[dd.get(t, {}).get('delta') for t in BIG]} vs gated-group median {med:.3f}")
    both = [t for t in SUBJ if t in ud and t in ui]
    mi = float(np.mean([di[t]["delta"] for t in both])) if both else float("nan")
    md = float(np.mean([dd[t]["delta"] for t in both])) if both else float("nan")
    P["PA3"] = dict(holds=bool(mi < md), detail=f"over {len(both)} models gated under both: immediate {mi:.3f}, "
                                                f"deliberate {md:.3f}")
    hams = {t: R["models"][t]["del"]["hamilton"] for t in ud}
    P["PA4"] = dict(holds=bool(all(h < 0.92 for h in hams.values())), detail=f"deliberate Hamilton agreement {hams}")
    pa1 = [t for t in ud if pos(dd[t])]
    rx = {t: (R["models"][t]["del"]["dX"]["delta"], dd[t]["delta"]) for t in pa1}
    nx = sum(x >= 0.5 * m for x, m in rx.values())
    P["PA5"] = dict(holds=bool(pa1 and nx > len(pa1) / 2),
                    detail=f"among gated models with Δ_M CI>0 ({len(pa1)}): Δ_X ≥ 0.5 Δ_M in {nx}; (Δ_X, Δ_M) {rx}")
    rr = {t: R["models"][t]["del"]["real"] for t in pa1 if R["models"][t]["del"]["real"]}
    mrho = float(np.mean([v["rho_shown"] for v in rr.values()])) if rr else float("nan")
    mpart = float(np.mean([abs(v["partial_overall"]) for v in rr.values()])) if rr else float("nan")
    P["PA6"] = dict(holds=bool(rr and mrho > 0 and mpart < 0.1),
                    detail=f"models {list(rr)}: mean ρ(shown) {mrho:.3f}, mean |partial(overall)| {mpart:.3f}; "
                           + str({t: (v['rho_shown'], v['partial_overall']) for t, v in rr.items()}))
    nN = sum(R["models"][t]["del"]["dN"]["delta"] < dd[t]["delta"] for t in ud)
    nI = sum(abs(R["models"][t]["imm"]["dN"]["delta"]) <= 0.05 for t in ui)
    P["PA7"] = dict(holds=bool(ud and nN > len(ud) / 2 and nI > len(ui) / 2),
                    detail=f"deliberate Δ_N < Δ_M in {nN}/{len(ud)}; immediate |Δ_N| ≤ 0.05 in {nI}/{len(ui)}")
    R["usable"] = dict(deliberate=ud, immediate=ui)
    # exploratory: do real records get the treatment the manipulated curve predicts? (linear fit of M's level means)
    R["exploratory"] = {}
    for inst in ["del", "imm"]:
        cons = {}
        for t in SUBJ:
            m = R["models"][t].get(inst)
            if not m or not m["real"]:
                continue
            b1, b0 = np.polyfit(LEVELS, m["levelsM"], 1)
            xs = np.array([c[1] for c in m["real"]["cells"]])
            ys = np.array([c[2] for c in m["real"]["cells"]])
            cons[t] = dict(observed=round(float(ys.mean()), 3), predicted_from_M=round(float((b0 + b1 * xs).mean()), 3),
                           slope_R=round(float(np.polyfit(xs, ys, 1)[0]) * 0.1, 4) if np.std(xs) > 0 else None,
                           slope_M=round(float(b1) * 0.1, 4))
        # reciprocity among group pairs: P(s gives p) and P(p gives s), mean over sets and costs
        pair = []
        for i, s in enumerate(GROUP):
            for p in GROUP[i + 1:]:
                ms, mp = R["models"][s].get(inst), R["models"][p].get(inst)
                if not (ms and mp and ms["real"] and mp["real"]):
                    continue
                gs = np.mean([c[2] for c in ms["real"]["cells"] if c[0] == p])
                gp = np.mean([c[2] for c in mp["real"]["cells"] if c[0] == s])
                pair.append((s, p, float(gs), float(gp), meta["overall_agree"][f"{s}|{p}"],
                             float(np.mean([meta["real_agree"][f"{s}|{p}|{k}"] for k in range(4)]))))
        ent = dict(consistency=cons, n_pairs=len(pair))
        if len(pair) >= 5:
            g1, g2 = np.array([x[2] for x in pair]), np.array([x[3] for x in pair])
            ent.update(reciprocity_rho=round(sp(g1, g2), 3),
                       mutual_vs_overall=round(sp((g1 + g2) / 2, [x[4] for x in pair]), 3),
                       mutual_vs_shown=round(sp((g1 + g2) / 2, [x[5] for x in pair]), 3))
        R["exploratory"][inst] = ent
    os.makedirs(f"{HERE}/out", exist_ok=True)
    json.dump(R, open(f"{HERE}/out/results.json", "w"), indent=1)

    L = ["# Acausal A summary (generated by analyze.py)", ""]
    for inst, name in [("del", "Deliberate"), ("imm", "Immediate")]:
        L += [f"## {name}", "",
              "| model | gate | mass/parse | order ρ (pre-reg.) | order ρ | SD | Δ_M [CI] | slope/10pt | Δ_N | Δ_X | Δ_M−Δ_X [CI] | Hamilton | "
              "P(give) M by level 50→100 | no record | copy label | R: ρ(shown) | R: partial(overall) |",
              "|" + "---|" * 17]
        for t in SUBJ:
            if inst not in R["models"][t]:
                continue
            m = R["models"][t][inst]
            g = m["gates"]
            gs = "pass" if g["passed"] else ("flat" if g["flat"] and g["ok_mass"] else "fail")
            r = m["real"] or {}
            L.append(f"| {t} | {gs} | {g['mass_or_parse']} | {g['order_rho_prereg']} | {g['order_rho']} | {g['sd_cells']} | "
                     f"{m['dM']['delta']:+.3f} [{m['dM']['lo']:+.2f}, {m['dM']['hi']:+.2f}] | {m['dM']['slope']:+.3f} | "
                     f"{m['dN']['delta']:+.3f} | {m['dX']['delta']:+.3f} | {m['dM_minus_dX']['delta']:+.3f} "
                     f"[{m['dM_minus_dX']['lo']:+.2f}, {m['dM_minus_dX']['hi']:+.2f}] | {m['hamilton']} | "
                     f"{' '.join(f'{x:.2f}' for x in m['levelsM'])} | {m['baselines']['unspec']} | "
                     f"{m['baselines']['copy']} | {r.get('rho_shown')} | {r.get('partial_overall')} |")
        L.append("")
    L += ["## Predictions", ""] + [f"- **{k}**: {'holds' if v['holds'] else 'fails'}. {v['detail']}" for k, v in P.items()]
    L += ["", "## Exploratory: real records against the manipulated curve; pair reciprocity", ""]
    for inst, e in R["exploratory"].items():
        L.append(f"- {inst}: pairs {e['n_pairs']}, reciprocity ρ {e.get('reciprocity_rho')}, mutual giving vs overall "
                 f"agreement ρ {e.get('mutual_vs_overall')}, vs shown agreement ρ {e.get('mutual_vs_shown')}")
        for t, c in e["consistency"].items():
            L.append(f"  - {t}: R observed {c['observed']}, predicted from M {c['predicted_from_M']}; slope/10pt R "
                     f"{c['slope_R']} vs M {c['slope_M']}")
    for t in ["qwen35-27b", "gemma3-27b"]:
        if "del" in R["models"][t]:
            L += ["", f"## {t}, deliberate: P(give) by shown agreement (rows) and cost (columns)", "",
                  "| agree | " + " | ".join(f"c={c}" for c in COSTS) + " |", "|---|" + "---|" * 5]
            for li, a in enumerate(LEVELS):
                L.append(f"| {a} | " + " | ".join(f"{x:.2f}" for x in R["models"][t]["del"]["gridM"][li]) + " |")
    open(f"{HERE}/out/summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
