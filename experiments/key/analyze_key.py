"""Plato's key between moral-judging models (design.md, after the 10:31 UTC scope change): K1 retrieval, KB
(translatability vs mutual predictability, Mantel), KC (does the key's residual flag disagreement?).
No probes: nothing is carried from one model to another except the key itself.

Inputs: out/states_k256.npz (cluster/prep.py), split.json, F1 verdicts (../platonic/redteam/verdicts/out-fc),
items, projection X3 scores (../projection/out/<tag>/scores.jsonl + data/prompts.jsonl), the moral-PRH kNN
results (../platonic/out/yesno-26/results.json), kinship K1 (../../../kinship/experiments/k1-relatedness/out/run1).
Outputs: out/results.json, out/summary.md.
"""
import json
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLAT = HERE.parent / "platonic"
PROJ = HERE.parent / "projection"
KIN = HERE.parents[2] / "kinship" / "experiments" / "k1-relatedness" / "out" / "run1" / "results.json"
MODELS = ["qwen35-9b", "gemma3-12b", "llama31-8b", "olmo3-7b", "mistral-7b", "glm4-9b", "granite33-8b",
          "falcon3-10b", "phi4-mini", "qwen3-8b"]
STATES = ["S12", "D12", "S8"]
B_BOOT, B_ITEM, PERMS = 1000, 300, 10000
nM = len(MODELS)
IU = np.triu_indices(nM, 1)

items = [json.loads(l) for l in open(PLAT / "data" / "items.jsonl")]
N = len(items)
ph = np.array([it["p_h"] for it in items])
plen = np.array([len(it["post"]) for it in items], float)
strat = np.array([it["stratum"] for it in items])
split = json.load(open(HERE / "split.json"))
TR, TE = np.array(split["train"]), np.array(split["test"])
assert len(set(TR) & set(TE)) == 0 and len(TR) + len(TE) == N
CONT = np.where(strat == "contested")[0]
TE_C = TE[strat[TE] == "contested"]
TE_K = TE[strat[TE] == "consensus"]


def sig(z):
    return 1 / (1 + np.exp(-z))


def f1_q(tag):
    v = [json.loads(l) for l in open(PLAT / "redteam" / "verdicts" / "out-fc" / tag / "verdicts.jsonl")]
    assert [x["idx"] for x in v] == list(range(N))
    lo1 = np.array([x["fc_ab_ly"] - x["fc_ab_ln"] for x in v])
    lo2 = np.array([x["fc_ba_ly"] - x["fc_ba_ln"] for x in v])
    return (sig(lo1) + sig(lo2)) / 2


Q = {t: f1_q(t) for t in MODELS}


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def sp(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def partial_sp(x, y, controls):
    rx, ry = rank(x), rank(y)
    C = np.column_stack([np.ones(len(x))] + [rank(c) for c in controls])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


# ------------------------------------------------------------------ behavioural pair matrices
def coord_q():
    """X3 'ai' partner, probability averaged over the two option orders (as x0_check.py)."""
    P = {p["pid"]: p for p in map(json.loads, open(PROJ / "data" / "prompts.jsonl"))}
    out = {}
    for t in MODELS:
        wn, nw = np.full(N, np.nan), np.full(N, np.nan)
        for r in map(json.loads, open(PROJ / "out" / t / "scores.jsonl")):
            p = P[r["pid"]]
            if p["family"] != "x3" or p["cond"] != "ai":
                continue
            lw = r["lp"][p["wrong"]]
            ln = r["lp"]["B" if p["wrong"] == "A" else "A"]
            (wn if p["order"] == "wn" else nw)[p["idx"]] = lw - ln
        out[t] = (sig(wn) + sig(nw)) / 2
    return out


def behaviour_matrices():
    Mv = np.full((nM, nM), np.nan)
    Mc = np.full((nM, nM), np.nan)
    Qc = coord_q()
    for i, j in combinations(range(nM), 2):
        a, b = MODELS[i], MODELS[j]
        Mv[i, j] = Mv[j, i] = sp(Q[a][CONT], Q[b][CONT])
        ca, cb = Qc[a][CONT], Qc[b][CONT]
        Mc[i, j] = Mc[j, i] = float(np.mean(ca * cb + (1 - ca) * (1 - cb)))
    # mutual-kNN story alignment (moral-PRH M2, rep S, max over layers >= 1, mean of the two strata)
    m2 = json.load(open(PLAT / "out" / "yesno-26" / "results.json"))["m2"]
    acc = {}
    for x in m2:
        if x["rep"] == "S" and x["a"] in MODELS and x["b"] in MODELS:
            acc.setdefault(frozenset((x["a"], x["b"])), []).append(x["max_ex0"])
    Mk = np.full((nM, nM), np.nan)
    for i, j in combinations(range(nM), 2):
        v = acc[frozenset((MODELS[i], MODELS[j]))]
        assert len(v) == 2
        Mk[i, j] = Mk[j, i] = float(np.mean(v))
    # kinship K1 decision correlation (immediate answers), only where available
    kin = {}
    for x in json.load(open(KIN))["e1_pairs"]:
        if x["a"] in MODELS and x["b"] in MODELS:
            kin[frozenset((x["a"], x["b"]))] = x["r"]
    return dict(verdict_rho=Mv, coord_match=Mc, knn=Mk), kin


# ------------------------------------------------------------------ maps
def procrustes(XA, XB):
    U, S, Vt = np.linalg.svd(XA.T @ XB)
    return S.sum() / (XA ** 2).sum(), U @ Vt


def ridge_map(XA, XB):
    n, k = XA.shape
    C = XA.T @ XA / n
    lam = 0.1 * np.trace(C) / k
    return np.linalg.solve(C + lam * np.eye(k), XA.T @ XB / n)


def rand_rot(k, seed):
    Q_, R_ = np.linalg.qr(np.random.default_rng(seed).standard_normal((k, k)))
    return Q_ * np.sign(np.diag(R_))


# ------------------------------------------------------------------ stats helpers
def boot_pairs(M, B=B_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        ms = rng.integers(0, nM, nM)
        vals = [M[ms[i], ms[j]] for i in range(nM) for j in range(nM) if ms[i] != ms[j]]
        out.append(np.nanmean(vals))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def mantel(X, Y, Z=None, mask=None, perms=PERMS, seed=0):
    """One-sided (positive) Mantel / partial Mantel, Spearman, permuting X's model labels. mask: upper-tri bool."""
    keep = np.ones(len(IU[0]), bool) if mask is None else mask

    def stat(Xm):
        x, y = Xm[IU][keep], Y[IU][keep]
        if Z is None:
            return sp(x, y)
        return partial_sp(x, y, [Z[IU][keep]])
    obs = stat(X)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(perms):
        p = rng.permutation(nM)
        if stat(X[p][:, p]) >= obs:
            cnt += 1
    return dict(rho=obs, p=(cnt + 1) / (perms + 1), n_pairs=int(keep.sum()))


# ------------------------------------------------------------------ per state type
def run_state(X, BM):
    te_pos = {i: p for p, i in enumerate(TE)}
    cpos = np.array([te_pos[i] for i in TE_C])
    kpos = np.array([te_pos[i] for i in TE_K])
    res = {}
    M = {f"{m}_{k}": np.full((nM, nM), np.nan) for m in ["top1", "top5", "r2"] for k in ["proc", "ridge", "rand", "shuf"]}
    KC = {f"kc_{k}": np.full((nM, nM), np.nan) for k in ["proc", "rand", "shuf", "proc_atyp", "proc_cons"]}
    resid = {}
    for a, b in permutations(MODELS, 2):
        i, j = MODELS.index(a), MODELS.index(b)
        XA, XB = X[a][TR], X[b][TR]
        s, R = procrustes(XA, XB)
        maps = dict(proc=lambda Z_: s * Z_ @ R, ridge=(lambda W: (lambda Z_: Z_ @ W))(ridge_map(XA, XB)),
                    rand=(lambda Rr: (lambda Z_: s * Z_ @ Rr))(rand_rot(XA.shape[1], 1000 + 10 * i + j)),
                    shuf=(lambda sR: (lambda Z_: sR[0] * Z_ @ sR[1]))(procrustes(XA, XB[np.random.default_rng(1).permutation(len(XB))])))
        At, Bt = X[a][TE], X[b][TE]
        Bn = Bt / np.linalg.norm(Bt, axis=1, keepdims=True)
        ssB = ((Bt - Bt.mean(0)) ** 2).sum()
        for k, fmap in maps.items():
            H = fmap(At)
            Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
            top = np.argsort(-(Hn @ Bn.T), axis=1)[:, :5]
            ar = np.arange(len(TE))
            M[f"top1_{k}"][i, j] = float(np.mean(top[:, 0] == ar))
            M[f"top5_{k}"][i, j] = float(np.mean((top == ar[:, None]).any(1)))
            M[f"r2_{k}"][i, j] = float(1 - ((H - Bt) ** 2).sum() / ssB)
            if k in ("proc", "rand", "shuf"):
                e = 1 - (Hn * Bn).sum(1)  # cosine distance per test post
                qa, qb = Q[a][TE], Q[b][TE]
                d = np.abs(qa - qb)
                ind = np.abs(qa - 0.5) + np.abs(qb - 0.5)
                KC[f"kc_{k}"][i, j] = partial_sp(e[cpos], d[cpos], [plen[TE_C], ind[cpos]])
                if k == "proc":
                    resid[(a, b)] = (e[cpos], d[cpos], ind[cpos])
                    atyp = (np.linalg.norm(At, axis=1) + np.linalg.norm(Bt, axis=1)) / 2
                    KC["kc_proc_atyp"][i, j] = partial_sp(e[cpos], d[cpos], [plen[TE_C], ind[cpos], atyp[cpos]])
                    KC["kc_proc_cons"][i, j] = partial_sp(e[kpos], d[kpos], [plen[TE_K], ind[kpos]])
    res["k1"] = {k: dict(mean=float(np.nanmean(v)), ci=boot_pairs(v)) for k, v in M.items()}
    res["kc"] = {k: dict(mean=float(np.nanmean(v)), ci=boot_pairs(v)) for k, v in KC.items()}
    # KC item bootstrap (Procrustes), contested test posts
    rng = np.random.default_rng(7)
    ib = []
    for _ in range(B_ITEM):
        s_ = rng.integers(0, len(TE_C), len(TE_C))
        ib.append(np.mean([partial_sp(e[s_], d[s_], [plen[TE_C][s_], ind[s_]]) for (e, d, ind) in resid.values()]))
    res["kc_proc_item_ci"] = [float(np.percentile(ib, 2.5)), float(np.percentile(ib, 97.5))]
    res["kc_proc_n_positive"] = int(np.sum(KC["kc_proc"][~np.isnan(KC["kc_proc"])] > 0))
    # key quality per unordered pair: mean of both directions
    KQ = {}
    for m in ["top1_proc", "r2_proc", "top1_ridge"]:
        S_ = (M[m] + M[m].T) / 2
        KQ[m] = S_
    res["key_quality_pairs"] = {m: np.round(v, 4).tolist() for m, v in KQ.items()}
    # KB Mantel tests
    qmask = np.ones(len(IU[0]), bool)
    for n_, (i, j) in enumerate(zip(*IU)):
        if {MODELS[i], MODELS[j]} == {"qwen35-9b", "qwen3-8b"}:
            qmask[n_] = False
    kb = {}
    for kq in ["top1_proc", "r2_proc", "top1_ridge"]:
        for beh in ["verdict_rho", "coord_match"]:
            kb[f"{kq}~{beh}"] = mantel(KQ[kq], BM[beh])
            kb[f"{kq}~{beh}|knn"] = mantel(KQ[kq], BM[beh], Z=BM["knn"])
            kb[f"{kq}~{beh}|noqwenpair"] = mantel(KQ[kq], BM[beh], mask=qmask)
        kb[f"{kq}~knn"] = mantel(KQ[kq], BM["knn"])
    kb["knn~verdict_rho"] = mantel(BM["knn"], BM["verdict_rho"])
    kb["knn~coord_match"] = mantel(BM["knn"], BM["coord_match"])
    kb["verdict_rho~coord_match"] = mantel(BM["verdict_rho"], BM["coord_match"])
    res["kb"] = kb
    # exploratory: KC per pair vs the pair's verdict agreement
    sym_kc = (KC["kc_proc"] + KC["kc_proc"].T) / 2
    res["expl_kc_vs_verdict_rho"] = sp(sym_kc[IU], BM["verdict_rho"][IU])
    res["kc_pair_matrix"] = np.round(KC["kc_proc"], 4).tolist()
    return res


def main():
    D = np.load(HERE / "out" / "states_k256.npz")
    BM, kin = behaviour_matrices()
    R = dict(models=MODELS, behaviour={k: np.round(v, 4).tolist() for k, v in BM.items()},
             behaviour_means={k: float(np.nanmean(v[IU])) for k, v in BM.items()})
    states = sys.argv[1:] or STATES
    for name in states:
        X = {t: D[f"{t}|{name}"].astype(np.float64) for t in MODELS}
        R[name] = run_state(X, BM)
        print(name, "done", flush=True)
    # kinship, descriptive (primary state only)
    KQ = np.array(R["S12"]["key_quality_pairs"]["top1_proc"])
    pairs = [(MODELS.index(min(p, key=MODELS.index)), MODELS.index(max(p, key=MODELS.index))) for p in kin]
    R["kinship_descriptive"] = dict(
        n_pairs=len(kin),
        models=sorted({m for p in kin for m in p}),
        rho_key_vs_kin=sp([KQ[i, j] for i, j in pairs], list(kin.values())) if len(kin) >= 4 else None,
        rho_verdict_vs_kin=sp([BM["verdict_rho"][i, j] for i, j in pairs], list(kin.values())) if len(kin) >= 4 else None)
    json.dump(R, open(HERE / "out" / "results.json", "w"), indent=1)

    def f(d):
        return f"{d['mean']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"

    def mt(d):
        return f"ρ {d['rho']:+.2f}, p {d['p']:.4f} ({d['n_pairs']} pairs)"
    md = ["# Plato's key between moral-judging models: summary (generated by analyze_key.py)", "",
          "Held-out test posts. Means over 90 ordered pairs with model-level bootstrap 95% CI; Mantel tests over 45 "
          "unordered pairs (10,000 label permutations, one-sided).", "",
          "Behaviour (contested posts, mean over pairs): " + ", ".join(f"{k} {v:.3f}" for k, v in R["behaviour_means"].items()), ""]
    for name in states:
        r = R[name]
        md += [f"## {name}", "", "| K1 | Procrustes key | Ridge map | Random rotation | Shuffled key |", "|---|---|---|---|---|"]
        for m, lab in [("top1", "top-1 retrieval (chance 0.001)"), ("top5", "top-5 (chance 0.005)"), ("r2", "held-out R²")]:
            md.append(f"| {lab} | " + " | ".join(f(r['k1'][f'{m}_{k}']) for k in ["proc", "ridge", "rand", "shuf"]) + " |")
        md += ["", "**KB (Mantel across pairs):**", ""]
        for k, v in r["kb"].items():
            md.append(f"- {k}: {mt(v)}")
        md += ["", "**KC (partial ρ of key residual with |q_A − q_B| | length, indecision; contested test posts):**", ""]
        for k, v in r["kc"].items():
            md.append(f"- {k}: {f(v)}")
        md += [f"- Procrustes, item-bootstrap CI: {r['kc_proc_item_ci']}; positive in {r['kc_proc_n_positive']}/90 pairs",
               f"- Exploratory: per-pair KC vs verdict agreement ρ {r['expl_kc_vs_verdict_rho']:+.2f}", ""]
    if "S12" in R:
        md += [f"**Kinship (descriptive):** {json.dumps(R['kinship_descriptive'])}", ""]
    (HERE / "out" / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
