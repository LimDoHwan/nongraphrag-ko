# 완전 일치 규칙(link_exact, 공유 문서 137.5)으로 금융·법률 문서와 판례의 문단 가중 계수 11단계 시험을 다시 계산한다 (2026-12-14, 139.3-2, 제4장 <표 33>). 검색까지만.
"""계산은 sweep_exact.py(행정)와 같다. 입력과 기준만 다르다.
  finlaw_single : 코퍼스 finlaw_single                 기준 cache/track_02/pnw_sweep_finlaw/{계열}_finlaw_single.json (scripts/finlaw/f4_pnw_sweep.py)
  finlaw_full   : 코퍼스 finlaw_full, hard 104 는 잘라 씀  기준 .../pnw_sweep_finlaw/{계열}_finlaw_full.json
  law           : 코퍼스 law_full 하나로 law_single 300·law_multi 422 를 함께, law_hard 260 은 law_multi 에서 자름
                  기준 cache/track_02/pnw_sweep_law/{계열}_{law_single|law_multi}.json (l4_pnw_sweep.py·l11_pnw_sweep8.py)
사전·추출기는 기준 스윕(f4·l11)과 같다(run_all.py 의 금융·법률·판례 설정과도 같음). compsp 는 pnw_sweep.CompSpNER.
재현 확인: 기준 스윕은 질문 4개를 동시에 처리한 실행이라 한 스레드 재현이 맞지 않을 수 있다. 규칙을 켜기 전에 첫 집합의 앞 20문항을 원래 계산으로 내어
  기준과 다른 문항 수를 적되, 건너뛰지 않는다(12-14 04:2x 사용자에게 말한 대로). "고치기 전" 값은 기준 스윕 값이다.
출력: results/track_02/linkfix_exact/sweep/{계열}_{집합}.json (sweep_exact.py 와 같은 형식)
실행: python scripts/linkfix/sweep_exact_corpora.py <noun|comp|compsp|gazcomp|gazcomp_llm4b|gazcomp_llm> <finlaw_single|finlaw_full|law>"""
import json, math, os, sys, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/pnw_sweep", ROOT / "scripts/linkfix"):
    sys.path.insert(0, str(p))
import numpy as np
import torch
torch.set_num_threads(4)
import pnw_sweep as S                                  # noqa: E402  (모듈 수준에서 메모리 감시(4GB)만 띄우고 실행은 하지 않음)
import src.track_02.linearrag.engine as E              # noqa: E402
import link_exact as L                                 # noqa: E402
from src.track_02.common.datasets import load_dataset  # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
PNWS = S.PNWS
assert PNWS == [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 5.0] and S.PRF_BETA == 0.6
extract, CORP = sys.argv[1], sys.argv[2]
assert extract in ("noun", "comp", "compsp", "gazcomp", "gazcomp_llm4b", "gazcomp_llm") and CORP in ("finlaw_single", "finlaw_full", "law")
OUT = ROOT / "results/track_02/linkfix_exact/sweep"; OUT.mkdir(parents=True, exist_ok=True)
GATE_N = 20
if CORP == "law":
    RAGDS, REF, G = "law_full", E.CACHE / "pnw_sweep_law", "data/law_ko/"
    GLOSS = {"gazcomp": G + "glossary.json", "gazcomp_llm4b": G + "glossary_llm4b.json", "gazcomp_llm": G + "glossary_llm.json"}
    QS, QM = load_dataset("law_single")[1], load_dataset("law_multi")[1]
    HARD = set(map(str, json.load(open(ROOT / "nongraphRAG-ko/data/law_ko/questions_law_hard_ids.json", encoding="utf-8")))); assert len(HARD) == 260
    SETS = [("law_single", QS, "law_single"), ("law_multi", QM, "law_multi"), ("law_hard", [q for q in QM if str(q["id"]) in HARD], "law_multi")]
else:
    K = CORP.split("_")[1]
    RAGDS, REF, G = CORP, E.CACHE / "pnw_sweep_finlaw", "data/finlaw_ko/"
    GLOSS = {"gazcomp": G + "glossary.json", "gazcomp_llm4b": G + f"glossary_llm4b_{K}.json", "gazcomp_llm": G + f"glossary_llm_{K}.json"}
    Q = load_dataset(CORP)[1]
    SETS = [(CORP, Q, CORP)]
    if CORP == "finlaw_full":
        h = {str(q["id"]) for q in load_dataset("finlaw_hard")[1]}
        SETS.append(("finlaw_hard", [q for q in Q if str(q["id"]) in h], "finlaw_full"))
P = load_dataset(RAGDS)[0]
WITH_PRF = extract in ("comp", "gazcomp_llm4b")
series = [extract] + ([f"{extract}_prf"] if WITH_PRF else [])
for ser in series:
    for ds2, _, _ in SETS:
        assert not (OUT / f"{ser}_{ds2}.json").exists(), f"이미 있다: {ser}_{ds2}"
ref = {(ser, rs): json.load(open(REF / f"{ser}_{rs}.json", encoding="utf-8"))["top5"] for ser in series for rs in {s[2] for s in SETS}}
if extract in GLOSS:
    tag = extract.split("_", 1)[1] if "_" in extract else ""
    rag = E.LinearRAG(RAGDS, "gazcomp", glossary_path=str(ROOT / GLOSS[extract]), tag=tag)
elif extract == "compsp":
    rag = E.LinearRAG(RAGDS, "comp"); rag.ner, rag.extract = S.CompSpNER(), "compsp"; rag.cdir = E.CACHE / f"linrag_compsp_{RAGDS}"
else:
    rag = E.LinearRAG(RAGDS, extract)
assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다(새로 만들지 않는다): {rag.cdir}"
t0 = time.time()
rag.index(P)
e_before = rag.g.ecount()
occ_cache = {}


def log_bonus_orig(actived):
    bonus = [0.0] * len(rag.passages)
    for ei, (sc, tier) in actived.items():
        lst = occ_cache.get(ei)
        if lst is None:
            e = rag.entities[ei]
            lst = [(pi, c) for pi, t in enumerate(rag.ptext) for c in (t.count(e),) if c > 0]
            occ_cache[ei] = lst
        div = tier if tier >= 1 else 1
        for pi, occ in lst:
            bonus[pi] += sc * math.log(1 + occ) / div
    return np.array([math.log(1 + b) for b in bonus], dtype=np.float32)


def log_bonus_exact(actived):
    bonus = [0.0] * len(rag.passages)
    for ei, (sc, tier) in actived.items():
        div = tier if tier >= 1 else 1
        for pi, occ in rag._rec_inv.get(ei, ()):
            bonus[pi] += sc * math.log(1 + occ) / div
    return np.array([math.log(1 + b) for b in bonus], dtype=np.float32)


def prf_query_exact(qv, lin_order, actived, sent_cache):
    """S.prf_query 와 같고, 문장 고르기만 문장의 추출 기록(s2e)으로 한다(link_exact.retrieve_one 과 같음)."""
    key = tuple(int(i) for i in lin_order[:3])
    if key not in sent_cache:
        sents, keys = [], []
        for pi in lin_order[:3]:
            for s in rag.ner.kiwi.split_into_sents(rag.ptext[pi]):
                st = s.text.strip()
                if len(st) >= 10:
                    sents.append(st); keys.append(s.text)
        se = None
        if sents:
            se = np.asarray(rag.emb.encode(sents, batch_size=64), dtype=np.float32)
            se = se / (np.linalg.norm(se, axis=1, keepdims=True) + 1e-9)
        sent_cache[key] = (sents, keys, se)
    sents, keys, se = sent_cache[key]
    ctx = None
    if sents:
        sim = se @ qv
        act = {rag.entities[ei] for ei in actived}
        idxs = []
        for i, (k, st) in enumerate(zip(keys, sents)):
            rec = rag.s2e.get(k, rag.s2e.get(st))
            L.STATS["PRF_문장"] = L.STATS.get("PRF_문장", 0) + 1
            if rec is None:
                L.STATS["PRF_기록없는문장"] = L.STATS.get("PRF_기록없는문장", 0) + 1
                continue
            if act & set(rec):
                idxs.append(i)
        if not idxs:
            idxs = list(range(len(sents)))
        idxs = sorted(idxs, key=lambda i: -sim[i])[:6]
        ctx = se[idxs].mean(axis=0)
    if ctx is None:
        ctx = rag.pemb[lin_order[:3]]
        ctx = (ctx / (np.linalg.norm(ctx, axis=1, keepdims=True) + 1e-9)).mean(axis=0)
    qv2 = qv + S.PRF_BETA * ctx
    return (qv2 / (np.linalg.norm(qv2) + 1e-9)).astype(np.float32)


def one(q, exact):
    qv = np.asarray(rag.emb.encode(q["question"], batch_size=1), dtype=np.float32)
    seed_idx, seed_scores = rag._seed_entities(q["question"])
    if not seed_idx:
        dense = [str(rag.pid[i]) for i in np.argsort(-(rag.pemb @ qv))[:E.TOPK]]
        return {str(p): dense for p in PNWS}, {str(p): dense for p in PNWS}, True
    ent_w, actived = rag._activate(qv, seed_idx, seed_scores)
    logb = log_bonus_exact(actived) if exact else log_bonus_orig(actived)
    score = S.doc_score(rag, qv, logb)
    sent_cache, a, b = {}, {}, {}
    for p in PNWS:
        order, _ = S.ppr_order(rag, ent_w, score, p)
        a[str(p)] = [str(rag.pid[i]) for i in order[:E.TOPK]]
        if WITH_PRF:
            qv2 = prf_query_exact(qv, order, actived, sent_cache) if exact else S.prf_query(rag, qv, order, actived, sent_cache)
            order2, _ = S.ppr_order(rag, ent_w, S.doc_score(rag, qv2, logb), p)
            b[str(p)] = [str(rag.pid[i]) for i in order2[:E.TOPK]]
    return a, b, False


def r5(qs, top):
    return sum(set(map(str, q["supporting"])) <= set(top[str(q["id"])]) for q in qs) / len(qs)


# ---- 재현 확인(기록만): 고치기 전 계산이 기준 스윕과 같은가 ----
first_set, first_q, first_ref = SETS[0]
gate_set, gate_order = [], []
for q in first_q[:GATE_N]:
    r = one(q, exact=False)
    bad_set = bad_ord = False
    for si, ser in enumerate(series):
        for p in PNWS:
            mine, theirs = r[si][str(p)], [str(x) for x in ref[(ser, first_ref)][str(p)][str(q["id"])]]
            if mine != theirs:
                bad_set |= set(mine) != set(theirs); bad_ord |= set(mine) == set(theirs)
    (gate_set if bad_set else gate_order if bad_ord else []).append(str(q["id"]))
print(f"[exact-sweep] {extract} {CORP}: 재현 확인 {first_set} 앞 {GATE_N}문항 — 상위 5 집합이 다른 문항 {len(gate_set)} {gate_set}, 순서만 다른 문항 {len(gate_order)} ({time.time() - t0:.0f}s) — 기록만 하고 진행", flush=True)

# ---- 규칙 켜고 그래프 다시 짓기 ----
L.STATS.clear(); L.install()
rag._build_graph()
e_after = rag.g.ecount()
t1 = time.time(); res = {}
allq = {str(q["id"]): q for _, qs, _ in SETS for q in qs}
for k, (qid, q) in enumerate(allq.items()):
    res[qid] = one(q, exact=True)
    if (k + 1) % 50 == 0:
        print(f"  {extract} {CORP} {k + 1}/{len(allq)} ({time.time() - t1:.0f}s)", flush=True)
tq = round(time.time() - t1, 1)
again = []
for qid in list(allq)[:10]:
    r2 = one(allq[qid], exact=True)
    for si in range(len(series)):
        for p in PNWS:
            if res[qid][si][str(p)] != r2[si][str(p)]:
                again.append({"id": qid, "series": series[si], "pnw": p, "same_set": set(res[qid][si][str(p)]) == set(r2[si][str(p)])})
print(f"[exact-sweep] 끝에 앞 10문항 다시 계산: 다른 칸 {len(again)} {again}", flush=True)
noseed = sum(r[2] for r in res.values())
for si, ser in enumerate(series):
    for ds2, sub, rs in SETS:
        t = {str(p): {str(q["id"]): res[str(q["id"])][si][str(p)] for q in sub} for p in PNWS}
        old = {str(p): {str(q["id"]): [str(x) for x in ref[(ser, rs)][str(p)][str(q["id"])]] for q in sub} for p in PNWS}
        meta = {"extract": extract, "dataset": ds2, "prf_sent_beta": S.PRF_BETA if si else 0.0, "pnws": PNWS, "n": len(sub),
                "rule": "link_exact(추출 기록으로만 대응, 공유 문서 137.5 완전 일치)", "reference": str((REF / f"{ser}_{rs}.json").relative_to(ROOT)) + ("" if rs == ds2 else " (잘라 씀)"),
                "no_seed_questions": noseed, "query_seconds": tq, "workers": 1,
                "gate_first": GATE_N, "gate_set": first_set, "gate_set_diff": gate_set, "gate_order_only": gate_order, "recheck_first10": again,
                "edges_before": e_before, "edges_after": e_after, "rule_stats": dict(L.STATS),
                "r5_by_pnw": {p: round(r5(sub, t[p]), 4) for p in t}, "r5_before_by_pnw": {p: round(r5(sub, old[p]), 4) for p in t},
                "top5_changed_by_pnw": {p: sum(t[p][i] != old[p][i] for i in t[p]) for p in t}}
        json.dump({"meta": meta, "top5": t}, open(OUT / f"{ser}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[exact-sweep] {ser} {ds2} 고친 뒤: " + " ".join(f"{p}:{meta['r5_by_pnw'][str(p)]:.3f}" for p in PNWS), flush=True)
        print(f"[exact-sweep] {ser} {ds2} 고치기 전: " + " ".join(f"{p}:{meta['r5_before_by_pnw'][str(p)]:.3f}" for p in PNWS), flush=True)
print(f"[exact-sweep] {extract} {CORP} 끝 (검색 {tq:.0f}s, 출발 엔티티 없는 질문 {noseed}, 문서–엔티티 끈 {e_before} → {e_after})", flush=True)
