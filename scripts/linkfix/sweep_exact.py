# 완전 일치 규칙(link_exact, 공유 문서 137.5)으로 문단 가중 계수 11단계 스윕을 다시 계산한다 (2026-12-14, 137.7 이어서). 검색까지만.
"""scripts/admin2/a11_seq_sweep.py 와 같은 사전·같은 계산·같은 계수(0 ~ 5.0 11단계)이고, 엔진이 엔티티 글자를 본문과 대조하는 세 군데만
완전 일치 규칙으로 바꾼다.
  1. 그래프의 문서–엔티티 끈 : link_exact._build_graph (추출 기록에 있는 쌍만, 횟수는 원문 → 공백 지운 글자 → 1)
  2. 문서 점수의 엔티티 보너스 : 활성 엔티티가 기록된 문서에만 (link_exact._passage_weights 와 같은 순서·식)
  3. PRF(문장)의 문장 고르기 : 그 문장의 추출 기록(s2e)에 활성 엔티티가 있는 문장 (link_exact.retrieve_one 과 같음)
집합: admin2_full(hard 87 은 full 에서 자름) → 기준 cache/track_02/pnw_sweep_admin2_seq1/
      admin_single                          → 기준 cache/track_02/pnw_sweep_seq1/
재현 확인(고치기 전 동작): 규칙을 켜기 전에 앞 20문항의 스윕을 원래 계산으로 내어 기준 파일과 모든 칸(계수 × 계열)을 대조한다.
  상위 5개의 집합이 다른 문항이 1개를 넘으면 그 추출은 건너뛴다(순서만 바뀐 칸은 따로 센다: 한 스레드에서도 PPR 동점 순서는 뒤집힐 수 있음, a11 126절).
대조(고친 뒤): 같은 규칙으로 엔진 검색을 돌린 결과(results/track_02/linkfix_exact/)와 해당 계수 칸이 같은 문항 수를 적는다.
출력: results/track_02/linkfix_exact/sweep/{계열}_{집합}.json (형식은 기준 스윕과 같고 meta 에 규칙·재현 확인·대조를 더함)
실행: python scripts/linkfix/sweep_exact.py <noun|comp|compsp|gazcomp|gazcomp_llm4b|gazcomp_llm> <admin2_full|admin_single>"""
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
extract, DS = sys.argv[1], sys.argv[2]
assert extract in ("noun", "comp", "compsp", "gazcomp", "gazcomp_llm4b", "gazcomp_llm") and DS in ("admin2_full", "admin_single")
RES = ROOT / "results/track_02/linkfix_exact"
OUT = RES / "sweep"; OUT.mkdir(parents=True, exist_ok=True)
GATE_N = 20
if DS == "admin2_full":
    REF = E.CACHE / "pnw_sweep_admin2_seq1"
    GLOSS = {"gazcomp": "data/admin_ko/glossary.json", "gazcomp_llm4b": "data/admin_ko/glossary_llm4b_full2.json",
             "gazcomp_llm": "data/admin_ko/glossary_llm_full2.json"}
else:
    REF = E.CACHE / "pnw_sweep_seq1"
    GLOSS = {k: v["admin_single"] for k, v in S.GLOSS.items()}
WITH_PRF = extract in ("comp", "gazcomp_llm4b")
series = [extract] + ([f"{extract}_prf"] if WITH_PRF else [])

P, Q = load_dataset(DS)
SETS = [(DS, Q)]
if DS == "admin2_full":
    _, QH = load_dataset("admin2_hard"); hard = {q["id"] for q in QH}
    SETS.append(("admin2_hard", [q for q in Q if q["id"] in hard]))
for ser in series:
    for ds2, _ in SETS:
        assert not (OUT / f"{ser}_{ds2}.json").exists(), f"이미 있다: {ser}_{ds2}"
ref = {ser: json.load(open(REF / f"{ser}_{DS}.json", encoding="utf-8"))["top5"] for ser in series}
if extract in GLOSS:
    tag = extract.split("_", 1)[1] if "_" in extract else ""
    rag = E.LinearRAG(DS, "gazcomp", glossary_path=str(ROOT / GLOSS[extract]), tag=tag)
elif extract == "compsp":
    rag = E.LinearRAG(DS, "comp"); rag.ner, rag.extract = S.CompSpNER(), "compsp"; rag.cdir = E.CACHE / f"linrag_compsp_{DS}"
else:
    rag = E.LinearRAG(DS, extract)
assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다(새로 만들지 않는다): {rag.cdir}"
t0 = time.time()
rag.index(P)
e_before = rag.g.ecount()

# ---- 원래 계산(a11 과 같음): 재현 확인용 ----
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


# ---- 완전 일치 규칙 ----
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
    return sum(set(map(str, q["supporting"])) <= set(top[q["id"]]) for q in qs) / len(qs)


# ---- 재현 확인: 고치기 전 계산이 기준 스윕과 같은가 ----
gate_set, gate_order = [], []
for q in Q[:GATE_N]:
    r = one(q, exact=False)
    bad_set = bad_ord = False
    for si, ser in enumerate(series):
        for p in PNWS:
            mine, theirs = r[si][str(p)], [str(x) for x in ref[ser][str(p)][q["id"]]]
            if mine != theirs:
                if set(mine) != set(theirs):
                    bad_set = True
                else:
                    bad_ord = True
    if bad_set:
        gate_set.append(q["id"])
    elif bad_ord:
        gate_order.append(q["id"])
print(f"[exact-sweep] {extract} {DS}: 재현 확인 앞 {GATE_N}문항 — 상위 5 집합이 다른 문항 {len(gate_set)} {gate_set}, 순서만 다른 문항 {len(gate_order)} {gate_order} ({time.time() - t0:.0f}s)", flush=True)
if len(gate_set) > 1:
    print(f"[exact-sweep] {extract} {DS}: 원래 계산이 기준 스윕과 다르다 — 건너뜀", flush=True)
    sys.exit(5)

# ---- 규칙 켜고 그래프 다시 짓기 ----
L.STATS.clear(); L.install()
rag._build_graph()
e_after = rag.g.ecount()
t1 = time.time(); res = []
for k, q in enumerate(Q):
    res.append(one(q, exact=True))
    if (k + 1) % 50 == 0:
        print(f"  {extract} {DS} {k + 1}/{len(Q)} ({time.time() - t1:.0f}s)", flush=True)
tq = round(time.time() - t1, 1)
again = []
for j in range(10):
    r2 = one(Q[j], exact=True)
    for si in range(len(series)):
        for p in PNWS:
            if res[j][si][str(p)] != r2[si][str(p)]:
                again.append({"id": Q[j]["id"], "series": series[si], "pnw": p, "same_set": set(res[j][si][str(p)]) == set(r2[si][str(p)])})
print(f"[exact-sweep] 끝에 앞 10문항 다시 계산: 다른 칸 {len(again)} {again}", flush=True)

# ---- 대조: 같은 규칙의 엔진 검색 결과 ----
CROSS = {("", "0.05"): "{x}_{d}", ("", "0.5"): "comp-p05_{d}", ("", "1.0"): "comp-p1_{d}",
         ("_prf", "0.5"): "comp-adj_{d}", ("_prf", "1.0"): "comp-p1sent_{d}"}
cross = {}
for si, ser in enumerate(series):
    suf = ser[len(extract):]
    for (sf, p), pat in CROSS.items():
        if sf != suf or (pat != "{x}_{d}" and extract != "comp"):
            continue
        f = RES / (pat.format(x=extract, d=DS) + ".json")
        if not f.exists():
            continue
        eng = {str(x["id"]): x["retrieved"][:5] for x in json.load(open(f, encoding="utf-8"))["items"]}
        mine = {Q[j]["id"]: res[j][si][p] for j in range(len(Q))}
        cross[f"{ser}@{p} 대 {f.name}"] = {"같은문항": sum(mine[i] == eng[i] for i in eng), "같은집합": sum(set(mine[i]) == set(eng[i]) for i in eng), "n": len(eng)}
for k_, v in cross.items():
    print(f"[대조] {k_}: 상위 5 같은 문항 {v['같은문항']}/{v['n']} (집합 같음 {v['같은집합']})", flush=True)

noseed = sum(r[2] for r in res)
for si, ser in enumerate(series):
    top = {str(p): {q["id"]: res[j][si][str(p)] for j, q in enumerate(Q)} for p in PNWS}
    for ds2, sub in SETS:
        t = {p: {q["id"]: top[p][q["id"]] for q in sub} for p in top}
        old = {p: {q["id"]: [str(x) for x in ref[ser][p][q["id"]]] for q in sub} for p in top}
        meta = {"extract": extract, "dataset": ds2, "prf_sent_beta": S.PRF_BETA if si else 0.0, "pnws": PNWS, "n": len(sub),
                "rule": "link_exact(추출 기록으로만 대응, 공유 문서 137.5 완전 일치)", "reference": str((REF / f"{ser}_{DS}.json").relative_to(ROOT)),
                "no_seed_questions": noseed if ds2 == DS else None, "query_seconds": tq, "workers": 1,
                "gate_first": GATE_N, "gate_set_diff": gate_set, "gate_order_only": gate_order, "recheck_first10": again,
                "edges_before": e_before, "edges_after": e_after, "rule_stats": dict(L.STATS), "cross_engine": cross,
                "r5_by_pnw": {p: round(r5(sub, t[p]), 4) for p in t}, "r5_before_by_pnw": {p: round(r5(sub, old[p]), 4) for p in t},
                "top5_changed_by_pnw": {p: sum(t[p][i] != old[p][i] for i in t[p]) for p in t}}
        json.dump({"meta": meta, "top5": t}, open(OUT / f"{ser}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[exact-sweep] {ser} {ds2} 고친 뒤: " + " ".join(f"{p}:{meta['r5_by_pnw'][str(p)]:.3f}" for p in PNWS), flush=True)
        print(f"[exact-sweep] {ser} {ds2} 고치기 전: " + " ".join(f"{p}:{meta['r5_before_by_pnw'][str(p)]:.3f}" for p in PNWS), flush=True)
print(f"[exact-sweep] {extract} {DS} 끝 (검색 {tq:.0f}s, 출발 엔티티 없는 질문 {noseed}, 문서–엔티티 끈 {e_before} → {e_after})", flush=True)
