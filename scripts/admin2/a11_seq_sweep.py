# [admin2] 한 스레드 H4 스윕(2026-12-12, 공유 문서 120.1-3·122절). a4_pnw_sweep.py(4스레드)와 계산은 같고 질문을 하나씩 차례로 처리한다.
"""문단 가중 계수 11단계 스윕을 한 스레드로 다시 계산한다(검색까지).
  admin2_full : a4_pnw_sweep.py 와 같은 사전·같은 계산(hard 는 full 에서 자름) → cache/track_02/pnw_sweep_admin2_seq1/
  admin_single: scripts/pnw_sweep/pnw_sweep.py(2026-10-18, 원래도 한 스레드)와 같은 사전·같은 계산 → cache/track_02/pnw_sweep_seq1/
8개 계열 = noun, comp, comp_prf, compsp, gazcomp, gazcomp_llm4b, gazcomp_llm4b_prf, gazcomp_llm (PRF 는 문장 단위, β 0.6). 한 번의 실행이 한 추출의
계열 하나(PRF 없는 것)나 둘(comp, gazcomp_llm4b 는 PRF 계열도)을 낸다.
log_bonus 는 fast_pw 와 같은 (문서, 횟수) 목록 방식(값과 더하는 순서가 원래와 같음).
재현 확인: 앞 10문항을 마지막에 한 번 더 계산해 모든 계수의 상위 5개가 같은지 적는다.
대조: 기존 스윕 파일(4스레드 admin2, 10-18 admin_single)과 계수별로 상위 5개가 다른 문항 수, 그리고 admin2 는 pnw 0.05 와 한 스레드 본 검색(a10)이 같은지.
실행: python scripts/admin2/a11_seq_sweep.py <추출> <admin2_full|admin_single>"""
import json, math, os, sys, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/pnw_sweep"))
import numpy as np
import torch
torch.set_num_threads(4)
import pnw_sweep as S                                  # noqa: E402  (모듈 수준에서 메모리 감시만 띄우고 실행은 하지 않음)
import src.track_02.linearrag.engine as E              # noqa: E402
from src.track_02.common.datasets import load_dataset  # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
PNWS = S.PNWS
assert PNWS == [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 5.0] and S.PRF_BETA == 0.6
extract, DS = sys.argv[1], sys.argv[2]
assert extract in ("noun", "comp", "compsp", "gazcomp", "gazcomp_llm4b", "gazcomp_llm") and DS in ("admin2_full", "admin_single")
if DS == "admin2_full":
    OUT, OLD = E.CACHE / "pnw_sweep_admin2_seq1", E.CACHE / "pnw_sweep_admin2"
    GLOSS = {"gazcomp": "data/admin_ko/glossary.json", "gazcomp_llm4b": "data/admin_ko/glossary_llm4b_full2.json",
             "gazcomp_llm": "data/admin_ko/glossary_llm_full2.json"}
else:
    OUT, OLD = E.CACHE / "pnw_sweep_seq1", E.CACHE / "pnw_sweep"
    GLOSS = {k: v["admin_single"] for k, v in S.GLOSS.items()}
OUT.mkdir(parents=True, exist_ok=True)
WITH_PRF = extract in ("comp", "gazcomp_llm4b")
SYSNAME = {"noun": "linearrag-new-noun", "comp": "linearrag-new-comp", "compsp": "linearrag-new-compsp", "gazcomp": "linearrag-new-gazcomp",
           "gazcomp_llm4b": "linearrag-new-gazcomp-llm4b", "gazcomp_llm": "linearrag-new-gazcomp-llm"}

P, Q = load_dataset(DS)
SETS = [(DS, Q)]
if DS == "admin2_full":
    _, QH = load_dataset("admin2_hard"); hard = {q["id"] for q in QH}
    SETS.append(("admin2_hard", [q for q in Q if q["id"] in hard]))
series = [extract] + ([f"{extract}_prf"] if WITH_PRF else [])
for ser in series:
    for ds2, _ in SETS:
        assert not (OUT / f"{ser}_{ds2}.json").exists(), f"이미 있다: {ser}_{ds2}"
if extract in GLOSS:
    tag = extract.split("_", 1)[1] if "_" in extract else ""
    rag = E.LinearRAG(DS, "gazcomp", glossary_path=str(ROOT / GLOSS[extract]), tag=tag)
elif extract == "compsp":
    rag = E.LinearRAG(DS, "comp"); rag.ner, rag.extract = S.CompSpNER(), "compsp"; rag.cdir = E.CACHE / f"linrag_compsp_{DS}"
else:
    rag = E.LinearRAG(DS, extract)
assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다(새로 만들지 않는다): {rag.cdir}"
rag.index(P)
occ_cache = {}


def log_bonus(actived):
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


def one(q):
    qv = np.asarray(rag.emb.encode(q["question"], batch_size=1), dtype=np.float32)
    seed_idx, seed_scores = rag._seed_entities(q["question"])
    if not seed_idx:
        dense = [str(rag.pid[i]) for i in np.argsort(-(rag.pemb @ qv))[:E.TOPK]]
        return {str(p): dense for p in PNWS}, {str(p): dense for p in PNWS}, True
    ent_w, actived = rag._activate(qv, seed_idx, seed_scores)
    logb = log_bonus(actived)
    score = S.doc_score(rag, qv, logb)
    sent_cache, a, b = {}, {}, {}
    for p in PNWS:
        order, _ = S.ppr_order(rag, ent_w, score, p)
        a[str(p)] = [str(rag.pid[i]) for i in order[:E.TOPK]]
        if WITH_PRF:
            qv2 = S.prf_query(rag, qv, order, actived, sent_cache)
            order2, _ = S.ppr_order(rag, ent_w, S.doc_score(rag, qv2, logb), p)
            b[str(p)] = [str(rag.pid[i]) for i in order2[:E.TOPK]]
    return a, b, False


def r5(qs, top):
    return sum(set(map(str, q["supporting"])) <= set(top[q["id"]]) for q in qs) / len(qs)


t0 = time.time(); res = []
for k, q in enumerate(Q):
    res.append(one(q))
    if (k + 1) % 50 == 0:
        print(f"  {extract} {DS} {k + 1}/{len(Q)} ({time.time() - t0:.0f}s)", flush=True)
tq = round(time.time() - t0, 1)
# 재현 확인(126절, 12-12 12:0x 변경): igraph PPR(prpack)은 한 스레드에서도 같은 입력에 대해 출력이 1e-16 수준으로 달라지므로,
# 점수가 사실상 같은 문단끼리는 순서가 뒤집힐 수 있다. 앞 10문항을 다시 계산해 다른 칸을 기록하고, PRF 없는 칸은 그 계수의 PPR 점수를
# 다시 내어 자리가 바뀐 문단끼리의 상대 점수 차이를 잰다. 1e-9 를 넘으면(동점이 아닌 차이) 멈춘다. 저장하는 값은 첫 계산이다.


def cell_scores(q, p):
    qv = np.asarray(rag.emb.encode(q["question"], batch_size=1), dtype=np.float32)
    si_, ss_ = rag._seed_entities(q["question"])
    ent_w, actived = rag._activate(qv, si_, ss_)
    score = S.doc_score(rag, qv, log_bonus(actived))
    pw = np.zeros(rag.g.vcount()); pw[rag.p_vidx] = score * p
    nw = ent_w + pw; reset = np.where((np.isnan(nw)) | (nw < 0), 0, nw)
    pr = rag.g.personalized_pagerank(damping=E.DAMPING, directed=False, weights="weight", reset=None if reset.sum() == 0 else reset, implementation="prpack")
    return {str(rag.pid[k]): pr[v] for k, v in enumerate(rag.p_vidx)}


recheck = []
for j in range(10):
    r2 = one(Q[j])
    for si in range(len(series)):
        for p in PNWS:
            A_, B_ = res[j][si][str(p)], r2[si][str(p)]
            if A_ == B_:
                continue
            rec = {"id": Q[j]["id"], "series": series[si], "pnw": p, "first": A_, "second": B_, "same_set": set(A_) == set(B_)}
            if si == 0:
                sc = cell_scores(Q[j], p)
                gaps = [abs(sc[a] - sc[b]) / max(abs(sc[a]), abs(sc[b]), 1e-300) for a, b in zip(A_, B_) if a != b]
                rec["max_rel_gap"] = max(gaps)
            recheck.append(rec)
print(f"[seq1-sweep] 재현 확인(앞 10문항): 다른 칸 {len(recheck)} " + "; ".join(f"{r['id']} {r['series']} {r['pnw']} (집합 {'같음' if r['same_set'] else '다름'}, 상대 차이 {r.get('max_rel_gap', 'PRF 칸')})" for r in recheck), flush=True)
big = [r for r in recheck if r.get("max_rel_gap", 0) > 1e-9]
assert not big, f"동점이 아닌 재계산 차이: {big}"
noseed = sum(r[2] for r in res)
for si, ser in enumerate(series):
    top = {str(p): {q["id"]: res[j][si][str(p)] for j, q in enumerate(Q)} for p in PNWS}
    for ds2, sub in SETS:
        t = {p: {q["id"]: top[p][q["id"]] for q in sub} for p in top}
        meta = {"extract": extract, "dataset": ds2, "prf_sent_beta": S.PRF_BETA if si else 0.0, "pnws": PNWS, "n": len(sub),
                "no_seed_questions": noseed if ds2 == DS else None, "query_seconds": tq, "workers": 1, "recheck_first10": recheck}
        of = OLD / f"{ser}_{ds2}.json"
        if of.exists():
            old = json.load(open(of, encoding="utf-8"))["top5"]
            meta["diff_from_old_by_pnw"] = {p: sum([str(x) for x in old[p][i]] != t[p][i] for i in t[p]) for p in t}
        json.dump({"meta": meta, "top5": t}, open(OUT / f"{ser}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[seq1-sweep] {ser} {ds2}: " + " ".join(f"{p}:{r5(sub, t[str(p)]):.3f}" for p in PNWS), flush=True)
        if "diff_from_old_by_pnw" in meta:
            print(f"[seq1-sweep] {ser} {ds2}: 기존 스윕과 상위 5개가 다른 문항(계수별) {meta['diff_from_old_by_pnw']}", flush=True)
print(f"[seq1-sweep] {extract} {DS} 끝 ({tq:.0f}s, 출발 엔티티 없는 질문 {noseed})", flush=True)
if DS == "admin2_full":
    for ser, p, name in [(extract, "0.05", SYSNAME[extract])] + ([("comp_prf", "0.5", "linearrag-new-comp-pnw0.5-prf0.6sent")] if extract == "comp" else []):
        f = ROOT / f"results/track_02/p1_retrieval_seq1/admin2_{name}_{DS}.json"
        if not f.exists():
            print(f"[대조] {name}: 한 스레드 본 검색 없음"); continue
        st = {x["id"]: x["retrieved"] for x in json.load(open(f, encoding="utf-8"))["items"]}
        sw = json.load(open(OUT / f"{ser}_{DS}.json", encoding="utf-8"))["top5"][p]
        print(f"[대조] {ser} pnw {p} 대 한 스레드 본 검색 {name}: 상위 5개 같은 문항 {sum(sw[i] == st[i] for i in st)}/{len(st)}", flush=True)
