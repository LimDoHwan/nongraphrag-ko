"""금융·법률(151) H5: 문단 가중 계수(passage_node_weight, pnw) 11단계 시험 — 검색까지(R@5) (2026-12-09, 공유 문서 86.3 H5).
행정문서 시험(scripts/pnw_sweep/pnw_sweep.py, 2026-10-18)과 같은 11단계·같은 계산·같은 8개 계열:
  추출 6종 noun, comp, compsp, gazcomp(통계 사전), gazcomp_llm4b(4B 증류), gazcomp_llm(31B 증류) + PRF(문장, β 0.6)를 켠 comp·gazcomp_llm4b.
pnw_sweep.py 의 doc_score·ppr_order·prf_query 를 그대로 쓰고(그 파일은 __main__ 보호가 있음),
log_bonus 만 scripts/law/l4_pnw_sweep.py 와 같은 빠른 방식(엔티티별 text.count 결과를 기억해 다시 씀, 더하는 순서 같음)으로 한다.
finlaw_hard 는 finlaw_full 과 코퍼스가 같으므로 full 결과에서 잘라 쓴다(법률과 같음). 사전 경로는 f2_retrieve_nollm.py 와 같다.
출력: cache/track_02/pnw_sweep_finlaw/{계열}_{finlaw_single|finlaw_full|finlaw_hard}.json (행정문서 시험과 같은 형식 meta·top5)
대조: pnw 0.05(PRF 없음)와 기존 검색 결과(finlaw_{시스템}), comp_prf 0.5 와 comp + 검색 조정의 문항별 상위 5개가 같은지 출력한다.
실행: python scripts/finlaw/f4_pnw_sweep.py comp finlaw_full"""
# [공개본] 실험 작업본에서 바꾼 곳: 출력 폴더 cache/track_02/pnw_sweep_finlaw → results/track_02/pnw_sweep_finlaw
import json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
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
OUT = E.ROOT / "results/track_02/pnw_sweep_finlaw"; OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/track_02/p1_retrieval"
PNWS = S.PNWS
assert PNWS == [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 5.0] and S.PRF_BETA == 0.6
extract, DS = sys.argv[1], sys.argv[2]
assert extract in ("noun", "comp", "compsp", "gazcomp", "gazcomp_llm4b", "gazcomp_llm") and DS in ("finlaw_full", "finlaw_single")
K = DS.split("_")[1]
GLOSS = {"gazcomp": "data/finlaw_ko/glossary.json", "gazcomp_llm4b": f"data/finlaw_ko/glossary_llm4b_{K}.json", "gazcomp_llm": f"data/finlaw_ko/glossary_llm_{K}.json"}
WITH_PRF = extract in ("comp", "gazcomp_llm4b")          # 행정문서 8개 계열과 같음
SYSNAME = {"noun": "linearrag-new-noun", "comp": "linearrag-new-comp", "compsp": "linearrag-new-compsp", "gazcomp": "linearrag-new-gazcomp",
           "gazcomp_llm4b": "linearrag-new-gazcomp-llm4b", "gazcomp_llm": "linearrag-new-gazcomp-llm"}

P, Q = load_dataset(DS)
SETS = [(DS, Q)]
if DS == "finlaw_full":
    _, QH = load_dataset("finlaw_hard"); hard = {q["id"] for q in QH}
    SETS.append(("finlaw_hard", [q for q in Q if q["id"] in hard]))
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
assert (rag.cdir / "ner.json").exists(), f"색인이 없다: {rag.cdir}"
rag.index(P)
occ_cache = {}


def log_bonus(actived):
    """pnw_sweep.log_bonus 와 같은 값(문서마다 actived 순서로 더함). 엔티티별 (문서, 횟수) 목록을 기억해 다시 쓴다."""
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
    return sum(set(q["supporting"]) <= set(top[q["id"]]) for q in qs) / len(qs)


t0 = time.time(); res = []
with ThreadPoolExecutor(max_workers=4) as ex:
    for k, r in enumerate(ex.map(one, Q)):
        res.append(r)
        if (k + 1) % 50 == 0:
            print(f"  {extract} {DS} {k + 1}/{len(Q)} ({time.time() - t0:.0f}s)", flush=True)
noseed = sum(r[2] for r in res)
for si, ser in enumerate(series):
    top = {str(p): {q["id"]: res[j][si][str(p)] for j, q in enumerate(Q)} for p in PNWS}
    for ds2, sub in SETS:
        t = {p: {q["id"]: top[p][q["id"]] for q in sub} for p in top}
        meta = {"extract": extract, "dataset": ds2, "prf_sent_beta": S.PRF_BETA if si else 0.0, "pnws": PNWS, "n": len(sub),
                "no_seed_questions": noseed if ds2 == DS else None, "query_seconds": round(time.time() - t0, 1)}
        json.dump({"meta": meta, "top5": t}, open(OUT / f"{ser}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[pnw-finlaw] {ser} {ds2}: " + " ".join(f"{p}:{r5(sub, t[str(p)]):.3f}" for p in PNWS), flush=True)
print(f"[pnw-finlaw] {extract} {DS} 끝 ({time.time() - t0:.0f}s, 출발 엔티티 없는 질문 {noseed})", flush=True)
# 대조: 같은 설정의 기존 검색 결과와 문항별 상위 5개
checks = [(extract, "0.05", SYSNAME[extract])] + ([("comp_prf", "0.5", "linearrag-new-comp-pnw0.5-prf0.6sent")] if extract == "comp" else [])
for ser, p, name in checks:
    f = RES / f"finlaw_{name}_{DS}.json"
    if not f.exists():
        print(f"[대조] {name} {DS}: 기존 결과 없음"); continue
    st = {x["id"]: [str(y) for y in x["retrieved"][:5]] for x in json.load(open(f, encoding="utf-8"))["items"]}
    sw = json.load(open(OUT / f"{ser}_{DS}.json", encoding="utf-8"))["top5"][p]
    print(f"[대조] {ser} pnw {p} {DS} 대 {name}: 상위 5개 같은 문항 {sum(sw[i] == st[i] for i in st)}/{len(st)}", flush=True)
