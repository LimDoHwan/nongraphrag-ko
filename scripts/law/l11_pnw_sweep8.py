"""판례: 문단 가중 계수(passage_node_weight, pnw) 11단계 시험을 행정문서·금융·법률과 같은 여덟 계열로 맞춘다 (2026-12-10 사용자 요청, 검색까지 R@5).
여덟 계열: noun, comp, compsp, gazcomp(통계 사전), gazcomp_llm4b(4B 증류), gazcomp_llm(31B 증류), comp_prf, gazcomp_llm4b_prf (PRF = 질문 확장 β 0.6 문장 단위).
- comp·comp_prf 는 12-09 에 scripts/law/l4_pnw_sweep.py 로 이미 돌린 결과(cache/track_02/pnw_sweep_law/comp*_*.json)를 그대로 쓴다. 이 스크립트는 나머지 여섯 계열을 돌린다.
- 계산은 scripts/finlaw/f4_pnw_sweep.py 와 같다(pnw_sweep.py 의 doc_score·ppr_order·prf_query, 빠른 log_bonus). 입력만 판례로 바꾼다.
- 판례는 단일 도약과 다중 도약이 코퍼스(law_full)가 같아 색인 하나로 두 질문 집합을 돌린다. hard 280 은 다중 도약 422 에서 잘라 쓴다.
- 색인은 법률 검색(l2_retrieve_nollm.py)이 쓴 캐시(linrag_{noun,compsp,gazcomp,gazcomp_llm4b,gazcomp_llm}_law_full)를 읽기만 한다. 사전 경로도 같다.
출력: cache/track_02/pnw_sweep_law/{계열}_{law_single|law_multi|law_multi_hard}.json (기존 파일은 덮어쓰지 않음)
대조: pnw 0.05(PRF 없음)와 기존 검색 결과(law_linearrag-new-{시스템}_{집합})의 문항별 상위 5개가 같은지 출력한다.
실행: python scripts/law/l11_pnw_sweep8.py noun"""
# [공개본] 실험 작업본에서 바꾼 곳: 출력 폴더 cache/track_02/pnw_sweep_law → results/track_02/pnw_sweep_law
import json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/pnw_sweep")); sys.path.insert(0, str(ROOT / "scripts/law"))
import numpy as np
import torch
torch.set_num_threads(4)
import pnw_sweep as S                                  # noqa: E402  (모듈 수준에서 메모리 감시만 띄우고 실행은 하지 않음)
import src.track_02.linearrag.engine as E              # noqa: E402
from src.track_02.common.datasets import load_dataset  # noqa: E402
from l1_index_nollm_ner import CompSpNER               # noqa: E402  (판례 compsp 색인을 만든 클래스, import 해도 아무것도 실행하지 않음)
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
OUT = E.ROOT / "results/track_02/pnw_sweep_law"; OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/track_02/p1_retrieval"
PNWS = S.PNWS
assert PNWS == [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 5.0] and S.PRF_BETA == 0.6
extract = sys.argv[1]
assert extract in ("noun", "compsp", "gazcomp", "gazcomp_llm4b", "gazcomp_llm")
GLOSS = {"gazcomp": "data/law_ko/glossary.json", "gazcomp_llm4b": "data/law_ko/glossary_llm4b.json", "gazcomp_llm": "data/law_ko/glossary_llm.json"}
WITH_PRF = extract == "gazcomp_llm4b"                   # 여덟 계열 가운데 PRF 를 켠 것은 comp(이미 있음)·gazcomp_llm4b
SYSNAME = {"noun": "linearrag-new-noun", "compsp": "linearrag-new-compsp", "gazcomp": "linearrag-new-gazcomp",
           "gazcomp_llm4b": "linearrag-new-gazcomp-llm4b", "gazcomp_llm": "linearrag-new-gazcomp-llm"}

P, QM = load_dataset("law_multi"); _, QS = load_dataset("law_single"); _, QH = load_dataset("law_multi_hard")
hard = {q["id"] for q in QH}
series = [extract] + ([f"{extract}_prf"] if WITH_PRF else [])
for ser in series:
    for ds2 in ("law_single", "law_multi", "law_multi_hard"):
        assert not (OUT / f"{ser}_{ds2}.json").exists(), f"이미 있다: {ser}_{ds2}"
if extract in GLOSS:
    tag = extract.split("_", 1)[1] if "_" in extract else ""
    rag = E.LinearRAG("law_full", "gazcomp", glossary_path=str(ROOT / GLOSS[extract]), tag=tag)
elif extract == "compsp":
    rag = E.LinearRAG("law_full", "comp"); rag.ner, rag.extract = CompSpNER(), "compsp"; rag.cdir = E.CACHE / "linrag_compsp_law_full"
else:
    rag = E.LinearRAG("law_full", extract)
assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다: {rag.cdir}"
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


for DS, Q in (("law_multi", QM), ("law_single", QS)):
    SETS = [(DS, Q)] + ([("law_multi_hard", [q for q in Q if q["id"] in hard])] if DS == "law_multi" else [])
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
                    "no_seed_questions": noseed if ds2 == DS else None, "query_seconds": round(time.time() - t0, 1), "explore": True}
            json.dump({"meta": meta, "top5": t}, open(OUT / f"{ser}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
            print(f"[pnw-law8] {ser} {ds2}: " + " ".join(f"{p}:{r5(sub, t[str(p)]):.3f}" for p in PNWS), flush=True)
    print(f"[pnw-law8] {extract} {DS} 끝 ({time.time() - t0:.0f}s, 출발 엔티티 없는 질문 {noseed})", flush=True)
    # 대조: 같은 설정의 기존 검색 결과와 문항별 상위 5개
    f = RES / f"law_{SYSNAME[extract]}_{DS}.json"
    st = {x["id"]: [str(y) for y in x["retrieved"][:5]] for x in json.load(open(f, encoding="utf-8"))["items"]}
    sw = json.load(open(OUT / f"{extract}_{DS}.json", encoding="utf-8"))["top5"]["0.05"]
    print(f"[대조] {extract} pnw 0.05 {DS} 대 {SYSNAME[extract]}: 상위 5개 같은 문항 {sum(sw[i] == st[i] for i in st)}/{len(st)}", flush=True)
