"""법률 탐색: 문서 점수 비중(passage_node_weight, pnw) 11단계 시험 (2026-12-09 사용자 요청 "11단계 전부 돌려주세요", 판정에 쓰지 않음).
행정문서 시험(scripts/pnw_sweep/pnw_sweep.py, 2026-10-18)과 같은 11단계·같은 계산을 법률 LinearRAG comp 색인(linrag_comp_law_full)에 쓴다.
pnw_sweep.py 의 doc_score·ppr_order·prf_query 를 그대로 가져다 쓰고(그 파일은 __main__ 보호가 있음),
log_bonus 만 scripts/law/fast_pw.py 와 같은 방식(엔티티별 text.count 결과를 기억해 다시 씀, 더하는 순서 같음)으로 빠르게 한다.
질문마다 출발 엔티티·활성화는 한 번만 구하고, 비중마다 PPR 을 다시 돌린다. 질문 확장(PRF β 0.6, 문장 단위)이 없는 첫 PPR 결과가 곧 comp 계열이므로
한 번에 두 계열(comp, comp + 질문 확장)을 함께 기록한다.
대상: 단일 도약 300(law_single), 다중 도약 422(law_multi, hard 280은 잘라 씀).
출력: cache/track_02/pnw_sweep_law/{comp,comp_prf}_{law_single,law_multi,law_multi_hard}.json (행정문서 시험과 같은 형식 meta·top5)
대조: 같은 설정의 기존 결과(comp 0.05, comp + 검색 조정 0.5, 탐색 D 1.0)와 문항별 상위 5개가 같은지 끝에 출력한다."""
# [공개본] 실험 작업본에서 바꾼 곳: 출력 폴더 cache/track_02/pnw_sweep_law → results/track_02/pnw_sweep_law
import json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/pnw_sweep"))
import numpy as np
import torch
torch.set_num_threads(4)
import pnw_sweep as S                                  # noqa: E402  (모듈 수준에서 메모리 감시만 띄우고 실행은 하지 않음)
import src.track_02.linearrag.engine as E              # noqa: E402
from src.track_02.common.datasets import load_dataset  # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
OUT = E.ROOT / "results/track_02/pnw_sweep_law"; OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/track_02/p1_retrieval"
PNWS = S.PNWS
assert PNWS == [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 5.0] and S.PRF_BETA == 0.6

P, QM = load_dataset("law_multi"); _, QS = load_dataset("law_single"); _, QH = load_dataset("law_multi_hard")
hard = {q["id"] for q in QH}
rag = E.LinearRAG("law_full", "comp"); rag.index(P)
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
        qv2 = S.prf_query(rag, qv, order, actived, sent_cache)
        order2, _ = S.ppr_order(rag, ent_w, S.doc_score(rag, qv2, logb), p)
        b[str(p)] = [str(rag.pid[i]) for i in order2[:E.TOPK]]
    return a, b, False


def r5(qs, top):
    return sum(set(q["supporting"]) <= set(top[q["id"]]) for q in qs) / len(qs)


summary = {}
for dset, qs in (("law_multi", QM), ("law_single", QS)):
    t0 = time.time(); res = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, r in enumerate(ex.map(one, qs)):
            res.append(r)
            if (k + 1) % 50 == 0:
                print(f"  {dset} {k + 1}/{len(qs)} ({time.time() - t0:.0f}s)", flush=True)
    noseed = sum(r[2] for r in res)
    for si, ser in ((0, "comp"), (1, "comp_prf")):
        top = {str(p): {q["id"]: r[si][str(p)] for q, r in zip(qs, res)} for p in PNWS}
        sets = [(dset, qs)] + ([("law_multi_hard", [q for q in qs if q["id"] in hard])] if dset == "law_multi" else [])
        for ds2, sub in sets:
            t = {p: {q["id"]: top[p][q["id"]] for q in sub} for p in top}
            meta = {"extract": "comp", "dataset": ds2, "prf_sent_beta": S.PRF_BETA if si else 0.0, "pnws": PNWS, "n": len(sub),
                    "no_seed_questions": noseed if ds2 == dset else None, "query_seconds": round(time.time() - t0, 1), "explore": True}
            json.dump({"meta": meta, "top5": t}, open(OUT / f"{ser}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
            summary[(ser, ds2)] = {p: r5(sub, t[p]) for p in t}
    print(f"[pnw-law] {dset} 끝 ({time.time() - t0:.0f}s, 출발 엔티티 없는 질문 {noseed})", flush=True)

for ser in ("comp", "comp_prf"):
    print(f"\n[pnw-law] {ser}: " + " | ".join(f"{p}" for p in PNWS))
    for ds2 in ("law_single", "law_multi", "law_multi_hard"):
        print(f"  {ds2}: " + " ".join(f"{summary[(ser, ds2)][str(p)]:.3f}" for p in PNWS), flush=True)

# 대조: 같은 설정의 기존 검색 결과와 문항별 상위 5개
for ser, p, name in (("comp", "0.05", "linearrag-new-comp"), ("comp_prf", "0.5", "linearrag-new-comp-pnw0.5-prf0.6sent"),
                     ("comp_prf", "1.0", "linearrag-explore-comp-pnw1.0-prf0.6sent")):
    for ds2 in ("law_single", "law_multi"):
        f = RES / f"law_{name}_{ds2}.json"
        if not f.exists():
            print(f"[대조] {name} {ds2}: 기존 결과 없음"); continue
        st = {x["id"]: [str(y) for y in x["retrieved"][:5]] for x in json.load(open(f, encoding="utf-8"))["items"]}
        sw = json.load(open(OUT / f"{ser}_{ds2}.json", encoding="utf-8"))["top5"][p]
        print(f"[대조] {ser} pnw {p} {ds2} 대 {name}: 상위 5개 같은 문항 {sum(sw[i] == st[i] for i in st)}/{len(st)}", flush=True)
