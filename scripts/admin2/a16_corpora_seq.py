# [120.1-5] 다른 코퍼스의 LinearRAG 본 검색 한 스레드 재계산(2026-12-12, 공유 문서 120.1-5·122.3-6). 원래 결과 파일은 건드리지 않는다.
"""저장값 대 한 스레드 재계산. 원래 실행과 같은 시스템 구성(설정·사전)으로 질문을 하나씩 차례로 검색하고(파이썬 작업자 1, 수치 라이브러리 스레드 4,
bge-m3 GPU, fast_pw), 저장된 상위 5개와 견준다. 다른 문항마다 저장값의 상위 5 문단이 한 스레드 순위에서 몇 위인지 센다(상위 50 안, 그 밖은 '>50').
  코퍼스(인자)      LinearRAG 데이터셋   질문            저장값
  wiki             wiki_ko_v2          wiki_ko_v2      results/track_02/{wiki 폴더}_wiki_ko_v2/predictions.json
  admin_single     admin_single        admin_single    results/track_02/{시스템}_admin_single/predictions.json
  finlaw_single    finlaw_single       finlaw_single   results/track_02/p1_retrieval/finlaw_{시스템}_finlaw_single.json
  finlaw_full      finlaw_full         finlaw_full     results/track_02/p1_retrieval/finlaw_{시스템}_finlaw_full.json (hard 는 잘라 씀)
  law_single       law_full            law_single      results/track_02/p1_retrieval/law_{시스템}_law_single.json
  law_multi        law_full            law_multi       results/track_02/p1_retrieval/law_{시스템}_law_multi.json (hard 260 은 잘라 씀)
시스템 8개: nnp, noun, comp, compsp, comp + 검색 조정, 통계 사전, 4B 증류 사전, 31B 증류 사전. 사전은 원래 실행과 같다
(wiki·admin_single: scripts/release_glossary_map.json·analysis/systems.csv, wiki 4B 는 재추출판 llm4bv2; 금융·법률·판례: f2·l2_retrieve_nollm.py).
재현 확인: 앞 10문항을 한 번 더 계산해 같아야 저장한다.
출력: results/track_02/seq1_check/{코퍼스}_{시스템}.json (items: id, retrieved(한 스레드 상위 5), stored, same, same_set, stored_rank, r5_seq, r5_stored)
실행: python scripts/admin2/a16_corpora_seq.py <코퍼스> [시스템 ...]"""
import json, os, sys, threading, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/law")); sys.path.insert(0, str(ROOT / "scripts/pnw_sweep"))
import torch
torch.set_num_threads(4)
import pnw_sweep as S                                            # noqa: E402  (메모리 감시만 띄움, CompSpNER)
import src.track_02.linearrag.engine as E                        # noqa: E402
import fast_pw                                                   # noqa: E402
fast_pw.install()
from src.track_02.common.datasets import load_dataset            # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
RES = ROOT / "results/track_02"
OUT = RES / "seq1_check"; OUT.mkdir(parents=True, exist_ok=True)
RANKN = 50
CORPUS = sys.argv[1]; ONLY = set(sys.argv[2:])
CFG = {"wiki": ("wiki_ko_v2", "wiki_ko_v2", "data/wiki_ko/"), "admin_single": ("admin_single", "admin_single", "data/admin_ko/"),
       "finlaw_single": ("finlaw_single", "finlaw_single", "data/finlaw_ko/"), "finlaw_full": ("finlaw_full", "finlaw_full", "data/finlaw_ko/"),
       "law_single": ("law_full", "law_single", "data/law_ko/"), "law_multi": ("law_full", "law_multi", "data/law_ko/")}
RAGDS, QDS, G = CFG[CORPUS]
if CORPUS == "wiki":
    D4, D31 = (G + "glossary_llm4b_wiki_v2.json", "llm4bv2"), (G + "glossary_llm.json", "llm")
elif CORPUS == "admin_single":
    D4, D31 = (G + "glossary_llm4b_single.json", "llm4b"), (G + "glossary_llm_single.json", "llm")
elif CORPUS.startswith("finlaw"):
    K = CORPUS.split("_")[1]; D4, D31 = (G + f"glossary_llm4b_{K}.json", "llm4b"), (G + f"glossary_llm_{K}.json", "llm")
else:
    D4, D31 = (G + "glossary_llm4b.json", "llm4b"), (G + "glossary_llm.json", "llm")
# (결과 이름, extract, glossary, tag, pnw, prf_beta, prf_sent, compsp)
SYS = [("linearrag-org-nnp", "nnp", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-noun", "noun", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-comp", "comp", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-comp-pnw0.5-prf0.6sent", "comp", None, "", 0.5, 0.6, True, False),
       ("linearrag-new-gazcomp", "gazcomp", G + "glossary.json", "", 0.05, 0.0, False, False),
       ("linearrag-new-gazcomp-llm4b", "gazcomp", D4[0], D4[1], 0.05, 0.0, False, False),
       ("linearrag-new-gazcomp-llm", "gazcomp", D31[0], D31[1], 0.05, 0.0, False, False),
       ("linearrag-new-compsp", "comp", None, "", 0.05, 0.0, False, True)]
WIKI_FOLDER = {"linearrag-new-gazcomp-llm4b": "linearrag-new-gazcomp-llm4bv2"}


def stored(name):
    if CORPUS in ("wiki", "admin_single"):
        f = RES / f"{WIKI_FOLDER.get(name, name) if CORPUS == 'wiki' else name}_{QDS}" / "predictions.json"
        return {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in json.load(open(f, encoding="utf-8"))}, str(f.relative_to(ROOT))
    pre = "finlaw" if CORPUS.startswith("finlaw") else "law"
    f = RES / "p1_retrieval" / f"{pre}_{name}_{QDS}.json"
    return {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in json.load(open(f, encoding="utf-8"))["items"]}, str(f.relative_to(ROOT))


def make(extract, gloss, tag, pnw, prf, sent, compsp):
    rag = E.LinearRAG(RAGDS, extract, glossary_path=str(ROOT / gloss) if gloss else None, tag=tag, pnw=pnw, prf_beta=prf, prf_sent=sent)
    if compsp:
        rag.ner, rag.extract = S.CompSpNER(), "compsp"
        rag.cdir = E.CACHE / f"linrag_compsp_{RAGDS}"
    assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다(새로 만들지 않는다): {rag.cdir}"
    return rag


P, _ = load_dataset(RAGDS)
_, Q = load_dataset(QDS)
E.TOPK = RANKN          # retrieve_one 이 상위 50을 돌려주게 한다(상위 5 = 앞 5개; PRF 는 lin_order[:3] 을 써서 영향 없음, rrf 는 쓰지 않음)
for name, *cfg in SYS:
    of = OUT / f"{CORPUS}_{name}.json"
    if (ONLY and name not in ONLY) or of.exists():
        continue
    st, src = stored(name)
    assert set(st) == {str(q["id"]) for q in Q}, (name, len(st), len(Q))
    t0 = time.time()
    rag = make(*cfg); rag.index(P)
    t1 = time.time(); top = {}
    for k, q in enumerate(Q):
        top[str(q["id"])] = [str(x) for x in rag.retrieve_one(q["question"])]
        if (k + 1) % 200 == 0:
            print(f"  {CORPUS} {name} {k + 1}/{len(Q)} ({time.time() - t1:.0f}s)", flush=True)
    tq = time.time() - t1
    # 재현 확인(126절): igraph PPR 의 1e-16 수준 잡음으로 동점 문단의 순서가 뒤집힐 수 있어, 다른 문항을 기록만 하고 첫 계산을 저장한다(상위 50 기준)
    again = [str(q["id"]) for q in Q[:10] if [str(x) for x in rag.retrieve_one(q["question"])] != top[str(q["id"])]]
    items = []
    for q in Q:
        i = str(q["id"]); r = top[i][:5]; s = st[i]; gold = set(map(str, q["supporting"]))
        rank = {p: n + 1 for n, p in enumerate(top[i])}
        items.append({"id": i, "retrieved": r, "stored": s, "same": r == s, "same_set": set(r) == set(s),
                      "stored_rank": [rank.get(p, f">{RANKN}") for p in s], "r5_seq": int(gold <= set(r)), "r5_stored": int(gold <= set(s))})
    n = len(items); nd = sum(not x["same"] for x in items); ns = sum(not x["same_set"] for x in items)
    far = sum(any(not isinstance(v, int) or v > 10 for v in x["stored_rank"]) for x in items if not x["same_set"])
    summ = {"corpus": CORPUS, "system": name, "rag_dataset": RAGDS, "questions": QDS, "n": n, "stored_from": src,
            "diff_order_or_set": nd, "diff_set": ns, "diff_set_with_stored_passage_beyond_rank10": far,
            "r5_stored": round(sum(x["r5_stored"] for x in items) / n, 4), "r5_seq": round(sum(x["r5_seq"] for x in items) / n, 4),
            "seconds": round(tq, 1), "load_seconds": round(t1 - t0, 1), "recheck_first10_diff_top50": again, "method": "질문 하나씩 차례로(작업자 1), 수치 라이브러리 스레드 4, bge-m3 GPU, fast_pw"}
    json.dump({**summ, "items": items}, open(of, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[seq1-check] {json.dumps(summ, ensure_ascii=False)}", flush=True)
    del rag
print(f"[seq1-check] {CORPUS} 끝", flush=True)
