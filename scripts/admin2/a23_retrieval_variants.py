# [admin2] 2차(120.4-1·120.4-2) 검색만 하는 변형(2026-12-12). 엔진 retrieve_one 을 그대로, 질문 하나씩 차례로 부른다(한 스레드, 122.1).
"""adjust : 검색 조정 조합 가운데 한 스레드 스윕(a11)에 없는 것(120.4-1)
            PRF(문서, β 0.6) × 문단 가중 0.5·1.0: comp, compsp, 통계 사전, 4B 증류, 31B 증류
            PRF(문장, β 0.6) × 문단 가중 0.5·1.0: 통계 사전, 31B 증류, compsp
            (계수만 바꾼 구성과 comp·4B 증류의 PRF(문장)은 스윕 파일에서 센다)
  weight : 엔티티 가중 세 가지(b1 TF-IDF, b4 TextRank, b5 곱)와 순위 융합(RRF), 기준 조건 통계 사전(gazcomp PMI)(120.4-2, 부록 A <표 38>)
설정값은 원고의 값(옛 행정문서 실험) 그대로이고 다시 찾지 않는다(120.0). 색인은 이미 있는 것만 읽는다(새로 만들지 않음).
출력: results/track_02/p1_retrieval_seq1/admin2_{이름}_{admin2_full|admin2_hard}.json (items: id, retrieved, r5)
      이름은 옛 결과 폴더 이름 규칙: linearrag-new-{추출}-pnw{0.5|1}-prf0.6[sent], linearrag-new-gazcomp-{b1|b4|b5}, linearrag-new-gazcomp-rrf
실행: python scripts/admin2/a23_retrieval_variants.py adjust   (weight 모드는 125절로 원고에서 빠져 돌리지 않음)"""
import json, os, sys, threading, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/law")); sys.path.insert(0, str(ROOT / "scripts/pnw_sweep"))
import torch
torch.set_num_threads(4)
import pnw_sweep as S                                            # noqa: E402  (메모리 감시, CompSpNER)
import src.track_02.linearrag.engine as E                        # noqa: E402
import fast_pw                                                   # noqa: E402
fast_pw.install()
from src.track_02.common.datasets import load_dataset            # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
DS = "admin2_full"
OUT = ROOT / "results/track_02/p1_retrieval_seq1"; OUT.mkdir(parents=True, exist_ok=True)
G = "data/admin_ko/"
EXT = {"comp": ("comp", None, "", False), "compsp": ("comp", None, "", True), "gazcomp": ("gazcomp", G + "glossary.json", "", False),
       "gazcomp-llm4b": ("gazcomp", G + "glossary_llm4b_full2.json", "llm4b", False), "gazcomp-llm": ("gazcomp", G + "glossary_llm_full2.json", "llm", False)}
MODE = sys.argv[1]; assert MODE in ("adjust", "weight")
P, Q = load_dataset(DS)
HARD = {q["id"] for q in load_dataset("admin2_hard")[1]}


def make(ext, **kw):
    extract, gloss, tag, csp = EXT[ext]
    rag = E.LinearRAG(DS, extract, glossary_path=str(ROOT / gloss) if gloss else None, tag=tag, **kw)
    if csp:
        rag.ner, rag.extract = S.CompSpNER(), "compsp"; rag.cdir = E.CACHE / f"linrag_compsp_{DS}"
    assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다: {rag.cdir}"
    rag.index(P)
    return rag


def run(rag, name, desc):
    if (OUT / f"admin2_{name}_{DS}.json").exists():
        print(f"[variant] {name}: 이미 있음, 건너뜀", flush=True); return
    t0 = time.time()
    top = {q["id"]: [str(x) for x in rag.retrieve_one(q["question"])][:5] for q in Q}
    again = [q["id"] for q in Q[:10] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != top[q["id"]]]   # 126절: 기록만 함
    items = [{"id": q["id"], "retrieved": top[q["id"]], "r5": int(set(map(str, q["supporting"])) <= set(top[q["id"]]))} for q in Q]
    for ds2, sub in ((DS, items), ("admin2_hard", [x for x in items if x["id"] in HARD])):
        r5 = sum(x["r5"] for x in sub) / len(sub)
        json.dump({"system": name, "dataset": ds2, "n": len(sub), "r5": round(r5, 4), "config": desc, "seconds": round(time.time() - t0, 1), "recheck_first10_diff": again,
                   "method": "엔진 retrieve_one, 질문 하나씩 차례로(작업자 1), 수치 라이브러리 스레드 4, bge-m3 GPU, fast_pw", "items": sub},
                  open(OUT / f"admin2_{name}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[variant] {name} {ds2}: R@5 {r5:.3f} ({time.time() - t0:.0f}s)", flush=True)


if MODE == "adjust":
    # 125절(12-12): comp 밖의 검색 조정(통계 사전·증류 사전·compsp)은 원고에서 빼므로 돌리지 않는다. 새로 돌리는 것은 comp + PRF(문서) 두 구성뿐.
    PLAN = {"comp": ["doc"]}
    for ext, modes in PLAN.items():
        rag = make(ext)
        for m in modes:
            for pnw, ptag in ((0.5, "0.5"), (1.0, "1")):
                rag.pnw, rag.prf_beta, rag.prf_sent = pnw, 0.6, m == "sent"
                base = "linearrag-new-compsp" if ext == "compsp" else f"linearrag-new-{ext}"
                run(rag, f"{base}-pnw{ptag}-prf0.6{'sent' if m == 'sent' else ''}", {"extract": ext, "pnw": pnw, "prf_beta": 0.6, "prf": "문장" if m == "sent" else "문서"})
        del rag
else:
    for w in ("b1", "b4", "b5"):
        rag = make("gazcomp", weight=w)
        run(rag, f"linearrag-new-gazcomp-{w}", {"extract": "gazcomp", "weight": w})
        del rag
    rag = make("gazcomp", rrf=True)
    run(rag, "linearrag-new-gazcomp-rrf", {"extract": "gazcomp", "rrf": True})
print(f"[variant] {MODE} 끝", flush=True)
