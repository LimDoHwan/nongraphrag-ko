# [admin2] scripts/finlaw/f2_retrieve_nollm.py 를 행정문서 새 다중 도약 집합(admin2_full, 11,072문단)으로 옮긴 것(2026-12-11, 공유 문서 115·116절). 계산은 같고 코퍼스·사전 경로·출력 이름만 바꿨다.
"""admin2 31B가 필요 없는 검색. 원래 설명(금융·법률 판): scripts/law/l2_retrieve_nollm.py 와 같은 시스템·설정, 코퍼스만 바꾼다.
Vanilla RAG(bge-m3, 문서 임베딩 emb_{코퍼스}.npy, 내적 상위 5)와 LinearRAG 8가지(engine.LinearRAG.retrieve_one 그대로, fast_pw 는 결과가 같은 속도 개선).
  finlaw_full  : 다중 도약 303문항 검색, finlaw_hard(104)는 같은 코퍼스라 full 결과에서 잘라 쓴다(법률과 같음)
  finlaw_single: 단일 도약 300문항
사전이 아직 없는 gazcomp 계열은 건너뛴다(나중에 다시 돌리면 그것만 한다).
hard 재계산(86.4-1): finlaw_full 의 Vanilla RAG 상위 5에 문단 B(docs[1])가 없는 문항을 다시 세어 파일의 hard 표시와 어긋나는 문항을 logs/f2_hard_recheck.json 에 적는다.
출력: results/track_02/p1_retrieval/finlaw_{system}_{set}.json (items: id, retrieved(상위 5), r5)
실행: python scripts/finlaw/f2_retrieve_nollm.py finlaw_full"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np
import torch
torch.set_num_threads(4)


def guard():
    while True:
        avail = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
        if avail < 6000:
            print(f'[중단] 여유 메모리 {avail}MB', flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=guard, daemon=True).start()
import src.track_02.linearrag.engine as E                        # noqa: E402
sys.path.insert(0, str(ROOT / "scripts/law"))   # fast_pw.py·l1_index_nollm_ner.py 는 법률 때 만든 것을 그대로 쓴다
import fast_pw                                                   # noqa: E402
fast_pw.install()                                                # 결과가 같은 속도 개선(scripts/law/fast_pw.py)
from src.track_02.common.datasets import load_dataset            # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
OUT = ROOT / "results/track_02/p1_retrieval"
DS = sys.argv[1]; assert DS == "admin2_full", DS
K = DS.split("_")[1]
G = "data/admin_ko/"
# (결과 이름, extract, glossary, tag, pnw, prf_beta, prf_sent, compsp)
SYS = [("linearrag-org-nnp", "nnp", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-noun", "noun", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-comp", "comp", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-comp-pnw0.5-prf0.6sent", "comp", None, "", 0.5, 0.6, True, False),
       ("linearrag-new-gazcomp", "gazcomp", G + "glossary.json", "", 0.05, 0.0, False, False),
       ("linearrag-new-gazcomp-llm4b", "gazcomp", G + "glossary_llm4b_full2.json", "llm4b", 0.05, 0.0, False, False),
       ("linearrag-new-gazcomp-llm", "gazcomp", G + "glossary_llm_full2.json", "llm", 0.05, 0.0, False, False),
       ("linearrag-new-compsp", "comp", None, "", 0.05, 0.0, False, True)]


def make(dsname, extract, gloss, tag, pnw, prf, sent, compsp):
    rag = E.LinearRAG(dsname, extract, glossary_path=str(ROOT / gloss) if gloss else None, tag=tag, pnw=pnw, prf_beta=prf, prf_sent=sent)
    if compsp:
        sys.path.insert(0, str(ROOT / "scripts/law"))
        from l1_index_nollm_ner import CompSpNER   # noqa: E402
        rag.ner, rag.extract = CompSpNER(), "compsp"
        rag.cdir = E.CACHE / f"linrag_compsp_{dsname}"
    return rag


def run(rag, questions, workers=4):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda q: [str(x) for x in rag.retrieve_one(q["question"])], questions))



P, Q = load_dataset(DS)
SETS = [(DS, Q)]
if DS == "admin2_full":
    _, QH = load_dataset("admin2_hard"); hard_ids = {q["id"] for q in QH}


def save(name, dset, qs, rets, t):
    f = OUT / f"admin2_{name}_{dset}.json"
    assert not f.exists(), f"이미 있다: {f}"
    items = [{"id": q["id"], "retrieved": r[:5], "r5": int(set(map(str, q["supporting"])) <= set(r[:5]))} for q, r in zip(qs, rets)]
    json.dump({"system": name, "dataset": dset, "n": len(items), "r5": round(sum(x["r5"] for x in items) / len(items), 4), "seconds": t, "items": items},
              open(f, "w", encoding="utf-8"), ensure_ascii=False)
    return sum(x["r5"] for x in items) / len(items)


def save_all(name, qs, rets, t):
    r = save(name, DS, qs, rets, t)
    msg = f"[admin2-retrieve] {name} {DS}: R@5 {r:.3f}, {t:.0f}s"
    if DS == "admin2_full":
        rh = save(name, "admin2_hard", [q for q in qs if q["id"] in hard_ids], [x for q, x in zip(qs, rets) if q["id"] in hard_ids], 0)
        msg += f" (hard {rh:.3f})"
    print(msg, flush=True)
    return rets


# Vanilla RAG (src/track_02/vanillarag/run.py 와 같은 계산, 법률 때와 같음)
if not (OUT / f"admin2_vanillarag_{DS}.json").exists():
    emb = E.Embedder()
    ef, fi = E.CACHE / f"emb_{DS}.npy", E.CACHE / f"emb_{DS}_ids.json"
    assert ef.exists(), f"문서 임베딩이 없다(f1_index_nollm.py 먼저): {ef}"
    assert json.load(open(fi)) == [p["id"] for p in P]
    PV = np.load(ef).astype(np.float32); pid = [p["id"] for p in P]
    t0 = time.time(); qv = np.asarray(emb.encode([q["question"] for q in Q], batch_size=64))
    rets = [[pid[i] for i in np.argsort(-(PV @ v))[:5]] for v in qv]
    save_all("vanillarag", Q, rets, round(time.time() - t0, 1))
    if DS == "admin2_full":     # 115.4-1: hard 재계산
        raw = {q["id"]: q for q in json.load(open(ROOT / "data/admin_ko/questions_admin2_full.json", encoding="utf-8"))}
        rec = {q["id"]: (q["supporting"][1] not in r) for q, r in zip(Q, rets)}
        both = {q["id"]: set(q["supporting"]) <= set(r) for q, r in zip(Q, rets)}
        diff_h = [i for i in rec if rec[i] != raw[i]["hard"]]
        diff_b = [i for i in both if both[i] != raw[i]["dense_both_top5"]]
        out = {"note": "86.4-1: 파일의 hard 표시(원고 쪽 bge-m3)를 고정해서 쓴다. 이 값은 실험 쪽 Vanilla RAG 로 다시 센 것과의 차이(보고만).",
               "recomputed_hard": sum(rec.values()), "file_hard": sum(q["hard"] for q in raw.values()), "hard_mismatch": diff_h,
               "recomputed_both_top5": round(sum(both.values()) / len(both), 4), "file_both_top5": round(sum(q["dense_both_top5"] for q in raw.values()) / len(raw), 4),
               "both_top5_mismatch": diff_b}
        json.dump(out, open(ROOT / "logs/a2_hard_recheck.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[admin2-retrieve] hard 재계산 {out['recomputed_hard']} (파일 {out['file_hard']}), 어긋남 {len(diff_h)}문항; 두 문단 다 상위 5 {out['recomputed_both_top5']} (파일 {out['file_both_top5']}), 어긋남 {len(diff_b)}", flush=True)
    del emb
for name, *cfg in SYS:
    if (OUT / f"admin2_{name}_{DS}.json").exists():
        print(f"[admin2-retrieve] {name}: 이미 있음, 건너뜀", flush=True); continue
    if cfg[1] and not (ROOT / cfg[1]).exists():
        print(f"[admin2-retrieve] {name}: 사전 {cfg[1]} 이 아직 없어 건너뜀", flush=True); continue
    rag = make(DS, *cfg); rag.index(P)
    t0 = time.time(); rets = run(rag, Q); save_all(name, Q, rets, round(time.time() - t0, 1))
    del rag
print("[admin2-retrieve] 끝", flush=True)
