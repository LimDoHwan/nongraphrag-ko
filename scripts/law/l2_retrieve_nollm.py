"""법률 코퍼스 2단계 중 31B가 필요 없는 검색 (2026-12-08): Vanilla RAG와 LinearRAG 7가지, 세 집합(law_single·law_multi·law_multi_hard).
engine.py 의 LinearRAG.retrieve_one 을 그대로 쓴다(설정은 행정문서 결과 폴더 이름과 같은 규칙: pnw0.5 = passage_node_weight 0.5, prf0.6sent = PRF β 0.6 문장 단위).
색인은 1단계에서 만든 캐시(linrag_*_law_full, law_full = 코퍼스 이름)를 읽는다. law_multi_hard 는 law_multi 의 부분집합이라 law_multi 검색 결과에서 잘라 쓴다.
출력: results/track_02/p1_retrieval/law_{system}_{set}.json (items: id, retrieved(상위 5), r5) — 31B 답 생성은 나중에 이 파일을 읽는다.
실행: python scripts/law/l2_retrieve_nollm.py [--multi] [--verify]   (인자 없음: 단일 도약, --multi: 다중 도약. 12-09 이름 바꿈: --v2 → --multi, 처음 만든 다중 도약 424문항 분기는 뺌, 공유 문서 84절)
         (--verify: 같은 코드로 admin_hard 의 comp + dense0.5 + PRF(문장)을 다시 검색해 결과 폴더와 대조)"""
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
sys.path.insert(0, str(ROOT / "scripts/law"))
import fast_pw                                                   # noqa: E402
fast_pw.install()                                                # 결과가 같은 속도 개선(scripts/law/fast_pw.py)
from src.track_02.common.datasets import load_dataset            # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
OUT = ROOT / "results/track_02/p1_retrieval"
G = "data/law_ko/"
# (결과 이름, extract, glossary, tag, pnw, prf_beta, prf_sent, compsp)
SYS = [("linearrag-org-nnp", "nnp", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-noun", "noun", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-comp", "comp", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-comp-pnw0.5-prf0.6sent", "comp", None, "", 0.5, 0.6, True, False),
       ("linearrag-new-gazcomp", "gazcomp", G + "glossary.json", "", 0.05, 0.0, False, False),
       ("linearrag-new-gazcomp-llm4b", "gazcomp", G + "glossary_llm4b.json", "llm4b", 0.05, 0.0, False, False),
       ("linearrag-new-gazcomp-llm", "gazcomp", G + "glossary_llm.json", "llm", 0.05, 0.0, False, False),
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


if "--verify" in sys.argv:
    for folder, cfg in (("linearrag-new-noun", ("noun", None, "", 0.05, 0.0, False, False)), ("linearrag-new-comp-pnw0.5-prf0.6sent", ("comp", None, "", 0.5, 0.6, True, False))):
        P, Q = load_dataset("admin_hard"); rag = make("admin_hard", *cfg); rag.index(P)
        st = {str(x["id"]): [str(r) for r in x["retrieved"][:5]] for x in json.load(open(ROOT / f"results/track_02/{folder}_admin_hard/predictions.json", encoding="utf-8"))}
        t0 = time.time(); got = run(rag, Q)
        print(f"[검증] admin_hard {folder}: 결과 폴더와 상위 5개가 같은 문항 {sum(st[str(q['id'])] == g for q, g in zip(Q, got))}/{len(Q)}, {time.time() - t0:.0f}초", flush=True)
        del rag
    sys.exit(0)

MULTI = "--multi" in sys.argv   # 다중 도약(공유 문서 79절): law_multi 를 검색하고 law_multi_hard 로 잘라 쓴다. Vanilla RAG 는 scripts/law/make_multi_hard.py 에서 이미 했다
FULL, HARD = "law_multi", "law_multi_hard"
P, QF = load_dataset(FULL); _, QS = load_dataset("law_single"); _, QH = load_dataset(HARD)
SETS = ((FULL, QF),) if MULTI else (("law_single", QS),)
hard_ids = {q["id"] for q in QH}


def save(name, dset, qs, rets, t):
    items = [{"id": q["id"], "retrieved": r[:5], "r5": int(set(map(str, q["supporting"])) <= set(r[:5]))} for q, r in zip(qs, rets)]
    json.dump({"system": name, "dataset": dset, "n": len(items), "r5": round(sum(x["r5"] for x in items) / len(items), 4), "seconds": t, "items": items},
              open(OUT / f"law_{name}_{dset}.json", "w", encoding="utf-8"), ensure_ascii=False)
    return sum(x["r5"] for x in items) / len(items)


# Vanilla RAG (src/track_02/vanillarag/run.py 와 같은 계산)
if not MULTI and not (OUT / "law_vanillarag_law_single.json").exists():
    emb = E.Embedder(); assert json.load(open(E.CACHE / "emb_law_full_ids.json")) == [p["id"] for p in P]
    PV = np.load(E.CACHE / "emb_law_full.npy").astype(np.float32); pid = [p["id"] for p in P]
    for dset, qs in (("law_single", QS),):
        t0 = time.time(); qv = np.asarray(emb.encode([q["question"] for q in qs], batch_size=64))
        rets = [[pid[i] for i in np.argsort(-(PV @ v))[:5]] for v in qv]
        r = save("vanillarag", dset, qs, rets, round(time.time() - t0, 1))
        print(f"[law-retrieve] vanillarag {dset}: R@5 {r:.3f}", flush=True)
for name, *cfg in SYS:
    if (OUT / f"law_{name}_{SETS[-1][0]}.json").exists():
        print(f"[law-retrieve] {name}: 이미 있음, 건너뜀", flush=True); continue
    if cfg[1] and not (ROOT / cfg[1]).exists():
        print(f"[law-retrieve] {name}: 사전 {cfg[1]} 이 아직 없어 건너뜀", flush=True); continue
    rag = make("law_full", *cfg); rag.index(P)
    for dset, qs in SETS:
        t0 = time.time(); rets = run(rag, qs); t = round(time.time() - t0, 1)
        r = save(name, dset, qs, rets, t)
        if dset == FULL:
            rh = save(name, HARD, [q for q in qs if q["id"] in hard_ids], [x for q, x in zip(qs, rets) if q["id"] in hard_ids], 0)
            print(f"[law-retrieve] {name} {FULL}: R@5 {r:.3f} (hard {rh:.3f}), {t:.0f}s", flush=True)
        else:
            print(f"[law-retrieve] {name} law_single: R@5 {r:.3f}, {t:.0f}s", flush=True)
    del rag
print("[law-retrieve] 끝", flush=True)
