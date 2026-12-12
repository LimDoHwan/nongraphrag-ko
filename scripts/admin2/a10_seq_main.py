# [admin2] 한 스레드 본 검색(2026-12-12, 공유 문서 120.1-2·120.2-1·122절). 원래 검색(p1_retrieval, 4스레드)과 118.7의 혼합 파일(p1_retrieval_seq)은 건드리지 않는다.
"""admin2_full 312문항 전체를 질문 하나씩 차례로(파이썬 작업자 1) 검색한다. 수치 라이브러리 스레드 4, bge-m3 는 GPU.
시스템 구성은 a2_retrieve_nollm.SYS 그대로(nnp 포함 8개) + compsp + 문단 가중 0.5 + PRF(문장, β 0.6)(120.2-1).
재현 확인: 시스템마다 앞 20문항을 마지막에 한 번 더 계산해 상위 5개가 같은지 적는다.
Vanilla RAG 는 질문을 한 번에 묶어 인코딩하므로(스레드 없음) 같은 계산을 다시 해서 쓰고, 관계 그래프 두 개는 118.7에서
hipporag2.run_retrieve_orig(workers=1)로 312문항 전체를 다시 계산한 파일(p1_retrieval_seq)을 그대로 복사한다(method 에 적음).
출력: results/track_02/p1_retrieval_seq1/admin2_{system}_{admin2_full|admin2_hard}.json (items: id, retrieved, r5), logs/a10_seq_main.json
실행: python scripts/admin2/a10_seq_main.py [시스템 이름 ...]"""
import json, os, sys, threading, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/law"))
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
import fast_pw                                                   # noqa: E402
fast_pw.install()
from src.track_02.common.datasets import load_dataset            # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))

DS = "admin2_full"
RES = ROOT / "results/track_02"
OUT = RES / "p1_retrieval_seq1"; OUT.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "logs/a10_seq_main.json"
G = "data/admin_ko/"
# (결과 이름, extract, glossary, tag, pnw, prf_beta, prf_sent, compsp) — 앞 8개는 a2_retrieve_nollm.SYS 그대로
SYS = [("linearrag-org-nnp", "nnp", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-noun", "noun", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-comp", "comp", None, "", 0.05, 0.0, False, False),
       ("linearrag-new-comp-pnw0.5-prf0.6sent", "comp", None, "", 0.5, 0.6, True, False),
       ("linearrag-new-gazcomp", "gazcomp", G + "glossary.json", "", 0.05, 0.0, False, False),
       ("linearrag-new-gazcomp-llm4b", "gazcomp", G + "glossary_llm4b_full2.json", "llm4b", 0.05, 0.0, False, False),
       ("linearrag-new-gazcomp-llm", "gazcomp", G + "glossary_llm_full2.json", "llm", 0.05, 0.0, False, False),
       ("linearrag-new-compsp", "comp", None, "", 0.05, 0.0, False, True),
       ("linearrag-new-compsp-pnw0.5-prf0.6sent", "comp", None, "", 0.5, 0.6, True, True)]
ONLY = set(sys.argv[1:])


def make(dsname, extract, gloss, tag, pnw, prf, sent, compsp):     # a2_retrieve_nollm.make 그대로
    rag = E.LinearRAG(dsname, extract, glossary_path=str(ROOT / gloss) if gloss else None, tag=tag, pnw=pnw, prf_beta=prf, prf_sent=sent)
    if compsp:
        from l1_index_nollm_ner import CompSpNER   # noqa: E402
        rag.ner, rag.extract = CompSpNER(), "compsp"
        rag.cdir = E.CACHE / f"linrag_compsp_{dsname}"
    assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다(새로 만들지 않는다): {rag.cdir}"
    return rag


P, Q = load_dataset(DS)
HARD = {q["id"] for q in load_dataset("admin2_hard")[1]}
report = json.load(open(LOG, encoding="utf-8")) if LOG.exists() else {}


def write(name, items, extra):
    for ds2, its in ((DS, items), ("admin2_hard", [x for x in items if x["id"] in HARD])):
        f = OUT / f"admin2_{name}_{ds2}.json"
        assert not f.exists(), f"이미 있다: {f}"
        r5 = sum(x["r5"] for x in its) / len(its)
        json.dump({"system": name, "dataset": ds2, "n": len(its), "r5": round(r5, 4), **extra, "items": its},
                  open(f, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[seq1] {name} {ds2}: R@5 {r5:.3f}", flush=True)


def item(q, r):
    r = [str(x) for x in r][:5]
    return {"id": q["id"], "retrieved": r, "r5": int(set(map(str, q["supporting"])) <= set(r))}


# Vanilla RAG: a2 와 같은 계산(질문 312개를 한 번에 인코딩, 내적 상위 5)
if (not ONLY or "vanillarag" in ONLY) and not (OUT / f"admin2_vanillarag_{DS}.json").exists():
    emb = E.Embedder()
    PV = np.load(E.CACHE / f"emb_{DS}.npy").astype(np.float32); pid = [p["id"] for p in P]
    assert json.load(open(E.CACHE / f"emb_{DS}_ids.json")) == pid
    qv = np.asarray(emb.encode([q["question"] for q in Q], batch_size=64))
    items = [item(q, [pid[i] for i in np.argsort(-(PV @ v))[:5]]) for q, v in zip(Q, qv)]
    orig = {x["id"]: x["retrieved"] for x in json.load(open(RES / f"p1_retrieval/admin2_vanillarag_{DS}.json", encoding="utf-8"))["items"]}
    nd = sum(x["retrieved"] != [str(y) for y in orig[x["id"]]] for x in items)
    report["vanillarag"] = {"원래와_다른문항": nd}
    write("vanillarag", items, {"method": "질문을 한 번에 묶어 인코딩(스레드 없음), a2 와 같은 계산", "diff_from_original": nd})
# 관계 그래프: 118.7 의 한 스레드 전체 재계산을 복사
for g in ("graphrag-org-fix", "graphrag-4b-fix"):
    if (ONLY and g not in ONLY) or (OUT / f"admin2_{g}_{DS}.json").exists():
        continue
    for ds2 in (DS, "admin2_hard"):
        d = json.load(open(RES / f"p1_retrieval_seq/admin2_{g}_{ds2}.json", encoding="utf-8"))
        d["method"] = "118.7 에서 hipporag2.run_retrieve_orig(workers=1)로 312문항 전체를 다시 계산한 p1_retrieval_seq 파일을 복사"
        json.dump(d, open(OUT / f"admin2_{g}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[seq1] {g} {ds2}: 복사 (R@5 {d['r5']})", flush=True)

for name, *cfg in SYS:
    if (ONLY and name not in ONLY) or (OUT / f"admin2_{name}_{DS}.json").exists():
        continue
    t0 = time.time()
    rag = make(DS, *cfg); rag.index(P)
    t1 = time.time()
    rets = {}
    for k, q in enumerate(Q):
        rets[q["id"]] = [str(x) for x in rag.retrieve_one(q["question"])][:5]
        if (k + 1) % 100 == 0:
            print(f"  {name} {k + 1}/{len(Q)} ({time.time() - t1:.0f}s)", flush=True)
    tq = time.time() - t1
    again = [q["id"] for q in Q[:20] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != rets[q["id"]]]
    items = [item(q, rets[q["id"]]) for q in Q]
    of = RES / f"p1_retrieval/admin2_{name}_{DS}.json"
    if of.exists():
        orig = {x["id"]: [str(y) for y in x["retrieved"][:5]] for x in json.load(open(of, encoding="utf-8"))["items"]}
        diff = [x["id"] for x in items if x["retrieved"] != orig[x["id"]]]
        diff_set = [x["id"] for x in items if set(x["retrieved"]) != set(orig[x["id"]])]
    else:
        diff = diff_set = None
    summ = {"검색초": round(tq, 1), "준비초": round(t1 - t0, 1), "재계산_다른문항(앞20)": again,
            "원래(4스레드)와_순서까지_다른문항": None if diff is None else len(diff),
            "원래와_상위5_집합이_다른문항": None if diff_set is None else len(diff_set), "다른문항_id": diff}
    print(f"[seq1] {name}: " + json.dumps({k: v for k, v in summ.items() if k != '다른문항_id'}, ensure_ascii=False), flush=True)
    report[name] = summ
    json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    assert not again, f"{name}: 한 스레드 재계산이 같지 않다 {again}"
    write(name, items, {"method": "질문 하나씩 차례로(작업자 1), 수치 라이브러리 스레드 4, bge-m3 GPU, fast_pw(결과가 같은 속도 개선)",
                        "diff_from_original": diff})
    del rag
print("[seq1] 끝", flush=True)
