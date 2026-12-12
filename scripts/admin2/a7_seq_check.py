# [admin2] 실행 민감도 점검(2026-12-12, 공유 문서 118절). 본 검색(a2, 4스레드)과 스윕(a4, 4스레드)의 결과를 고치지 않는다.
"""본 검색과 스윕의 상위 5개가 다른 문항을, 본 검색과 같은 구성(a2_retrieve_nollm.make, fast_pw)으로 한 스레드에서 다시 계산한다.

왜: 같은 설정(pnw 0.05, 조정 구성은 pnw 0.5 + PRF)에서 본 검색과 스윕의 상위 5개가 comp 4, comp + 조정 22, compsp 16,
gazcomp 8, 31B 증류 8, 4B 증류 2문항에서 달랐다(312문항). 한 스레드로 다시 계산하면 두 방식이 같은 값을 내고, 두 번 계산해도 같다
(진단: comp 4문항, comp + 조정 22 + 6문항). 저장된 두 결과는 4스레드 실행이며, 다른 문항의 대부분에서 본 검색 쪽이 한 스레드 값과 다르다.

하는 일
  1) LinearRAG 6개 시스템: 다른 문항 전부 + 같았던 문항 앞 5개(점검)를 한 스레드로 계산. 다른 문항은 한 스레드 값으로 바꾸고 나머지는 본 검색 그대로 둔
     312문항 파일을 results/track_02/p1_retrieval_seq/ 에 쓴다(hard 는 full 에서 자름). 원래 p1_retrieval 은 건드리지 않는다.
     또, 다른 문항마다 저장된 본 검색 상위 5개 문단이 한 스레드 순위에서 몇 위인지 센다(6~10위면 근소한 차이).
  2) 관계 그래프 두 개: hipporag2.run_retrieve_orig 를 workers=1 로 다시 돌려 312문항 전체를 같은 폴더에 쓴다(필터 캐시에 없는 후보만 31B 호출).
  nnp 는 비교할 두 번째 실행이 없어 점검하지 않는다. Vanilla RAG 는 질문을 한 번에 묶어 인코딩하므로(스레드 없음) 그대로이다.
출력: results/track_02/p1_retrieval_seq/admin2_{시스템}_{admin2_full|admin2_hard}.json, logs/a7_seq_check.json
실행: python scripts/admin2/a7_seq_check.py linear | graph"""
import json, math, os, sys, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/pnw_sweep")); sys.path.insert(0, str(ROOT / "scripts/law"))
import numpy as np                                               # noqa: E402
import pnw_sweep as S                                            # noqa: E402  (메모리 감시만 띄움)
import src.track_02.linearrag.engine as E                        # noqa: E402
import fast_pw                                                   # noqa: E402
fast_pw.install()
from src.track_02.common.datasets import load_dataset            # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))

MODE = sys.argv[1]; assert MODE in ("linear", "graph")
DS = "admin2_full"
RES = ROOT / "results/track_02/p1_retrieval"
OUT = ROOT / "results/track_02/p1_retrieval_seq"; OUT.mkdir(parents=True, exist_ok=True)
SW = ROOT / "cache/track_02/pnw_sweep_admin2"
LOG = ROOT / "logs/a7_seq_check.json"
G = "data/admin_ko/"
# (결과 이름, extract, glossary, tag, pnw, prf_beta, prf_sent, compsp, 스윕 계열, 스윕 pnw) — 앞 여덟 칸은 a2_retrieve_nollm.SYS 그대로
SYS = [("linearrag-new-noun", "noun", None, "", 0.05, 0.0, False, False, "noun", "0.05"),
       ("linearrag-new-comp", "comp", None, "", 0.05, 0.0, False, False, "comp", "0.05"),
       ("linearrag-new-comp-pnw0.5-prf0.6sent", "comp", None, "", 0.5, 0.6, True, False, "comp_prf", "0.5"),
       ("linearrag-new-gazcomp", "gazcomp", G + "glossary.json", "", 0.05, 0.0, False, False, "gazcomp", "0.05"),
       ("linearrag-new-gazcomp-llm4b", "gazcomp", G + "glossary_llm4b_full2.json", "llm4b", 0.05, 0.0, False, False, "gazcomp_llm4b", "0.05"),
       ("linearrag-new-gazcomp-llm", "gazcomp", G + "glossary_llm_full2.json", "llm", 0.05, 0.0, False, False, "gazcomp_llm", "0.05"),
       ("linearrag-new-compsp", "comp", None, "", 0.05, 0.0, False, True, "compsp", "0.05")]


def make(dsname, extract, gloss, tag, pnw, prf, sent, compsp):     # a2_retrieve_nollm.make 그대로
    rag = E.LinearRAG(dsname, extract, glossary_path=str(ROOT / gloss) if gloss else None, tag=tag, pnw=pnw, prf_beta=prf, prf_sent=sent)
    if compsp:
        from l1_index_nollm_ner import CompSpNER   # noqa: E402
        rag.ner, rag.extract = CompSpNER(), "compsp"
        rag.cdir = E.CACHE / f"linrag_compsp_{dsname}"
    return rag


P, Q = load_dataset(DS); QD = {q["id"]: q for q in Q}
HARD = {q["id"] for q in load_dataset("admin2_hard")[1]}
report = json.load(open(LOG, encoding="utf-8")) if LOG.exists() else {}


def write(name, items, extra):
    for ds2, its in ((DS, items), ("admin2_hard", [x for x in items if x["id"] in HARD])):
        f = OUT / f"admin2_{name}_{ds2}.json"
        assert not f.exists(), f"이미 있다: {f}"
        r5 = sum(x["r5"] for x in its) / len(its)
        json.dump({"system": name, "dataset": ds2, "n": len(its), "r5": round(r5, 4), **extra, "items": its},
                  open(f, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[seq] {name} {ds2}: R@5 {r5:.3f}", flush=True)


def full_order(rag, q, pnw, prf):
    """스윕과 같은 식의 전체 순위(한 스레드에서 본 검색과 같은 값임을 진단에서 확인). 출발 엔티티가 없으면 밀집 순위."""
    qv = np.asarray(rag.emb.encode(q, batch_size=1), dtype=np.float32)
    si, ss = rag._seed_entities(q)
    if not si:
        return list(np.argsort(-(rag.pemb @ qv)))
    ent_w, act = rag._activate(qv, si, ss)
    cache = rag.__dict__.setdefault("_occ_cache", {})   # fast_pw 와 같은 (문서, 횟수) 목록
    bonus = [0.0] * len(rag.passages)
    for ei, (sc, tier) in act.items():
        lst = cache.get(ei)
        if lst is None:
            e = rag.entities[ei]; lst = [(pi, c) for pi, t in enumerate(rag.ptext) for c in (t.count(e),) if c > 0]; cache[ei] = lst
        for pi, o in lst:
            bonus[pi] += sc * math.log(1 + o) / (tier if tier >= 1 else 1)
    logb = np.array([math.log(1 + b) for b in bonus], dtype=np.float32)
    order, _ = S.ppr_order(rag, ent_w, S.doc_score(rag, qv, logb), pnw)
    if not prf:
        return list(order)
    qv2 = S.prf_query(rag, qv, order, act, {})
    order2, _ = S.ppr_order(rag, ent_w, S.doc_score(rag, qv2, logb), pnw)
    return list(order2)


if MODE == "linear":
    for name, ex, gl, tag, pnw, prf, sent, csp, ser, sp in SYS:
        if (OUT / f"admin2_{name}_{DS}.json").exists():
            print(f"[seq] {name}: 이미 있음, 건너뜀", flush=True); continue
        main = {x["id"]: [str(y) for y in x["retrieved"][:5]] for x in json.load(open(RES / f"admin2_{name}_{DS}.json", encoding="utf-8"))["items"]}
        sw = json.load(open(SW / f"{ser}_{DS}.json", encoding="utf-8"))["top5"][sp]
        diff = sorted(i for i in main if main[i] != sw[i])
        spot = sorted(i for i in main if main[i] == sw[i])[:5]
        t0 = time.time()
        rag = make(DS, ex, gl, tag, pnw, prf, sent, csp); rag.index(P)
        seq, rows = {}, []
        for i in diff + spot:
            q = QD[i]["question"]
            r1 = [str(x) for x in rag.retrieve_one(q)][:5]
            r2 = [str(x) for x in rag.retrieve_one(q)][:5]
            order = full_order(rag, q, pnw, prf)
            rank = {str(rag.pid[k]): n + 1 for n, k in enumerate(order[:2000])}
            seq[i] = r1
            rows.append({"id": i, "원래달랐음": i in diff, "두번같음": r1 == r2, "전체순위_상위5=한스레드": [str(rag.pid[k]) for k in order[:5]] == r1,
                         "한스레드=저장본검색": r1 == main[i], "한스레드=저장스윕": r1 == sw[i],
                         "저장본검색_상위5의_한스레드순위": [rank.get(p, ">2000") for p in main[i]]})
        items = []
        for q in Q:
            r = seq.get(q["id"], main[q["id"]]) if q["id"] in diff else main[q["id"]]
            items.append({"id": q["id"], "retrieved": r, "r5": int(set(map(str, q["supporting"])) <= set(r)), "seq": q["id"] in diff})
        dd = [x for x in rows if x["원래달랐음"]]; ss = [x for x in rows if not x["원래달랐음"]]
        worst = [max(int(v) if isinstance(v, int) else 9999 for v in x["저장본검색_상위5의_한스레드순위"]) for x in dd if not x["한스레드=저장본검색"]]
        summ = {"다른문항": len(diff), "한스레드=저장본검색": sum(x["한스레드=저장본검색"] for x in dd), "한스레드=저장스윕": sum(x["한스레드=저장스윕"] for x in dd),
                "두번같음": sum(x["두번같음"] for x in rows), "전체순위_상위5=한스레드": sum(x["전체순위_상위5=한스레드"] for x in rows), "계산문항": len(rows),
                "같았던문항_점검": len(ss), "같았던문항_한스레드=저장": sum(x["한스레드=저장본검색"] for x in ss),
                "바뀐문항_저장본검색_문단의_가장낮은_한스레드순위": sorted(worst), "초": round(time.time() - t0, 1)}
        print(f"[seq] {name}: {json.dumps(summ, ensure_ascii=False)}", flush=True)
        report[name] = {"요약": summ, "문항": rows}
        json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        write(name, items, {"method": "본 검색(4스레드)과 스윕이 다른 문항만 한 스레드 값으로 바꿈", "seq_ids": diff})
        del rag
    print("[seq] linear 끝", flush=True)
else:
    import httpx                                                     # noqa: E402
    import src.track_02.graphrag.hipporag2 as H                       # noqa: E402
    from src.track_01.common import llm_client as LC                  # noqa: E402
    llm_ = LC.LLMClient(); base = llm_.url.split("/v1/")[0].rstrip("/")
    served = [m["id"] for m in httpx.Client(trust_env=False, timeout=10).get(base + "/v1/models", headers=llm_.headers).json()["data"]]
    assert llm_.model == "gemma-4-31B-it" and llm_.model in served, f"31B 서버가 gemma-4-31B-it 를 서빙하지 않는다: {served}"
    texts, pids = [p["text"] for p in P], [p["id"] for p in P]
    H.load_pp = lambda ds, Q=Q: (texts, pids, Q)
    for g, variant in (("org", ""), ("4b", "4b")):
        name = f"graphrag-{g}-fix"
        if (OUT / f"admin2_{name}_{DS}.json").exists():
            print(f"[seq] {name}: 이미 있음, 건너뜀", flush=True); continue
        main = {x["id"]: [str(y) for y in x["retrieved"][:5]] for x in json.load(open(RES / f"admin2_{name}_{DS}.json", encoding="utf-8"))["items"]}
        tmp = ROOT / "cache/track_02/p5_diag" / f"admin2_seq_graph_tmp_{g}_{DS}.json"
        if tmp.exists():
            tmp.unlink()
        fdir = ROOT / f"cache/track_02/hipporag2_{variant + '_' if variant else ''}{DS}/filter_orig"
        n0 = len(list(fdir.glob("*.json"))) if fdir.exists() else 0
        t0 = time.time()
        H.run_retrieve_orig(DS, 1, variant=variant, out=tmp, fact_edge=2)
        d = json.load(open(tmp, encoding="utf-8")); tmp.unlink()
        n1 = len(list(fdir.glob("*.json"))) if fdir.exists() else 0
        items = [{**x, "retrieved": [str(y) for y in x["retrieved"]]} for x in d["items"]]
        diff = [x["id"] for x in items if x["retrieved"][:5] != main[x["id"]]]
        summ = {"다른문항": len(diff), "새필터호출": n1 - n0, "필터캐시": str(fdir.relative_to(ROOT)), "초": round(time.time() - t0, 1)}
        print(f"[seq] {name}: {json.dumps(summ, ensure_ascii=False)}", flush=True)
        report[name] = {"요약": summ, "다른문항": diff}
        json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        write(name, items, {"method": "hipporag2.run_retrieve_orig workers=1 로 312문항 전체 다시 계산", "seq_ids": diff})
    print("[seq] graph 끝", flush=True)
