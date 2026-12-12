# [admin2] 질의 단계 생성형 LLM 사용량(2026-12-12, 공유 문서 120.2-3·122절). scripts/p5_filter_usage.py 를 새 행정문서 집합(admin2_full, 11,072문단)으로 옮기고
# measure_query_llm.py 의 ② 응답 생성 측정을 붙였다. 표본·호출·검색 재현 방식은 원래 두 스크립트와 같다.
# 실행: python scripts/admin2/a13_query_usage.py filter   (31B 8000 단독, 필터 두 그래프)
#       python scripts/admin2/a13_query_usage.py qa       (31B 8000 단독, 응답 생성 네 시스템; 한 스레드 답(a12) 뒤)
"""원본 필터 프롬프트(지시문 + 예시 10개)의 질의 1건당 31B 사용량 (2026-12-06). 원고 <표 34>의 필터 행에 대응.
scripts/measure_query_llm.py 와 같은 표본(admin_full 50문항, 시드 42), 동시 요청 1건(순차), 31B 서버.
그래프 2종(31B 추출 org, 4B 추출 4b). 필터 응답은 캐시를 쓰지 않고 다시 호출해 토큰(vLLM usage)과 시간을 잰다.
검색은 원본 방식(원본 가중치 + 사실 간선 2배)으로 재현해 상위 5개가 gfix 저장 결과와 같은지 확인한다.
결과: results/track_02/query_llm_usage/filter_orig_{calls.jsonl,summary.json} (새 파일)"""
import difflib, json, random, statistics as st, sys, time
from pathlib import Path
import numpy as np
import igraph as ig
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.track_01.common.embedding import Embedder
from src.track_01.common.llm_client import LLMClient
from src.track_01.graph_rag.hipporag2_korean import parse_json
from src.track_02.graphrag.hipporag2 import paths, load_pp
DS = "admin2_full"; OUT = ROOT / "results/track_02/query_llm_usage"
PHASE = sys.argv[1]; assert PHASE in ("filter", "qa")
PR = json.load(open(ROOT / "cache/track_02/p5_diag/filter_orig_prompt.json", encoding="utf-8"))
IN = "[[ ## question ## ]]\n{question}\n\n[[ ## fact_before_filter ## ]]\n{fact_before_filter}\n\nRespond with the corresponding output fields, starting with the field `[[ ## fact_after_filter ## ]]` (must be formatted as a valid Python Fact), and then ending with the marker for `[[ ## completed ## ]]`."
TPL = [{"role": "system", "content": PR["system"]}]
for d in PR["demos"]:
    TPL += [{"role": "user", "content": IN.format(question=d["question"], fact_before_filter=d["fact_before_filter"])},
            {"role": "assistant", "content": f"[[ ## fact_after_filter ## ]]\n{d['fact_after_filter']}\n\n[[ ## completed ## ]]"}]
assert int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) > 6_000_000, "메모리 여유 6GB 미만"
client = LLMClient(); emb = Embedder()
def call(messages):
    t0 = time.perf_counter()
    r = client.client.post(client.url, headers=client.headers, json={"model": client.model, "messages": messages, "temperature": 0.0, "max_tokens": 512})
    dt = time.perf_counter() - t0; r.raise_for_status(); j = r.json()
    return j["choices"][0]["message"]["content"], j["usage"], dt
stats = lambda xs: {"n": len(xs), "mean": round(st.mean(xs), 2), "median": round(st.median(xs), 2), "min": round(min(xs), 2), "max": round(max(xs), 2)}
texts, pids, qs = load_pp(DS); nP = len(pids)
sample = sorted(random.Random(42).sample(range(len(qs)), 50)); Q = [qs[i] for i in sample]
QV = {q["id"]: np.asarray(emb.encode(q["question"]), dtype="float32") for q in Q}
CALLS = open(OUT / f"admin2_{PHASE}_calls.jsonl", "x", encoding="utf-8")
summary = {"dataset": DS, "n_sample": 50, "seed": 42, "model": client.model, "concurrency": 1 if PHASE == "filter" else 16, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "filter_prompt": "원본 HippoRAG2(지시문 + 예시 10개)", "retrieval": "원본 출발 가중치 + 사실 간선 2배", "filter": {}}
for v in (("org", "4b") if PHASE == "filter" else ()):
    cache, _, _ = paths(DS, "" if v == "org" else v)
    g = ig.Graph.Read_Pickle(str(cache / "graph.pkl"))
    meta = json.load(open(cache / "graph_meta.json", encoding="utf-8"))
    ents = meta["entities"]; E = {e: i for i, e in enumerate(ents)}; facts = [tuple(f) for f in meta["facts"]]; nE = len(ents)
    z = np.load(cache / "embeddings.npz"); FV, PV = z["fact"], z["passage"]
    w = list(g.es["weight"])
    for s, r, o, pi in facts:
        if s != o: w[g.get_eid(E[s], E[o])] += 1.0
    g.es["weight"] = w
    df = np.zeros(nE)
    for i in range(nP):
        for e in g.neighbors(nE + i):
            if e < nE: df[e] += 1
    stored = {str(x["id"]): x["retrieved"] for x in json.load(open(ROOT / f"results/track_02/p1_retrieval_seq/admin2_graphrag-{v}-fix_{DS}.json", encoding="utf-8"))["items"]}
    rows = []
    for q in Q:
        qv = QV[q["id"]]; fs = FV @ qv; top = np.argsort(fs)[::-1][:5]; cand = [facts[i] for i in top]
        fj = json.dumps({"fact": [[s, r, o] for s, r, o, _ in cand]}, ensure_ascii=False)
        raw, usage, dt = call(TPL + [{"role": "user", "content": IN.format(question=q["question"], fact_before_filter=fj)}])
        seg = raw.split("[[ ## fact_after_filter ## ]]")[-1].split("[[ ## completed ## ]]")[0]
        gen = [f for f in parse_json(seg, "fact") if isinstance(f, list) and len(f) >= 3]
        cs = [str([s, r, o]) for s, r, o, _ in cand]; idx = []
        for f in gen:
            j = cs.index(difflib.get_close_matches(str(f[:3]), cs, n=1, cutoff=0.0)[0])
            if j not in idx: idx.append(j)
        dpr = PV @ qv; dn = (dpr - dpr.min()) / (dpr.max() - dpr.min() + 1e-9); fmm = (fs - fs.min()) / (fs.max() - fs.min() + 1e-9)
        reset = np.zeros(nE + nP); reset[nE:] = dn * 0.05; pw, occ = {}, {}
        for j in idx[:5]:
            (s, r, o, _), fi = cand[j], top[j]
            for e in (s, o):
                if e in E: pw[E[e]] = pw.get(E[e], 0.0) + fmm[fi] / max(df[E[e]], 1); occ[E[e]] = occ.get(E[e], 0) + 1
        for sc, e in sorted(((pw[e] / occ[e], e) for e in pw), reverse=True)[:5]: reset[e] = sc
        sc = dpr if not pw else np.array(g.personalized_pagerank(damping=0.5, reset=reset.tolist(), weights="weight")[nE:])
        ret = [pids[int(i)] for i in np.argsort(sc)[::-1][:5]]; mode = "ppr" if pw else "dense_fallback"
        same = list(map(str, ret)) == list(map(str, stored[str(q["id"])]))
        rows.append((usage["prompt_tokens"], usage["completion_tokens"], dt, same, mode))
        CALLS.write(json.dumps({"graph": f"graphrag-{v}-fix", "id": q["id"], "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                                "seconds": round(dt, 3), "mode": mode, "kept": len(idx[:5]), "top5_same_as_stored": same}, ensure_ascii=False) + "\n"); CALLS.flush()
    summary["filter"][f"graphrag-{v}-fix"] = {"calls_per_query": 1, "prompt_tokens": stats([r[0] for r in rows]), "completion_tokens": stats([r[1] for r in rows]),
                                              "seconds": stats([r[2] for r in rows]), "top5_same_as_stored": sum(r[3] for r in rows), "ppr_mode": sum(r[4] == "ppr" for r in rows)}
    print(v, summary["filter"][f"graphrag-{v}-fix"], flush=True)
    del g, meta, facts, z, FV, PV
# ② 응답 생성(measure_query_llm.py 와 같은 4개 시스템, 그래프는 원본 방식 -fix): 한 스레드 검색의 상위 5개로 같은 조건(QA_SYS, 출력 한도 2,000, 온도 0)을 재현
from src.track_02.linearrag.engine import QA_SYS
TX = {str(p): t for t, p in zip(texts, pids)}
summary["qa"] = {}
# 12-12 11:40 사용자 지시("두 개 다 써, 동시 요청을 늘려"): 응답 생성 쪽은 입력 토큰만 필요하므로(120.2-3) 8000·8001 두 인스턴스에 동시 요청 8건씩 보낸다.
# 처리 시간은 동시 요청 아래의 값이라 필터 측정(동시 1건)과 견줄 수 없다(요약에 적음).
import itertools, threading as _th                                                   # noqa: E402
from concurrent.futures import ThreadPoolExecutor                                    # noqa: E402
sys.path.insert(0, str(ROOT / "scripts/admin2"))
import port31                                                                        # noqa: E402
CLS = port31.clients([8000, 8001]); _rr = itertools.cycle(range(len(CLS))); _lk = _th.Lock()
QA_SYSTEMS = ("vanillarag", "graphrag-org-fix", "linearrag-new-comp", "linearrag-new-gazcomp-llm4b") if PHASE == "qa" else ()
PRED = {s_: {str(x["id"]): x for x in json.load(open(ROOT / f"results/track_02/admin2_seq1/{s_}_{DS}.json", encoding="utf-8"))} for s_ in QA_SYSTEMS}


def qa_call(job):
    sysname, q = job
    with _lk:
        k = next(_rr)
    cl = CLS[k]; x = PRED[sysname][str(q["id"])]
    ctx = "\n".join(TX[str(r)] for r in x["retrieved"][:5])
    t0 = time.perf_counter()
    r = cl.client.post(cl.url, headers=cl.headers, json={"model": cl.model, "temperature": 0.0, "max_tokens": 2000, "messages": [
        {"role": "system", "content": QA_SYS}, {"role": "user", "content": f"{ctx}\nQuestion: {q['question']}\n Thought: "}]})
    dt = time.perf_counter() - t0; r.raise_for_status(); j = r.json()
    out = j["choices"][0]["message"]["content"]; usage = j["usage"]
    pred = out.split("Answer:")[-1].strip() if "Answer:" in out else out.strip()
    same = pred == (x.get("prediction") or "").strip()
    rec = {"stage": "qa", "system": sysname, "id": q["id"], "port": [8000, 8001][k], "prompt_tokens": usage["prompt_tokens"],
           "completion_tokens": usage["completion_tokens"], "seconds": round(dt, 3), "answer_same_as_stored": same}
    with _lk:
        CALLS.write(json.dumps(rec, ensure_ascii=False) + "\n"); CALLS.flush()
    return rec


jobs = [(s_, q) for s_ in QA_SYSTEMS for q in Q]
with ThreadPoolExecutor(max_workers=16) as ex:
    recs = list(ex.map(qa_call, jobs))
for sysname in QA_SYSTEMS:
    rows = [r_ for r_ in recs if r_["system"] == sysname]
    summary["qa"][sysname] = {"calls_per_query": 1, "prompt_tokens": stats([r_["prompt_tokens"] for r_ in rows]),
                              "completion_tokens": stats([r_["completion_tokens"] for r_ in rows]), "seconds_under_concurrency": stats([r_["seconds"] for r_ in rows]),
                              "answer_same_as_stored": sum(r_["answer_same_as_stored"] for r_ in rows)}
    print(sysname, summary["qa"][sysname], flush=True)
if QA_SYSTEMS:
    summary["qa_condition"] = "31B 8000·8001 두 인스턴스, 동시 요청 16건(인스턴스당 8건 안팎). 처리 시간은 동시 요청 아래의 값(필터 측정의 동시 1건과 견줄 수 없음)"
summary["sample_ids"] = [q["id"] for q in Q]
summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
json.dump(summary, open(OUT / f"admin2_{PHASE}_summary.json", "x", encoding="utf-8"), ensure_ascii=False, indent=1)
print("완료", flush=True)
