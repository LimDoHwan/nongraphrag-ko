# [admin2] 125.3: 질의 단계 측정(a13 filter)에서 저장된 상위 5와 다른 문항(31B 그래프 adm2_296, 4B 그래프 adm2_275)의 원인 확인(2026-12-12). 31B 호출 없음.
"""a13 측정의 50문항마다 질문 임베딩으로 필터 후보 사실 5개를 다시 뽑아, 그 (질문, 후보)의 필터 캐시(filter_orig, 원래 그래프 검색 04:13~04:19 이 쓴 것)가
있는지 본다. 캐시가 있으면 측정 때의 필터 입력은 원래 검색과 같았다는 뜻이다(프롬프트가 같음). 그 캐시 응답으로 남긴 사실 수를 세어
측정 때 새로 부른 응답의 남긴 사실 수(admin2_filter_calls.jsonl 의 kept)와 견준다.
출력: logs/a28_filter_diff.json
실행: python scripts/admin2/a28_filter_diff.py"""
import hashlib, json, random, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import torch                                                      # noqa: E402
torch.set_num_threads(4)
import src.track_02.graphrag.hipporag2 as H                       # noqa: E402
DS = "admin2_full"
calls = [json.loads(l) for l in open(ROOT / "results/track_02/query_llm_usage/admin2_filter_calls.jsonl", encoding="utf-8")]
texts, pids, qs = H.load_pp(DS)
sample = sorted(random.Random(42).sample(range(len(qs)), 50)); Q = [qs[i] for i in sample]
emb = H.Embedder()
QV = {q["id"]: np.asarray(emb.encode(q["question"]), dtype="float32") for q in Q}
out = {}
for v in ("org", "4b"):
    cache, _, _ = H.paths(DS, "" if v == "org" else v)
    meta = json.load(open(cache / "graph_meta.json", encoding="utf-8")); facts = [tuple(f) for f in meta["facts"]]
    FV = np.load(cache / "embeddings.npz")["fact"]
    stored = {str(x["id"]): x for x in json.load(open(ROOT / f"results/track_02/p1_retrieval_seq/admin2_graphrag-{v}-fix_{DS}.json", encoding="utf-8"))["items"]}
    meas = {c["id"]: c for c in calls if c["graph"] == f"graphrag-{v}-fix"}
    rows, hit = [], 0
    for q in Q:
        fs = FV @ QV[q["id"]]; top = np.argsort(fs)[::-1][:H.FACT_TOPK]; cand = [facts[i] for i in top]
        fj = json.dumps({"fact": [[s, r, o] for s, r, o, _ in cand]}, ensure_ascii=False)
        cf = cache / "filter_orig" / (hashlib.sha1((q["question"] + fj).encode()).hexdigest() + ".json")
        hit += cf.exists()
        kept_cache = len(H.orig_filter_kept(json.load(open(cf, encoding="utf-8"))["raw"], cand)) if cf.exists() else None
        m = meas[q["id"]]
        rows.append({"id": q["id"], "캐시 있음(후보 같음)": cf.exists(), "캐시 응답 남긴 사실": kept_cache, "저장 검색 n_kept": stored[q["id"]].get("n_kept"),
                     "측정 응답 남긴 사실": m["kept"], "측정 상위5=저장": m["top5_same_as_stored"], "측정 mode": m["mode"], "저장 mode": stored[q["id"]].get("mode")})
    diff_kept = [r for r in rows if r["캐시 응답 남긴 사실"] != r["측정 응답 남긴 사실"]]
    out[v] = {"표본": len(Q), "후보가 같아 캐시가 있는 문항": hit, "남긴 사실 수가 캐시 응답과 측정 응답에서 다른 문항": len(diff_kept),
              "그 문항": diff_kept, "상위5 다른 문항": [r for r in rows if not r["측정 상위5=저장"]]}
    print(f"[a28] {v}: 후보 같음 {hit}/50, 남긴 사실 수 다름 {len(diff_kept)}, 상위 5 다름 {[r['id'] for r in rows if not r['측정 상위5=저장']]}", flush=True)
json.dump(out, open(ROOT / "logs/a28_filter_diff.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
