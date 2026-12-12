# [admin2] scripts/finlaw/f2_retrieve_graph.py 를 행정문서 새 다중 도약 집합(admin2_full, 11,072문단)으로 옮긴 것(2026-12-11, 공유 문서 115·116절). 계산은 같고 코퍼스·사전 경로·출력 이름만 바꿨다.
"""admin2 관계 그래프 검색(31B 필터 필요). 원래 설명(금융·법률 판): scripts/law/l2_retrieve_graph.py 와 같고 코퍼스만 바꾼다.
hipporag2.run_retrieve_orig(원본 필터 프롬프트 + 원본 출발 가중치 + 사실 간선 2배, 원고 채택 조합 45·47절)를 그대로 부른다.
  graph = org(31B 그래프, hipporag2_{코퍼스}) | 4b(4B 그래프, hipporag2_4b_{코퍼스})
  finlaw_full : 다중 도약 303문항 검색, finlaw_hard 104문항은 full 결과에서 잘라 쓴다
  finlaw_single: 단일 도약 300문항
출력: results/track_02/p1_retrieval/finlaw_graphrag-{graph}-fix_{set}.json
실행: python scripts/finlaw/f2_retrieve_graph.py org finlaw_full [--workers 8]   (31B 서버 필요)"""
import argparse, json, os, sys
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import torch                                                   # noqa: E402
torch.set_num_threads(2)
import src.track_02.graphrag.hipporag2 as H                   # noqa: E402
from src.track_02.common.datasets import load_dataset          # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("graph", choices=["org", "4b"]); ap.add_argument("dataset", choices=["admin2_full"])
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
C = ROOT / "cache/track_02"; OUT = ROOT / "results/track_02/p1_retrieval"
variant = {"org": "", "4b": "4b"}[a.graph]
name = f"graphrag-{a.graph}-fix"
P, Q = load_dataset(a.dataset)
texts, pids = [p["text"] for p in P], [p["id"] for p in P]
sets = [a.dataset, "admin2_hard"]
for s in sets:
    assert not (OUT / f"admin2_{name}_{s}.json").exists(), f"이미 있다: admin2_{name}_{s}"
hard = {q["id"] for q in load_dataset("admin2_hard")[1]}
H.load_pp = lambda ds, Q=Q: (texts, pids, Q)
tmp = C / "p5_diag" / f"admin2_graph_tmp_{a.graph}_{a.dataset}.json"
tmp.parent.mkdir(parents=True, exist_ok=True)
if tmp.exists():
    tmp.unlink()
H.run_retrieve_orig(a.dataset, a.workers, variant=variant, out=tmp, fact_edge=2)
d = json.load(open(tmp, encoding="utf-8")); tmp.unlink()
for ds2, items in ((a.dataset, d["items"]),) + ((("admin2_hard", [x for x in d["items"] if x["id"] in hard]),) if hard else ()):
    sc = [x["r5"] for x in items]
    json.dump({"system": name, "dataset": ds2, "n": len(items), "r5": round(sum(sc) / len(sc), 4), "method": d["method"], "items": items},
              open(OUT / f"admin2_{name}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[admin2-graph-retrieve] {name} {ds2}: n={len(items)} R@5={sum(sc) / len(sc):.3f} 벡터 검색 대체={sum(x['mode'] != 'ppr' for x in items)}", flush=True)
