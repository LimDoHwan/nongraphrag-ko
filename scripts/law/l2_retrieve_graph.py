"""법률 코퍼스 2단계: 관계 그래프 검색 — 31B 필터가 필요하다 (2026-12-08).
hipporag2.run_retrieve_orig(원본 필터 프롬프트 + 원본 출발 가중치 + 사실 간선 2배, 행정문서의 채택 조합과 같다)를 그대로 부르고,
질문만 집합(law_multi, law_single)마다 바꿔 넣는다. law_multi_hard 는 law_multi 결과에서 잘라 쓴다. 그래프 이름의 law_full 은 코퍼스 이름이다.
  graph = org(31B 그래프) | 4b | 4bnocase | 31bnocase (사건번호 엔티티를 지운 대조, scripts/law/l1_nocase.py)
출력: results/track_02/p1_retrieval/law_graphrag-{graph}-fix_{set}.json
실행: python scripts/law/l2_retrieve_graph.py 4b [--multi] [--workers 8]   (31B 서버 필요. 인자 없음: 단일 도약, --multi: 다중 도약. 12-09 이름 바꿈: --v2 → --multi, 처음 만든 다중 도약 424문항 분기는 뺌, 공유 문서 84절)"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import torch                                                   # noqa: E402
torch.set_num_threads(2)
import src.track_02.graphrag.hipporag2 as H                   # noqa: E402
from src.track_02.common.datasets import load_dataset          # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("graph", choices=["org", "4b", "4bnocase", "31bnocase"]); ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--multi", action="store_true", help="다중 도약(law_multi, hard 는 law_multi_hard 로 잘라 씀, 공유 문서 79절). 없으면 단일 도약")
a = ap.parse_args()
C = ROOT / "cache/track_02"; OUT = ROOT / "results/track_02/p1_retrieval"
variant = {"org": "", "4b": "4b", "4bnocase": "4bnocase", "31bnocase": "31bnocase"}[a.graph]
if a.graph.endswith("nocase"):
    _paths = H.paths
    H.paths = lambda ds, v="": (C / f"hipporag2_{v}_{ds}", ROOT / "results/track_02" / f"graphrag-{v}_{ds}", C / f"openie_{v}_{ds}/openie") if v == variant else _paths(ds, v)
chunks = json.load(open(ROOT / "data/law_ko/chunks_law.json", encoding="utf-8"))
texts, pids = [c["text"] for c in chunks], [str(c["passage_id"]) for c in chunks]
FULL, HARD = "law_multi", "law_multi_hard"
_, QH = load_dataset(HARD); hard = {q["id"] for q in QH}
for dset in ((FULL,) if a.multi else ("law_single",)):
    _, Q = load_dataset(dset)
    H.load_pp = lambda ds, Q=Q: (texts, pids, Q)
    tmp = C / "p5_diag" / f"law_graph_tmp_{a.graph}_{dset}.json"
    if tmp.exists():
        tmp.unlink()
    H.run_retrieve_orig("law_full", a.workers, variant=variant, out=tmp, fact_edge=2)
    d = json.load(open(tmp, encoding="utf-8")); tmp.unlink()
    name = f"graphrag-{a.graph}-fix"
    for ds2, items in ((dset, d["items"]),) + (((HARD, [x for x in d["items"] if x["id"] in hard]),) if dset == FULL else ()):
        sc = [x["r5"] for x in items]
        json.dump({"system": name, "dataset": ds2, "n": len(items), "r5": round(sum(sc) / len(sc), 4), "method": d["method"], "items": items},
                  open(OUT / f"law_{name}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[law-graph-retrieve] {name} {ds2}: n={len(items)} R@5={sum(sc) / len(sc):.3f} 벡터 검색 대체={sum(x['mode'] != 'ppr' for x in items)}", flush=True)
