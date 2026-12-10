"""법률 코퍼스 1단계: 관계 그래프 구축(HippoRAG2) — 추출이 끝난 뒤 (2026-12-08).
src/track_02/graphrag/hipporag2.build_graph_and_embeddings 를 그대로 부르고 코퍼스만 바꾼다.
  4b : 캐시 cache/track_02/hipporag2_4b_law_full (추출 openie_4b_law_full/openie)
  31b: 캐시 cache/track_02/hipporag2_law_full    (추출 hipporag2_law_full/openie)
안전 조건: 유사어 간선 계산(numpy 행렬 곱)의 CPU 스레드를 4개로 묶는다(12-07 PC 다운 뒤의 규칙). 임베딩은 GPU.
여유 메모리 6GB 미만이면 멈춘다. 계획서 6절의 비용 기록(임베딩 항목 수·시간, 전체 시간) → cache/track_02/law_graph_cost_{model}.json
실행: OPENBLAS_NUM_THREADS=4 python scripts/law/l1_graph.py 4b"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "4"
import json, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import torch                                                   # noqa: E402
torch.set_num_threads(4)


def guard():
    while True:
        avail = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
        if avail < 6000:
            print(f'[중단] 여유 메모리 {avail}MB', flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=guard, daemon=True).start()
import src.track_02.graphrag.hipporag2 as H                  # noqa: E402
model = sys.argv[1]; assert model in ("4b", "31b")
variant = "4b" if model == "4b" else ""
chunks = json.load(open(ROOT / "data/law_ko/chunks_law.json", encoding="utf-8"))
H.load_pp = lambda ds: ([c["text"] for c in chunks], [str(c["passage_id"]) for c in chunks], [])
cache, _, oe = H.paths("law_full", variant)
n_oe = len(list(oe.glob("*.json")))
assert n_oe == len(chunks), f"추출이 덜 끝났다: {n_oe}/{len(chunks)}"
cache.mkdir(parents=True, exist_ok=True)
LOG = []
_E = H.Embedder


class TimedEmbedder(_E):
    def encode(self, texts, *a, **k):
        t0 = time.time(); v = super().encode(texts, *a, **k)
        if not isinstance(texts, str):
            LOG.append({"items": len(texts), "seconds": round(time.time() - t0, 1)})
        return v


H.Embedder = TimedEmbedder
t0 = time.time()
g, ent_list, entities, facts, *_ = H.build_graph_and_embeddings("law_full", variant)
total = time.time() - t0
cost = {"model": model, "cache": cache.name, "documents": len(chunks), "entities": len(ent_list), "facts": len(facts),
        "graph_vertices": g.vcount(), "graph_edges": g.ecount(), "seconds_total": round(total, 1),
        "embedding_calls(엔티티, 트리플, 문서 순)": LOG, "embedding_seconds": round(sum(x["seconds"] for x in LOG), 1),
        "blas_threads": os.environ["OPENBLAS_NUM_THREADS"], "torch_threads": torch.get_num_threads()}
json.dump(cost, open(ROOT / f"cache/track_02/law_graph_cost_{model}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"[law-graph] {model}: 엔티티 {len(ent_list):,} 트리플 {len(facts):,} 그래프 V={g.vcount():,} E={g.ecount():,} 전체 {total:.0f}s "
      f"(임베딩 {cost['embedding_seconds']:.0f}s: " + ", ".join(f"{x['items']:,}개 {x['seconds']:.0f}s" for x in LOG) + ")", flush=True)
