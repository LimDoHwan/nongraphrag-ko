# [admin2] scripts/finlaw/f1_graph.py 를 행정문서 새 다중 도약 집합(admin2_full, 11,072문단)으로 옮긴 것(2026-12-11, 공유 문서 115·116절). 계산은 같고 코퍼스·사전 경로·출력 이름만 바꿨다.
"""admin2 관계 그래프 구축(HippoRAG2). 원래 설명(금융·법률 판):
src/track_02/graphrag/hipporag2.build_graph_and_embeddings 를 그대로 부른다. 그래프는 코퍼스별(finlaw_full, finlaw_single)이다.
  4b : 캐시 cache/track_02/hipporag2_4b_{코퍼스} (추출 openie_4b_{코퍼스}/openie)
  31b: 캐시 cache/track_02/hipporag2_{코퍼스}    (추출 hipporag2_{코퍼스}/openie)
안전 조건: 유사어 간선 계산(numpy 행렬 곱)의 CPU 스레드를 4개로 묶는다(12-07 PC 다운 뒤의 규칙). 임베딩은 GPU.
여유 메모리 6GB 미만이면 멈춘다. 계획서 6절의 비용 기록(임베딩 항목 수·시간, 전체 시간) → cache/track_02/admin2_graph_cost_{model}_{코퍼스}.json
실행: python scripts/finlaw/f1_graph.py 4b finlaw_full"""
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
model, DS = sys.argv[1], sys.argv[2]; assert model in ("4b", "31b") and DS == "admin2_full"
variant = "4b" if model == "4b" else ""
from src.track_02.common.datasets import load_dataset   # noqa: E402
_P, _ = load_dataset(DS)
chunks = _P
H.load_pp = lambda ds: ([p["text"] for p in _P], [p["id"] for p in _P], [])
cache, _, oe = H.paths(DS, variant)
assert not (cache / "graph_meta.json").exists(), f"그래프가 이미 있다: {cache}"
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
g, ent_list, entities, facts, *_ = H.build_graph_and_embeddings(DS, variant)
total = time.time() - t0
cost = {"model": model, "cache": cache.name, "documents": len(chunks), "entities": len(ent_list), "facts": len(facts),
        "graph_vertices": g.vcount(), "graph_edges": g.ecount(), "seconds_total": round(total, 1),
        "embedding_calls(엔티티, 트리플, 문서 순)": LOG, "embedding_seconds": round(sum(x["seconds"] for x in LOG), 1),
        "blas_threads": os.environ["OPENBLAS_NUM_THREADS"], "torch_threads": torch.get_num_threads()}
json.dump(cost, open(ROOT / f"cache/track_02/admin2_graph_cost_{model}_{DS}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"[admin2-graph] {model} {DS}: 엔티티 {len(ent_list):,} 트리플 {len(facts):,} 그래프 V={g.vcount():,} E={g.ecount():,} 전체 {total:.0f}s "
      f"(임베딩 {cost['embedding_seconds']:.0f}s: " + ", ".join(f"{x['items']:,}개 {x['seconds']:.0f}s" for x in LOG) + ")", flush=True)
