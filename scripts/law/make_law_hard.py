"""판례 다중 도약 hard 260문항의 ID 목록을 만든다 (2026-12-10, 공유 문서 93.4·96.2·98.4).

정의(행정문서·금융·법률과 같음): 다중 도약 422문항(law_multi) 가운데 Vanilla RAG 상위 5개에 판례 B(docs[1])가 없는 문항.
원고의 판례 hard 값은 모두 law_multi 결과에서 이 목록으로 잘라 낸다.
실험 때 쓴 law_multi_hard 280문항(scripts/law/make_multi_hard.py, 두 판례를 다 찾지 못한 문항)과는 정의가 다르다. 공개 저장소에는 260문항만 둔다.

Vanilla RAG 의 law_multi 상위 5개는 다음 순서로 찾는다.
  1. results/track_02/p1_retrieval/law_vanillarag_law_multi.json (실험 때는 make_multi_hard.py 가 만들었다)
  2. --retrieve 를 주면 새로 검색해 1의 파일을 만든다: bge-m3, 문서 임베딩 cache/track_02/emb_law_full.npy, 내적 상위 5
     (scripts/law/l2_retrieve_nollm.py·make_multi_hard.py 의 Vanilla RAG 계산과 같다. 코퍼스 복원과 l1_index_nollm.py 가 먼저 필요)
  3. 결과 폴더 results/track_02/vanillarag_law_multi/predictions.json 의 retrieved
출력: data/law_ko/questions_law_hard_ids.json (질문 파일 순서). 이미 있으면 덮어쓰지 않고 같은지만 확인한다.
실행: python scripts/law/make_law_hard.py [--retrieve]"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RET = ROOT / "results/track_02/p1_retrieval/law_vanillarag_law_multi.json"
Q = json.load(open(ROOT / "data/law_ko/questions_law_multi.json", encoding="utf-8"))

if "--retrieve" in sys.argv:
    assert not RET.exists(), f"이미 있다: {RET}"
    import numpy as np
    import torch
    torch.set_num_threads(4)
    import src.track_02.linearrag.engine as E                  # noqa: E402
    from src.track_02.common.datasets import load_dataset      # noqa: E402
    P, QL = load_dataset("law_multi")
    pid = [p["id"] for p in P]
    assert json.load(open(E.CACHE / "emb_law_full_ids.json")) == pid
    PV = np.load(E.CACHE / "emb_law_full.npy").astype(np.float32)
    t0 = time.time()
    qv = np.asarray(E.Embedder().encode([q["question"] for q in QL], batch_size=64))
    rets = [[pid[i] for i in np.argsort(-(PV @ v))[:5]] for v in qv]
    items = [{"id": q["id"], "retrieved": r, "r5": int(set(map(str, q["supporting"])) <= set(r))} for q, r in zip(QL, rets)]
    json.dump({"system": "vanillarag", "dataset": "law_multi", "n": len(items), "r5": round(sum(x["r5"] for x in items) / len(items), 4),
               "seconds": round(time.time() - t0, 1), "items": items}, open(RET, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"Vanilla RAG law_multi 검색 → {RET.relative_to(ROOT)}")

if RET.exists():
    src = RET.relative_to(ROOT)
    V = {str(x["id"]): x["retrieved"] for x in json.load(open(RET, encoding="utf-8"))["items"]}
else:
    src = Path("results/track_02/vanillarag_law_multi/predictions.json")
    V = {str(r["id"]): r["retrieved"] for r in json.load(open(ROOT / src, encoding="utf-8"))}
ids = [q["id"] for q in Q if str(q["docs"][1]) not in set(map(str, V[q["id"]][:5]))]
out = ROOT / "data/law_ko/questions_law_hard_ids.json"
if out.exists():
    old = json.load(open(out, encoding="utf-8"))
    print(f"기존 목록과 {'같음' if old == ids else '다름'} ({len(old)} → {len(ids)})")
else:
    json.dump(ids, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"판례 hard {len(ids)}문항 / 다중 도약 {len(Q)}문항 (Vanilla RAG 상위 5: {src}) → {out.relative_to(ROOT)}")
