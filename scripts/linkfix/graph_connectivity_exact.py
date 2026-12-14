"""scripts/graph_connectivity.py 의 연결성 지표를 완전 일치 규칙(link_exact, 공유 문서 137.5)의 끈으로 다시 센다 (2026-12-14, 139.3-3). 파일만 읽음.
고친 규칙에서는 추출 기록(ner.json 의 p2e)에 있는 (문서, 엔티티) 쌍마다 끈이 생긴다(원문 → 공백 지운 글자 → 1 순서로 센 횟수는 무게에만 쓰임).
그래서 다리 엔티티 = 추출 기록상 2개 이상 문서에 나온 엔티티, 끈 없는 언급 = 0 이다. 원래 규칙의 값(원문에 글자 그대로 있을 때만 끈)도 같은 표에 함께 적는다.
지표 정의·코퍼스·추출 방식은 원래 스크립트와 같다(wiki_ko_v2, admin2_full × nnp·noun·comp·compsp, 허브 = 문서의 5% 이상).
출력: results/track_02/linkfix_exact/graph_connectivity.csv (원래 규칙·고친 규칙 두 줄씩)
실행: python scripts/linkfix/graph_connectivity_exact.py"""
import csv, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset  # noqa: E402
HUB_FRAC = 0.05
rows = []
for ds in ("wiki_ko_v2", "admin2_full"):
    passages = load_dataset(ds)[0]; texts = {str(p["id"]): p["text"] for p in passages}; n_doc = len(passages)
    for mode in ("nnp", "noun", "comp", "compsp"):
        p2e = json.load(open(ROOT / f"cache/track_02/linrag_{mode}_{ds}/ner.json"))["p2e"]
        if not set(texts) & set(p2e):
            texts = {str(i): p["text"] for i, p in enumerate(passages)}
        uniq = {e for es in p2e.values() for e in es}
        mentions = sum(len(set(es)) for es in p2e.values())
        for rule in ("원래(원문 글자 대조)", "고친 규칙(추출 기록)"):
            df, orphan = Counter(), 0
            for pid, ents in p2e.items():
                for e in set(ents):
                    if rule.startswith("고친") or texts[pid].count(e) > 0:
                        df[e] += 1
                    else:
                        orphan += 1
            bridge = {e for e, c in df.items() if c >= 2}
            edges = sum(df.values()); hub_edges = sum(c for c in df.values() if c >= HUB_FRAC * n_doc)
            isolated = sum(1 for es in p2e.values() if not (set(es) & bridge))
            r = {"dataset": ds, "extract": mode, "rule": rule, "documents": len(p2e), "unique_entities": len(uniq), "bridge_entities": len(bridge),
                 "hub_edge_ratio": round(hub_edges / edges, 4), "unlinked_mention_ratio": round(orphan / mentions, 4),
                 "isolated_doc_ratio": round(isolated / len(p2e), 4), "entities_per_doc": round(mentions / len(p2e), 2),
                 "linked_entities_per_doc": round(edges / len(p2e), 2)}
            rows.append(r); print(r, flush=True)
        del p2e
out = ROOT / "results/track_02/linkfix_exact/graph_connectivity.csv"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("저장:", out.relative_to(ROOT))
