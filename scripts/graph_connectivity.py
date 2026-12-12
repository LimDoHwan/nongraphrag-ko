"""추출 방식별 엔티티 그래프 연결성 지표 (탐색적 분석, 2026-10-10).

LinearRAG engine._build_graph 와 같은 규칙(text.count(e) > 0 일 때만 문서–엔티티 끈)으로
캐시된 추출 결과(cache/track_02/linrag_{mode}_{dataset}/ner.json 의 p2e)에서 다음을 센다.

  - 고유 엔티티     : 추출된 서로 다른 엔티티 문자열 수
  - 다리 엔티티     : 2개 이상의 문서와 끈으로 이어진 엔티티 수
  - 허브 끈 비율    : 전체 문서–엔티티 끈 중, 문서의 5% 이상과 이어진 엔티티에 걸린 끈의 비율
  - 끈 없는 언급    : (문서, 엔티티) 언급 중 원문에 그 문자열이 그대로 없어 끈이 생기지 않은 비율
  - 다리 없는 문서  : 다리 엔티티와 하나도 이어지지 않은 문서의 비율 (그래프에서 고립)
  - 문서당 엔티티   : 문서 하나에서 추출된 서로 다른 엔티티 수의 평균 (끈 유무와 무관, 2026-11-02 추가)
  - 문서당 끈       : 문서 하나가 엔티티와 이어진 끈 수의 평균 (2026-11-02 추가)

wiki_ko 는 논문 결과와 같은 wiki_ko_v2 색인("번호:본문" 유지, 2026-10-15 재실행)을 읽는다.
행정문서는 2026-12-12부터 새 다중 도약 집합의 코퍼스(admin2_full, 11,072문단)를 읽는다(공유 문서 132절. 옛 코퍼스 10,554문서의 값은 git 이력에 있음).
인접 문단 간선(문서–문서)은 엔티티를 거치지 않으므로 이 지표에 들어가지 않는다.

탐색 조건 compsp 의 연결성 표(results/track_02/explore_compsp_connectivity.csv, comp 대 compsp)도 같은 캐시에서 만든다(2026-12-12).
  - 다리(문장 층): 원문 확인 없이 2개 이상 문서에서 추출된 엔티티 수(문장 노드는 추출된 엔티티와 원문 확인 없이 이어지므로).
    처음 값(2026-10-17)은 scripts/explore_compsp/conn_pieces.py 가 원문을 다시 형태소 분석해 셌고, 캐시에서 센 이 값과 네 칸 모두 같다.

실행: python scripts/graph_connectivity.py
결과: 화면 출력과 함께 results/track_02/graph_connectivity.csv, explore_compsp_connectivity.csv 에 저장한다.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset  # noqa: E402

HUB_FRAC = 0.05


def main():
    rows, explore = [], []
    for ds in ("wiki_ko_v2", "admin2_full"):
        passages = load_dataset(ds)[0]
        texts = {str(p["id"]): p["text"] for p in passages}
        n_doc = len(passages)
        for mode in ("nnp", "noun", "comp", "compsp"):
            p2e = json.load(open(ROOT / f"cache/track_02/linrag_{mode}_{ds}/ner.json"))["p2e"]
            if not set(texts) & set(p2e):  # wiki_ko 캐시는 순번 키
                texts = {str(i): p["text"] for i, p in enumerate(passages)}
            df, mentions, orphan = Counter(), 0, 0
            for pid, ents in p2e.items():
                for e in set(ents):
                    mentions += 1
                    if texts[pid].count(e) > 0:
                        df[e] += 1
                    else:
                        orphan += 1
            uniq = {e for es in p2e.values() for e in es}
            bridge = {e for e, c in df.items() if c >= 2}
            edges = sum(df.values())
            hub_edges = sum(c for c in df.values() if c >= HUB_FRAC * n_doc)
            isolated = sum(1 for pid, es in p2e.items() if not (set(es) & bridge))
            print(f"{ds:10s} {mode:5s} 고유 {len(uniq):7,d}  다리 {len(bridge):6,d}  "
                  f"허브끈 {hub_edges / edges:.1%}  끈없는언급 {orphan / mentions:.1%}  "
                  f"다리없는문서 {isolated / len(p2e):.1%}  문서당 엔티티 {mentions / len(p2e):.2f}  "
                  f"문서당 끈 {edges / len(p2e):.2f}")
            if mode in ("comp", "compsp"):
                sdf = Counter(e for es in p2e.values() for e in set(es))
                explore.append({"dataset": ds, "extract": mode, "unique_entities": len(uniq), "bridge_entities": len(bridge),
                                "bridge_entities_sentence_layer": sum(1 for c in sdf.values() if c >= 2),
                                "hub_edge_ratio": f"{hub_edges / edges:.3f}", "unlinked_mention_ratio": f"{orphan / mentions:.3f}",
                                "isolated_doc_ratio": f"{isolated / len(p2e):.3f}", "entities_per_doc": f"{mentions / len(p2e):.1f}"})
            if mode == "compsp":
                continue
            rows.append({"dataset": ds, "extract": mode, "documents": len(p2e), "unique_entities": len(uniq),
                         "bridge_entities": len(bridge), "hub_edge_ratio": round(hub_edges / edges, 4),
                         "unlinked_mention_ratio": round(orphan / mentions, 4),
                         "isolated_doc_ratio": round(isolated / len(p2e), 4),
                         "entities_per_doc": round(mentions / len(p2e), 2),
                         "linked_entities_per_doc": round(edges / len(p2e), 2)})
    for name, rs in (("graph_connectivity.csv", rows), ("explore_compsp_connectivity.csv", explore)):
        out = ROOT / "results" / "track_02" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        print(f"저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
