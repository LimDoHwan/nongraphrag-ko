# [공개본] 원고 쪽 tools/multi151/corpus_signals.py 를 저장소 경로로 옮긴 것이다(README 9절, 재현 수준 ②: 복원한 코퍼스와 다시 만든 색인 캐시가 필요). 계산은 같다.
"""네 코퍼스에서 '문서만 보고 미리 잴 수 있는 지표'를 같은 방식으로 계산한다(읽기만, 탐색).
실행: python scripts/corpus_signals/corpus_signals.py"""
import json, statistics as st
from pathlib import Path
C = Path(__file__).resolve().parents[2] / "cache/track_02"   # 다시 만든 색인 캐시(linrag_{nnp,noun,comp}_*)
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
# 2026-12-12(공유 문서 132절): 행정문서는 새 다중 도약 집합의 코퍼스(11,072문단, 색인 캐시 linrag_*_admin2_full)
for nm, key in (("위키", "wiki_ko_v2"), ("행정문서", "admin2_full"), ("금융·법률", "finlaw_full"), ("판례", "law_full")):
    out = [f"{nm:6s}"]
    stats = {}
    for m in ("nnp", "noun", "comp"):
        p2e = J(C / f"linrag_{m}_{key}" / "ner.json")["p2e"]
        n = len(p2e); df = {}
        tok = 0
        for es in p2e.values():
            tok += len(es)
            for e in set(es):
                df[e] = df.get(e, 0) + 1
        stats[m] = (n, df, tok)
    n, dfn, _ = stats["noun"]; _, dfp, _ = stats["nnp"]; _, dfc, _ = stats["comp"]
    per_n = sum(dfn.values()) / n; per_p = sum(dfp.values()) / n
    hub50 = sum(v > 0.5 * n for v in dfc.values()); hub20 = sum(v > 0.2 * n for v in dfc.values()); hub5 = sum(v > 0.05 * n for v in dfc.values())
    # 문단의 엔티티가 얼마나 드문가: 문단마다 '10개 이하 문단에만 나오는 comp 엔티티'의 수
    p2e = J(C / f"linrag_comp_{key}" / "ner.json")["p2e"]
    rare = [sum(1 for e in set(es) if dfc[e] <= 10) for es in p2e.values()]
    share_rare = [sum(1 for e in set(es) if dfc[e] <= 10) / max(len(set(es)), 1) for es in p2e.values()]
    print(f"{nm:6s} 문단 {n:6,d} | 문단당 고유명사 {per_p:.1f} / 명사 {per_n:.1f} = {per_p/per_n:.3f} | 서로 다른 명사 {len(dfn):,} (문단당 {len(dfn)/n:.2f}) | comp 엔티티 가운데 문단의 50%·20%·5% 넘게 나오는 것 {hub50}·{hub20}·{hub5} | 문단의 comp 엔티티 가운데 드문 것(10개 이하 문단) 비율 중앙값 {st.median(share_rare):.2f}, 개수 중앙값 {st.median(rare):.0f}")
