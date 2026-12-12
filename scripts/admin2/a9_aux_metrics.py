# [admin2] 115.3 공통의 보조 지표: A1~A3 비교쌍을 R@5·Contain 으로도 낸다(2026-12-12, 공유 문서 118절). 판정 문구는 붙이지 않는다.
"""입력: 원래 실행(4스레드 검색, 115.3대로 판정한 것)
  R@5     results/track_02/p1_retrieval/admin2_{시스템}_{admin2_full|admin2_hard}.json 의 items[].r5 (passage_id 기준)
  Contain results/track_02/p1_answers/{시스템}_{admin2_full|admin2_hard}.json 의 contain
검정: 정확 McNemar 양측, 95% CI = 차이 ± 1.96·sqrt(b+c − (b−c)²/n)/n (a5_results.py 와 같음).
출력: logs/a9_admin2_aux.md"""
import json, math, sys
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/track_02"
V, G31, G4, NOUN, COMP, COMPSP = "vanillarag", "graphrag-org-fix", "graphrag-4b-fix", "linearrag-new-noun", "linearrag-new-comp", "linearrag-new-compsp"
PMI, D4, D31 = "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm4b", "linearrag-new-gazcomp-llm"
NAME = {V: "Vanilla RAG", G31: "31B 그래프", G4: "4B 그래프", NOUN: "noun", COMP: "comp", COMPSP: "compsp", PMI: "통계 사전", D4: "4B 증류 사전", D31: "31B 증류 사전"}
GROUPS = [("A1", [(COMP, V), (PMI, V)], ["admin2_full"]),
          ("A2", [(COMPSP, COMP), (COMPSP, NOUN)], ["admin2_full", "admin2_hard"]),
          ("A3", [(COMP, G31), (PMI, G31), (PMI, D4), (PMI, D31)], ["admin2_full", "admin2_hard"])]
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731


def mc(x, y):
    n = len(x); b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p); m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n; se = math.sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return b, c, 100 * d, (100 * (d - 1.96 * se), 100 * (d + 1.96 * se)), p


fp = lambda p: "< .001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.9995 else "1")  # noqa: E731


def vec(s, ds, metric):
    if metric == "R@5":
        d = {str(x["id"]): bool(x["r5"]) for x in J(RES / "p1_retrieval" / f"admin2_{s}_{ds}.json")["items"]}
    else:
        d = {str(x["id"]): bool(x["contain"]) for x in J(RES / "p1_answers" / f"{s}_{ds}.json")}
    return d


L = ["# 행정문서 새 다중 도약(admin2): A1~A3 비교쌍의 보조 지표 R@5·Contain (scripts/admin2/a9_aux_metrics.py)\n",
     "115.3 공통의 보조 지표. 원래 실행(4스레드 검색). 판정 문구는 붙이지 않는다(가설 판정은 GPT-Acc). 차이 = A − B (%p).\n",
     "| 묶음 | 비교 (A 대 B) | 집합 | R@5 A / B | R@5 차이 [95% CI] (A만/B만), p | Contain A / B | Contain 차이 [95% CI] (A만/B만), p |",
     "|:--|:--|:--|:--|:--|:--|:--|"]
for g, pairs, sets in GROUPS:
    for a, b in pairs:
        for ds in sets:
            cells = []
            for metric in ("R@5", "Contain"):
                va, vb = vec(a, ds, metric), vec(b, ds, metric)
                ids = sorted(va); assert set(ids) == set(vb)
                x, y = [va[i] for i in ids], [vb[i] for i in ids]
                r = mc(x, y)
                cells += [f"{sum(x) / len(x):.3f} / {sum(y) / len(y):.3f}", f"{r[2]:+.1f} [{r[3][0]:+.1f}, {r[3][1]:+.1f}] ({r[0]}/{r[1]}), {fp(r[4])}"]
            L.append(f"| {g} | {NAME[a]} 대 {NAME[b]} | {ds} | " + " | ".join(cells) + " |")
out = ROOT / "logs/a9_admin2_aux.md"; out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L)); print(f"저장: {out}")
