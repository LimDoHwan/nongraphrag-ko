# [admin2] 120.2-2 H4 확인용 정답률(2026-12-12, 122.3-3). 한 스레드 스윕의 comp·4B 증류 계열(PRF 없음)에서 admin2_full R@5 최고 계수와 기본값 0.05 를 견준다.
"""입력: results/track_02/admin2_seq1/{시스템}-sweepseq1-pnw{계수}_{집합}.json (a12 h4), admin2_seq1/h4_peaks.json
비교(정확 McNemar 양측, 보정 없음, 탐색적): 같은 계열의 최고 계수 대 0.05 — GPT-Acc, R@5, Contain × admin2_full·admin2_hard·admin_single.
대조: 0.05 의 상위 5가 한 스레드 본 검색(p1_retrieval_seq1, admin2)과 같은지, admin_single 은 원래 결과 폴더와 같은지.
출력: logs/a30_h4_confirm.md
실행: python scripts/admin2/a30_h4_confirm.py"""
import json, math, sys
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/track_02"; A = RES / "admin2_seq1"
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
peaks = J(A / "h4_peaks.json")
SER = {"comp": "linearrag-new-comp", "gazcomp_llm4b": "linearrag-new-gazcomp-llm4b"}


def mc(x, y):
    n = len(x); b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p); m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n; se = math.sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return b, c, 100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se), p


fp = lambda p: "< .001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.9995 else "1")  # noqa: E731
word = lambda d, p: (("우위 확인" if d > 0 else "열세 확인") if p < 0.05 else "차이 미확인")  # noqa: E731
L = ["# H4 확인용 정답률: 최고 계수 대 기본값 0.05 (scripts/admin2/a30_h4_confirm.py)\n",
     "한 스레드 스윕의 admin2_full R@5 로 고른 최고 계수(같으면 낮은 계수). 31B 답(QA_SYS, 출력 한도 2,000, 온도 0), gpt-4o-2024-08-06 판정. 정확 McNemar 양측, 보정 없음, 탐색적(최고점은 R@5 를 보고 고른 점).\n",
     "| 계열 | 최고 계수 | 집합 | 지표 | 최고 계수 | 0.05 | 최고만/0.05만 | 차이 [95% CI] (%p) | p | α 0.05 |", "|:--|:--|:--|:--|--:|--:|:--:|:--|:--|:--|"]
checks = []
for ser, sysname in SER.items():
    pk = peaks[ser]
    for ds in ("admin2_full", "admin2_hard", "admin_single"):
        hi = {x["id"]: x for x in J(A / f"{sysname}-sweepseq1-pnw{pk}_{ds}.json")}
        lo = {x["id"]: x for x in J(A / f"{sysname}-sweepseq1-pnw0.05_{ds}.json")}
        ids = sorted(lo)
        for key, lab in (("gpt4o", "GPT-Acc"), ("r5", "R@5"), ("contain", "Contain")):
            x = [bool(hi[i][key]) for i in ids]; y = [bool(lo[i][key]) for i in ids]
            b, c, d, l_, h_, p = mc(x, y)
            L.append(f"| {ser} | {pk} | {ds} | {lab} | {sum(x) / len(x):.3f} | {sum(y) / len(y):.3f} | {b}/{c} | {d:+.1f} [{l_:+.1f}, {h_:+.1f}] | {fp(p)} | {word(d, p)} |")
        if ds.startswith("admin2"):
            m = {x["id"]: x["retrieved"] for x in J(RES / f"p1_retrieval_seq1/admin2_{sysname}_{ds}.json")["items"]}
            checks.append(f"{ser} {ds}: 0.05 의 상위 5 = 한 스레드 본 검색 {sum(lo[i]['retrieved'] == m[i] for i in ids)}/{len(ids)}, "
                          f"GPT-Acc 0.05 {sum(lo[i]['gpt4o'] for i in ids) / len(ids):.3f} 대 본 결과표 {sum(x['gpt4o'] for x in J(A / f'{sysname}_{ds}.json')) / len(ids):.3f}")
        else:
            o = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in J(RES / f"{sysname}_admin_single/predictions.json")}
            og = {str(x["id"]): bool(x["gpt4o"]) for x in J(RES / f"{sysname}_admin_single/predictions.json")}
            checks.append(f"{ser} admin_single: 0.05 의 상위 5 = 원래 결과 폴더(옛 실행) {sum(lo[i]['retrieved'] == o[i] for i in ids)}/{len(ids)}, "
                          f"GPT-Acc 0.05 {sum(lo[i]['gpt4o'] for i in ids) / len(ids):.3f} 대 원래 {sum(og[i] for i in ids) / len(ids):.3f}")
src = {}
for f in A.glob("*-sweepseq1-*.json"):
    for x in J(f):
        src[x.get("judge_source", "?").split("(")[0]] = src.get(x.get("judge_source", "?").split("(")[0], 0) + 1
L += ["\n대조:", *[f"- {c}" for c in checks], f"\n판정 출처(문항 수, 확인용 파일 전체): {src}"]
(ROOT / "logs/a30_h4_confirm.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
