"""판례 계수(pnw) 검정 (2026-12-10 사용자 요청). nongraphRAG-ko/analysis/h5_tests.py·scripts/finlaw/f6_h5.py 와 같은 기준·계산, 입력만 판례로 바꾼다.
입력: cache/track_02/pnw_sweep_law/{계열}_{law_single|law_multi|law_multi_hard}.json (l4_pnw_sweep.py: comp·comp_prf, l11_pnw_sweep8.py: 나머지 여섯), Vanilla RAG 검색 결과.
  R6  ① full(다중 도약 422) 최고점(같은 값이면 가장 작은 pnw)의 single 대 0.05, ② 최고점 single 대 Vanilla RAG,
      ③-1 full 2.0·5.0 대 full 최고점, ③-2 hard 정점과 hard 2.0·5.0 대 hard 정점
  R13 ④ 다중 도약 유지: full 최고점 대 0.05 의 full·hard R@5
  R7  full 최고 pnw 의 문항 단위 부트스트랩(2,000회, 시드 20261028) — 판정에 쓰지 않음
정답 = 질문 파일의 supporting_facts(법률 검색과 같음). 정확 McNemar 양측, 95% CI 는 짝지은 비율 차이의 정규 근사, 차이는 A − B (%p), 다중 비교 보정 없음.
판례 hard 는 "Vanilla RAG 가 두 판례를 다 찾지 못한 문항"(실험 쪽 정의, 280문항)이다.
출력: logs/l12_law_h5.md"""
# [공개본] 실험 작업본에서 바꾼 곳: 입력 폴더 cache/track_02/pnw_sweep_law → results/track_02/pnw_sweep_law. 실험 쪽 판례 hard 280문항 기준이라 그 파일이 없는 저장소에서는 돌지 않는다. 원고 값(hard 260)은 analysis/corpora_h4.py
import json, math
from math import comb
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
SW = ROOT / "results/track_02/pnw_sweep_law"
SERIES = [("comp", "comp"), ("noun", "noun"), ("gazcomp", "gazcomp(PMI)"), ("gazcomp_llm4b", "4B 증류"), ("gazcomp_llm", "31B 증류"),
          ("compsp", "compsp"), ("comp_prf", "comp + PRF(문장)"), ("gazcomp_llm4b_prf", "4B 증류 + PRF(문장)")]
SETS = {"law_single": "questions_law_single.json", "law_multi": "questions_law_multi.json", "law_multi_hard": "questions_law_multi_hard.json"}
FULL, HARD, SINGLE = "law_multi", "law_multi_hard", "law_single"
BASE, HIGH, N_BOOT, SEED = "0.05", ["2.0", "5.0"], 2000, 20261028


def mc(a, b):
    n = len(a); bb = sum(x and not y for x, y in zip(a, b)); cc = sum(y and not x for x, y in zip(a, b)); m = bb + cc
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(bb, cc) + 1)) / 2 ** m)
    d = (bb - cc) / n; se = math.sqrt(max(m - (bb - cc) ** 2 / n, 0)) / n
    return dict(ra=sum(a) / n, rb=sum(b) / n, bb=bb, cc=cc, diff=100 * d, lo=100 * (d - 1.96 * se), hi=100 * (d + 1.96 * se), p=p)


def fp(p):
    return "< .001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.9995 else "1")


def short(t, ci=False):
    s = f"{t['diff']:+.1f}"; s = f"**{s}**" if t["p"] < 0.05 else s
    return s + (f" [{t['lo']:+.1f}, {t['hi']:+.1f}]" if ci else "") + f" ({t['bb']}/{t['cc']}, p={fp(t['p'])})"


def peak(curve):
    top = max(curve.values()); ties = sorted((p for p, v in curve.items() if abs(v - top) < 1e-12), key=float)
    return ties[0], ties


def main():
    gold = {s: {q["id"]: set(map(str, q["supporting_facts"])) for q in json.load(open(ROOT / "data/law_ko" / f, encoding="utf-8"))} for s, f in SETS.items()}
    ids = {s: sorted(gold[s]) for s in gold}
    van = {x["id"]: bool(x["r5"]) for x in json.load(open(ROOT / "results/track_02/p1_retrieval/law_vanillarag_law_single.json", encoding="utf-8"))["items"]}
    vs = [van[i] for i in ids[SINGLE]]
    out = []; P = out.append
    P("# 판례 계수(pnw) 검정 (scripts/law/l12_h5.py, 행정문서 h5_tests.py 와 같은 기준, 굵은 글씨 = p < 0.05, 보정 없음)\n")
    P(f"Vanilla RAG law_single R@5 {sum(vs) / len(vs):.3f}. 최고점은 full(다중 도약 422) R@5 로 고른 점이라 ①·② 는 탐색적이다. "
      "hard 는 Vanilla RAG 가 두 판례를 다 찾지 못한 280문항이다.\n")
    rows, boot = [], []
    for key, name in SERIES:
        S = {s: json.load(open(SW / f"{key}_{s}.json", encoding="utf-8"))["top5"] for s in SETS}
        pnws = sorted(S[FULL], key=float)
        for s in SETS:
            assert set(S[s][BASE]) == set(ids[s]), (key, s)
        r5 = {s: {p: [gold[s][i] <= set(S[s][p][i]) for i in ids[s]] for p in pnws} for s in SETS}
        rate = lambda s, p: sum(r5[s][p]) / len(r5[s][p])  # noqa: E731
        best, ties = peak({p: rate(FULL, p) for p in pnws})
        hpk, hties = peak({p: rate(HARD, p) for p in pnws})
        rows.append(dict(name=name, best=best, ties=ties, hpk=hpk, hties=hties, curve={s: {p: rate(s, p) for p in pnws} for s in SETS},
                         r1=mc(r5[SINGLE][best], r5[SINGLE][BASE]), r2=mc(r5[SINGLE][best], vs),
                         r31={p: mc(r5[FULL][p], r5[FULL][best]) for p in HIGH},
                         r32={p: mc(r5[HARD][p], r5[HARD][hpk]) for p in HIGH if p != hpk},
                         r4={s: mc(r5[s][best], r5[s][BASE]) for s in (FULL, HARD)},
                         sbest=peak({p: rate(SINGLE, p) for p in pnws})))
        boot.append((name, best, pnws, np.array([[r5[FULL][p][j] for p in pnws] for j in range(len(ids[FULL]))], dtype=np.int32)))
    P("## pnw 별 R@5 곡선 (굵은 글씨 = full 최고점)\n")
    pn = sorted(rows[0]["curve"][FULL], key=float)
    P("| 계열 | 집합 | " + " | ".join(pn) + " |"); P("|:--|:--|" + "--:|" * len(pn))
    for r in rows:
        for s in SETS:
            P(f"| {r['name']} | {s} | " + " | ".join((f"**{r['curve'][s][p]:.3f}**" if (s == FULL and p == r['best']) else f"{r['curve'][s][p]:.3f}") for p in pn) + " |")
    P("\n## R6. 판정표 (R@5, 차이는 A − B %p, 괄호는 b/c 와 p)\n")
    P("| 계열 | full 최고 pnw | single (0.05 → 최고점) | ① 최고점 대 0.05 | ② 최고점 대 Vanilla [95% CI] | ③-1 full 2.0 대 최고점 | ③-1 full 5.0 대 최고점 | ③-2 hard 정점 | ③-2 hard 2.0 대 정점 | ③-2 hard 5.0 대 정점 |")
    P("|:--|--:|--:|:--|:--|:--|:--|--:|:--|:--|")
    tie = lambda b, t: b + (f" (동률 {','.join(t)})" if len(t) > 1 else "")  # noqa: E731
    for r in rows:
        h = [short(r["r32"][p]) if p in r["r32"] else "— (정점)" for p in HIGH]
        P(f"| {r['name']} | {tie(r['best'], r['ties'])} | {r['curve'][SINGLE][BASE]:.3f} → {r['curve'][SINGLE][r['best']]:.3f} | "
          f"{short(r['r1'])} | {short(r['r2'], ci=True)} | {short(r['r31']['2.0'])} | {short(r['r31']['5.0'])} | {tie(r['hpk'], r['hties'])} | {h[0]} | {h[1]} |")
    P("\n참고(판정에 쓰지 않음): single 곡선 자체의 최고점 — " + "; ".join(f"{r['name']} {r['sbest'][0]} ({r['curve'][SINGLE][r['sbest'][0]]:.3f})" for r in rows) + "\n")
    P("\n## R13. ④ 다중 도약 유지: full 최고점 대 0.05 (A = full 최고점, B = 0.05)\n")
    P("| 계열 | full 최고 pnw | full (0.05 → 최고점) | ④ full [95% CI] | hard (0.05 → 최고점) | ④ hard [95% CI] |"); P("|:--|--:|--:|:--|--:|:--|")
    for r in rows:
        c = [f"{r['curve'][s][BASE]:.3f} → {r['curve'][s][r['best']]:.3f} | {short(r['r4'][s], ci=True)}" for s in (FULL, HARD)]
        P(f"| {r['name']} | {r['best']} | {c[0]} | {c[1]} |")
    P(f"\n## R7. full 최고 pnw 의 부트스트랩 분포 (law_multi 문항 단위, {N_BOOT:,}회, 시드 {SEED}, 같은 값이면 가장 작은 pnw, 판정에 쓰지 않음)\n")
    P("| 계열 | 표본 최고점 | 최빈값 | " + " | ".join(pn) + " |"); P("|:--|--:|--:|" + "--:|" * len(pn))
    for name, best, ps, M in boot:
        idx = np.random.default_rng(SEED).integers(0, M.shape[0], size=(N_BOOT, M.shape[0]))
        share = np.bincount(M[idx].sum(axis=1).argmax(axis=1), minlength=len(ps)) / N_BOOT
        P(f"| {name} | {best} | {ps[int(share.argmax())]} | " + " | ".join(f"**{s:.1%}**" if p == best else (f"{s:.1%}" if s else "—") for p, s in zip(ps, share)) + " |")
    text = "\n".join(out) + "\n"
    (ROOT / "logs/l12_law_h5.md").write_text(text, encoding="utf-8"); print(text)


if __name__ == "__main__":
    main()
