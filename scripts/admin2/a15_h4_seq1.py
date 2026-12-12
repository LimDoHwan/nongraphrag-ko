# [admin2] a6_h4.py 를 한 스레드 스윕(a11)으로 다시 낸 판(2026-12-12, 공유 문서 120.1-3·120.3-2·122절). 계산은 a6 그대로, 입력과 출력만 바꿨다:
#   스윕 = cache/track_02/pnw_sweep_admin2_seq1/, cache/track_02/pnw_sweep_seq1/(admin_single), 출력 = logs/a15_admin2_h4_seq1.md
# [admin2] scripts/finlaw/f6_h5.py 를 행정문서 새 다중 도약 집합으로 옮긴 것(2026-12-11, 공유 문서 115.3 H4·116.2-6). 계산은 같다. 출력: logs/a6_admin2_h4.md
"""금융·법률(151) H5 검정 (2026-12-10, 공유 문서 86.3 H5). nongraphRAG-ko/analysis/h5_tests.py 와 같은 기준·계산, 입력만 151 로 바꾼다.
입력: cache/track_02/pnw_sweep_finlaw/{계열}_{finlaw_single|finlaw_full|finlaw_hard}.json (f4_pnw_sweep.py), Vanilla RAG 검색 결과.
  R6  ① full 최고점(같은 값이면 가장 작은 pnw)의 single 대 0.05, ② 최고점 single 대 Vanilla RAG,
      ③-1 full 2.0·5.0 대 full 최고점, ③-2 hard 정점과 hard 2.0·5.0 대 hard 정점
  R13 ④ 다중 도약 유지: full 최고점 대 0.05 의 full·hard R@5
  R7  full 최고 pnw 의 문항 단위 부트스트랩(2,000회, 시드 20261028) — 판정에 쓰지 않음
  (행정문서의 R5 확인용 GPT-Acc 는 151 에 해당 응답이 없어 뺀다.)
정확 McNemar 양측, 95% CI 는 짝지은 비율 차이의 정규 근사(common.mcnemar 와 같은 식), 차이는 A − B (%p), 다중 비교 보정 없음.
출력: logs/f6_finlaw_h5.md"""
import json, math
from math import comb
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
SW = ROOT / "cache/track_02/pnw_sweep_admin2_seq1"; SW1 = ROOT / "cache/track_02/pnw_sweep_seq1"   # 단일 도약은 기존 admin_single 스윕
SERIES = [("comp", "comp"), ("noun", "noun"), ("gazcomp", "gazcomp(PMI)"), ("gazcomp_llm4b", "4B 증류"), ("gazcomp_llm", "31B 증류"),
          ("compsp", "compsp"), ("comp_prf", "comp + PRF(문장)"), ("gazcomp_llm4b_prf", "4B 증류 + PRF(문장)")]
SETS = {"finlaw_single": None, "finlaw_full": "questions_admin2_full.json", "finlaw_hard": "questions_admin2_hard.json"}   # 이름표는 옮긴 코드 그대로: finlaw_single = admin_single, finlaw_full = admin2_full, finlaw_hard = admin2_hard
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
    gold = {s: {q["id"]: set(map(str, q["supporting_facts"])) for q in json.load(open(ROOT / "data/admin_ko" / f, encoding="utf-8"))} for s, f in SETS.items() if f}
    gold["finlaw_single"] = {x["id"]: set(map(str, x["supporting"])) for x in json.load(open(ROOT / "results/track_02/vanillarag_admin_single/predictions.json", encoding="utf-8"))}
    ids = {s: sorted(gold[s]) for s in gold}
    van = {x["id"]: gold["finlaw_single"][x["id"]] <= set(map(str, x["retrieved"][:5])) for x in json.load(open(ROOT / "results/track_02/vanillarag_admin_single/predictions.json", encoding="utf-8"))}
    vs = [van[i] for i in ids["finlaw_single"]]
    out = []; P = out.append
    P("# 행정문서 새 다중 도약(admin2) H4 검정 (한 스레드 스윕, scripts/admin2/a15_h4_seq1.py = a6_h4.py 와 같은 계산, 굵은 글씨 = p < 0.05, 보정 없음)\n")
    P("표의 single = admin_single 300문항(한 스레드 스윕 cache/track_02/pnw_sweep_seq1/), full = admin2_full 312, hard = admin2_hard 87. 최고점은 admin2_full 로 정한다(공유 문서 116.2-6).\n")
    P(f"Vanilla RAG admin_single R@5 {sum(vs) / len(vs):.3f}. 최고점은 full R@5 로 고른 점이라 ①·② 는 탐색적이다.\n")
    rows, boot = [], []
    for key, name in SERIES:
        S = {s: json.load(open(SW / f"{key}_{s.replace('finlaw_full', 'admin2_full').replace('finlaw_hard', 'admin2_hard')}.json", encoding="utf-8"))["top5"] for s in ("finlaw_full", "finlaw_hard")}
        S["finlaw_single"] = json.load(open(SW1 / f"{key}_admin_single.json", encoding="utf-8"))["top5"]
        pnws = sorted(S["finlaw_full"], key=float)
        r5 = {s: {p: [gold[s][i] <= set(S[s][p][i]) for i in ids[s]] for p in pnws} for s in SETS}
        rate = lambda s, p: sum(r5[s][p]) / len(r5[s][p])  # noqa: E731
        best, ties = peak({p: rate("finlaw_full", p) for p in pnws})
        hpk, hties = peak({p: rate("finlaw_hard", p) for p in pnws})
        rows.append(dict(name=name, best=best, ties=ties, hpk=hpk, hties=hties, curve={s: {p: rate(s, p) for p in pnws} for s in SETS},
                         r1=mc(r5["finlaw_single"][best], r5["finlaw_single"][BASE]), r2=mc(r5["finlaw_single"][best], vs),
                         r31={p: mc(r5["finlaw_full"][p], r5["finlaw_full"][best]) for p in HIGH},
                         r32={p: mc(r5["finlaw_hard"][p], r5["finlaw_hard"][hpk]) for p in HIGH if p != hpk},
                         r4={s: mc(r5[s][best], r5[s][BASE]) for s in ("finlaw_full", "finlaw_hard")}))
        boot.append((name, best, pnws, np.array([[r5["finlaw_full"][p][j] for p in pnws] for j in range(len(ids["finlaw_full"]))], dtype=np.int32)))
    P("## pnw 별 R@5 곡선\n")
    pn = sorted(rows[0]["curve"]["finlaw_full"], key=float)
    P("| 계열 | 집합 | " + " | ".join(pn) + " |"); P("|:--|:--|" + "--:|" * len(pn))
    for r in rows:
        for s in SETS:
            P(f"| {r['name']} | {s} | " + " | ".join((f"**{r['curve'][s][p]:.3f}**" if (s == 'finlaw_full' and p == r['best']) else f"{r['curve'][s][p]:.3f}") for p in pn) + " |")
    P("\n## R6. H4 판정표 (원고 <표 37>과 같은 꼴, R@5, 차이는 A − B %p, 괄호는 b/c 와 p)\n")
    P("| 계열 | full 최고 pnw | single (0.05 → 최고점) | ① 최고점 대 0.05 | ② 최고점 대 Vanilla [95% CI] | ③-1 full 2.0 대 최고점 | ③-1 full 5.0 대 최고점 | ③-2 hard 정점 | ③-2 hard 2.0 대 정점 | ③-2 hard 5.0 대 정점 |")
    P("|:--|--:|--:|:--|:--|:--|:--|--:|:--|:--|")
    tie = lambda b, t: b + (f" (동률 {','.join(t)})" if len(t) > 1 else "")  # noqa: E731
    for r in rows:
        h = [short(r["r32"][p]) if p in r["r32"] else "— (정점)" for p in HIGH]
        P(f"| {r['name']} | {tie(r['best'], r['ties'])} | {r['curve']['finlaw_single'][BASE]:.3f} → {r['curve']['finlaw_single'][r['best']]:.3f} | "
          f"{short(r['r1'])} | {short(r['r2'], ci=True)} | {short(r['r31']['2.0'])} | {short(r['r31']['5.0'])} | {tie(r['hpk'], r['hties'])} | {h[0]} | {h[1]} |")
    P("\n## R13. ④ 다중 도약 유지: full 최고점 대 0.05 (A = full 최고점, B = 0.05)\n")
    P("| 계열 | full 최고 pnw | full (0.05 → 최고점) | ④ full [95% CI] | hard (0.05 → 최고점) | ④ hard [95% CI] |"); P("|:--|--:|--:|:--|--:|:--|")
    for r in rows:
        c = [f"{r['curve'][s][BASE]:.3f} → {r['curve'][s][r['best']]:.3f} | {short(r['r4'][s], ci=True)}" for s in ("finlaw_full", "finlaw_hard")]
        P(f"| {r['name']} | {r['best']} | {c[0]} | {c[1]} |")
    P(f"\n## R7. full 최고 pnw 의 부트스트랩 분포 (finlaw_full 문항 단위, {N_BOOT:,}회, 시드 {SEED}, 같은 값이면 가장 작은 pnw, 판정에 쓰지 않음)\n")
    P("| 계열 | 표본 최고점 | 최빈값 | " + " | ".join(pn) + " |"); P("|:--|--:|--:|" + "--:|" * len(pn))
    for name, best, ps, M in boot:
        idx = np.random.default_rng(SEED).integers(0, M.shape[0], size=(N_BOOT, M.shape[0]))
        share = np.bincount(M[idx].sum(axis=1).argmax(axis=1), minlength=len(ps)) / N_BOOT
        P(f"| {name} | {best} | {ps[int(share.argmax())]} | " + " | ".join(f"**{s:.1%}**" if p == best else (f"{s:.1%}" if s else "—") for p, s in zip(ps, share)) + " |")
    text = ("\n".join(out) + "\n").replace("finlaw_single", "admin_single").replace("finlaw_full", "admin2_full").replace("finlaw_hard", "admin2_hard")
    (ROOT / "logs/a15_admin2_h4_seq1.md").write_text(text, encoding="utf-8"); print(text)


if __name__ == "__main__":
    main()
