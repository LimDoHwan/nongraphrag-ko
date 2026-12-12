# [admin2] 120.3 집계(2026-12-12, 공유 문서 120.3·122절). 한 스레드 값(admin2_seq1, p1_retrieval_seq1, pnw_sweep_*_seq1)만 읽는다. 새 실행 없음. 모두 탐색적 비교.
"""출력: logs/a17_admin2_tables_seq1.md
  T1 (120.3-1) 118절에 없는 비교쌍: full·hard × GPT-Acc·R@5, 차이·95% CI·한쪽만 맞힌 수·p (정확 McNemar 양측, 보정 없음, 탐색적)
  T3 (120.3-3) 지표 교차 확인: 가설 판정 비교(A1~A3)와 비용 분석 비교의 Contain·R@5 판정이 GPT-Acc 판정과 같은 칸의 수(α 0.05),
               문항 단위 판정–Contain 일치율과 카파(11개 시스템 × full), 출력 한도 도달 건수와 전체 응답 건수
  T4 (120.3-4) 필터 통과 여부로 나눈 대조: hard 87문항 대 나머지 225문항의 시스템별 GPT-Acc·R@5, 관계 그래프의 그래프 경로 대 밀집 검색 대체 질의
  T2 (120.3-2) H4 세부: 계열별 계수 0.1~1.0 지점의 admin_single R@5 대 Vanilla RAG, hard 정점의 범위, 계수별 full·hard R@5 전체
  (120.3-5~7 은 a18_tables_seq1_more.py)
실행: python scripts/admin2/a17_tables_seq1.py"""
import json, math, sys
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
RES = ROOT / "results/track_02"; A1D = RES / "admin2_seq1"; RET = RES / "p1_retrieval_seq1"; C = ROOT / "cache/track_02"
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
V, G31, G4 = "vanillarag", "graphrag-org-fix", "graphrag-4b-fix"
NNP, NOUN, COMP, COMPSP, ADJ = "linearrag-org-nnp", "linearrag-new-noun", "linearrag-new-comp", "linearrag-new-compsp", "linearrag-new-comp-pnw0.5-prf0.6sent"
PMI, D4, D31, CSPADJ = "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm4b", "linearrag-new-gazcomp-llm", "linearrag-new-compsp-pnw0.5-prf0.6sent"
NAME = {V: "Vanilla RAG", G31: "31B 그래프", G4: "4B 그래프", NNP: "nnp", NOUN: "noun", COMP: "comp", COMPSP: "compsp", ADJ: "comp + 검색 조정",
        PMI: "통계 사전", D4: "4B 증류 사전", D31: "31B 증류 사전", CSPADJ: "compsp + 검색 조정"}
SYS11 = [V, G31, G4, NNP, NOUN, COMP, COMPSP, ADJ, PMI, D4, D31]
SETS = ["admin2_full", "admin2_hard"]
SETL = {"admin2_full": "full", "admin2_hard": "hard"}


def mc(x, y):
    n = len(x); b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p); m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n; se = math.sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return b, c, 100 * d, (100 * (d - 1.96 * se), 100 * (d + 1.96 * se)), p


def fp(p):
    return "< .001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.9995 else "1")


def word(d, p, al=0.05):
    return ("우위 확인" if d > 0 else "열세 확인") if p < al else "차이 미확인"


ROWS = {(s, ds): {x["id"]: x for x in J(A1D / f"{s}_{ds}.json")} for s in SYS11 + [CSPADJ] for ds in SETS}
MODE = {(g, ds): {x["id"]: x.get("mode") for x in J(RET / f"admin2_{g}_{ds}.json")["items"]} for g in (G31, G4) for ds in SETS}
IDS = {ds: sorted(ROWS[V, ds]) for ds in SETS}
vec = lambda s, ds, key, I=None: [bool(ROWS[s, ds][i][key]) for i in (I or IDS[ds])]  # noqa: E731
L = []; P = L.append


def cmp_line(a, b, ds, key, I=None):
    x, y = vec(a, ds, key, I), vec(b, ds, key, I); n = len(x)
    bb, cc, d, (lo, hi), p = mc(x, y)
    return f"| {NAME[a]} 대 {NAME[b]} | {SETL[ds]} | {'GPT-Acc' if key == 'gpt4o' else ('R@5' if key == 'r5' else key)} | {sum(x) / n:.3f} | {sum(y) / n:.3f} | {bb}/{cc} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | {fp(p)} | {word(d, p)} |"


HEAD = "| 비교 (A 대 B) | 집합 | 지표 | A | B | A만/B만 | 차이 A−B [95% CI] (%p) | p | α 0.05 (탐색, 보정 없음) |\n|:--|:--|:--|--:|--:|:--:|:--|:--|:--|"
P("# 120.3 집계 — 새 행정문서(admin2), 한 스레드 값 (scripts/admin2/a17_tables_seq1.py)\n")
P("모든 비교는 118절 결과를 본 뒤 청한 탐색적 비교이다(120.0). 정확 McNemar 양측, 95% CI = 차이 ± 1.96·sqrt(b+c−(b−c)²/n)/n, 보정 없음. "
  "값은 한 스레드 검색(results/track_02/p1_retrieval_seq1)과 그 답·판정(results/track_02/admin2_seq1)이다.\n")

# ── T1 ──
T1 = [("120.3-1 형태소 규칙끼리·대 Vanilla", [(NNP, V), (NOUN, V), (NOUN, NNP), (COMP, NNP), (COMP, NOUN), (PMI, COMP)]),
      ("4B 대 31B", [(D4, D31), (G4, G31)]),
      ("compsp 대 LLM", [(COMPSP, D4), (COMPSP, D31), (COMPSP, G31), (COMPSP, G4)]),
      ("LLM 대 Vanilla", [(G31, V), (G4, V), (D31, V)]),
      ("comp + 검색 조정", [(ADJ, G31), (ADJ, G4), (ADJ, COMP), (ADJ, V)]),
      ("H3 (나)의 남은 비교", [(PMI, G4), (COMP, G4), (COMP, D31), (COMP, D4)]),
      ("compsp + 검색 조정(120.2-1, 참고)", [(CSPADJ, COMPSP), (CSPADJ, ADJ), (CSPADJ, G31), (CSPADJ, V)])]
P("## T1. 118절에 없는 비교쌍 (120.3-1)\n")
for title, pairs in T1:
    P(f"### {title}\n"); P(HEAD)
    for a, b in pairs:
        for ds in SETS:
            for key in ("gpt4o", "r5"):
                P(cmp_line(a, b, ds, key))
    P("")

# ── T3 ──
A1 = [(COMP, V), (PMI, V)]; A2 = [(COMPSP, COMP), (COMPSP, NOUN)]; A3 = [(COMP, G31), (PMI, G31), (PMI, D4), (PMI, D31)]
COST = [(D4, G31), (D4, G4), (D31, G31), (D31, G4)]
P("## T3. 지표 교차 확인 (120.3-3)\n")
P("가설 판정 비교(A1 2개 full, A2 4개, A3 8개)와 비용 분석(8개)의 각 칸에서 Contain·R@5 판정(α 0.05, 우위/차이 미확인/열세)이 GPT-Acc 판정과 같은지 센다.\n")
P("| 묶음 | 칸 수 | Contain 판정 = GPT-Acc 판정 | R@5 판정 = GPT-Acc 판정 | 다른 칸 (지표: GPT-Acc → 그 지표) |"); P("|:--|--:|--:|--:|:--|")
for title, pairs, sets in (("A1", A1, ["admin2_full"]), ("A2", A2, SETS), ("A3", A3, SETS), ("비용 분석", COST, SETS)):
    cells = [(a, b, ds) for a, b in pairs for ds in sets]; same = {"contain": 0, "r5": 0}; diffs = []
    for a, b, ds in cells:
        g = mc(vec(a, ds, "gpt4o"), vec(b, ds, "gpt4o")); wg = word(g[2], g[4])
        for key in ("contain", "r5"):
            t = mc(vec(a, ds, key), vec(b, ds, key)); wt = word(t[2], t[4])
            if wt == wg:
                same[key] += 1
            else:
                diffs.append(f"{NAME[a]} 대 {NAME[b]} {SETL[ds]} ({'Contain' if key == 'contain' else 'R@5'}: {wg} → {wt}, p {fp(g[4])} → {fp(t[4])})")
    P(f"| {title} | {len(cells)} | {same['contain']} | {same['r5']} | {'; '.join(diffs) or '—'} |")
P("\n문항 단위 판정–Contain 일치(full 312문항 × 11개 시스템):\n")
P("| 시스템 | n | 일치율 | 카파 | 판정 O·Contain X | 판정 X·Contain O |"); P("|:--|--:|--:|--:|--:|--:|")


def kappa(x, y):
    n = len(x); po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n; pe = px * py + (1 - px) * (1 - py)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


allg, allc = [], []
for s in SYS11:
    g, c = vec(s, "admin2_full", "gpt4o"), vec(s, "admin2_full", "contain"); allg += g; allc += c
    po, k = kappa(g, c)
    P(f"| {NAME[s]} | {len(g)} | {po:.3f} | {k:.3f} | {sum(a and not b for a, b in zip(g, c))} | {sum(b and not a for a, b in zip(g, c))} |")
po, k = kappa(allg, allc)
P(f"| 전체 | {len(allg)} | {po:.3f} | {k:.3f} | {sum(a and not b for a, b in zip(allg, allc))} | {sum(b and not a for a, b in zip(allg, allc))} |")
lim = {s: sum(ROWS[s, "admin2_full"][i].get("finish_reason") == "length" for i in IDS["admin2_full"]) for s in SYS11 + [CSPADJ]}
uniq = {}
for s in SYS11 + [CSPADJ]:
    for ds in SETS:
        for i in IDS[ds]:
            x = ROWS[s, ds][i]; uniq[(x["question"], tuple(x["retrieved"]))] = x.get("finish_reason")
P(f"\n출력 한도 도달: full 기준 {sum(lim.values())}건 / {312 * len(lim)}건(12개 시스템 × 312, 시스템별 {', '.join(f'{NAME[s]} {v}' for s, v in lim.items() if v) or '없음'}); "
  f"고유 (질문, 상위 5) 기준 {sum(v == 'length' for v in uniq.values())}건 / {len(uniq)}건.\n")

# ── T4 ──
P("## T4. 필터 통과 여부로 나눈 대조 (120.3-4)\n")
hard = set(IDS["admin2_hard"]); rest = [i for i in IDS["admin2_full"] if i not in hard]
P(f"hard = Vanilla RAG 상위 5에 문단 B 가 없는 문항(원고 쪽 표시, {len(hard)}문항), 나머지 = full 의 그 밖 문항({len(rest)}문항).\n")
P("| 시스템 | hard GPT-Acc | hard R@5 | 나머지 GPT-Acc | 나머지 R@5 | full GPT-Acc | full R@5 |"); P("|:--|--:|--:|--:|--:|--:|--:|")
for s in SYS11 + [CSPADJ]:
    r = lambda key, I: sum(vec(s, "admin2_full", key, I)) / len(I)  # noqa: E731
    P(f"| {NAME[s]} | {r('gpt4o', sorted(hard)):.3f} | {r('r5', sorted(hard)):.3f} | {r('gpt4o', rest):.3f} | {r('r5', rest):.3f} | {r('gpt4o', IDS['admin2_full']):.3f} | {r('r5', IDS['admin2_full']):.3f} |")
P("\n관계 그래프: 그래프 경로(필터가 사실을 하나 이상 남김)로 검색된 질의 대 밀집 검색으로 넘어간 질의\n")
P("| 그래프 | 집합 | 그래프 경로 n | GPT-Acc | R@5 | 밀집 검색 대체 n | GPT-Acc | R@5 |"); P("|:--|:--|--:|--:|--:|--:|--:|--:|")
for g in (G31, G4):
    for ds in SETS:
        gp = [i for i in IDS[ds] if MODE[g, ds][i] == "ppr"]; dn = [i for i in IDS[ds] if MODE[g, ds][i] != "ppr"]
        f = lambda key, I: f"{sum(vec(g, ds, key, I)) / len(I):.3f}" if I else "—"  # noqa: E731
        P(f"| {NAME[g]} | {SETL[ds]} | {len(gp)} | {f('gpt4o', gp)} | {f('r5', gp)} | {len(dn)} | {f('gpt4o', dn)} | {f('r5', dn)} |")

# ── T2 ──
import os as _os
_need = [C / f"pnw_sweep_admin2_seq1/{k}_admin2_full.json" for k in ("comp", "noun", "gazcomp", "gazcomp_llm4b", "gazcomp_llm", "compsp", "comp_prf", "gazcomp_llm4b_prf")] + [C / f"pnw_sweep_seq1/{k}_admin_single.json" for k in ("comp", "noun", "gazcomp", "gazcomp_llm4b", "gazcomp_llm", "compsp", "comp_prf", "gazcomp_llm4b_prf")]
T2_READY = all(_os.path.exists(f) for f in _need)
if not T2_READY:
    P("\n## T2. H4 세부: 한 스레드 스윕이 다 끝나지 않아 아직 내지 않음\n")
if T2_READY:
  P("\n## T2. H4 세부 (120.3-2): 계수별 R@5 전체, 계수 0.1~1.0 지점의 단일 도약 대 Vanilla RAG, hard 정점의 범위\n")
  SER = [("comp", "comp"), ("noun", "noun"), ("gazcomp", "통계 사전"), ("gazcomp_llm4b", "4B 증류"), ("gazcomp_llm", "31B 증류"),
         ("compsp", "compsp"), ("comp_prf", "comp + PRF(문장)"), ("gazcomp_llm4b_prf", "4B 증류 + PRF(문장)")]
  PNWS = ["0", "0.02", "0.05", "0.1", "0.2", "0.3", "0.5", "0.7", "1.0", "2.0", "5.0"]
  from src.track_02.common.datasets import load_dataset  # noqa: E402
  gold = {}
  for ds in ("admin2_full", "admin2_hard", "admin_single"):
      gold[ds] = {str(q["id"]): set(map(str, q["supporting"])) for q in load_dataset(ds)[1]}
  van_single = {str(x["id"]): gold["admin_single"][str(x["id"])] <= set(map(str, x["retrieved"][:5]))
                for x in J(RES / "vanillarag_admin_single/predictions.json")}
  sw = {}
  for key, _ in SER:
      sw[key, "admin2_full"] = J(C / f"pnw_sweep_admin2_seq1/{key}_admin2_full.json")["top5"]
      sw[key, "admin2_hard"] = J(C / f"pnw_sweep_admin2_seq1/{key}_admin2_hard.json")["top5"]
      sw[key, "admin_single"] = J(C / f"pnw_sweep_seq1/{key}_admin_single.json")["top5"]
  hit = lambda key, ds, p: {i: gold[ds][i] <= set(map(str, t)) for i, t in sw[key, ds][p].items()}  # noqa: E731
  for ds, lab in (("admin2_full", "full R@5"), ("admin2_hard", "hard R@5"), ("admin_single", "admin_single R@5")):
      P(f"### 계수별 {lab}\n"); P("| 계열 | " + " | ".join(PNWS) + " |"); P("|:--|" + "--:|" * len(PNWS))
      for key, lab2 in SER:
          P(f"| {lab2} | " + " | ".join(f"{sum(hit(key, ds, p).values()) / len(gold[ds]):.3f}" for p in PNWS) + " |")
      P("")
  P("### hard 정점의 범위 (hard R@5 최고값과 그 값을 내는 계수 전부)\n"); P("| 계열 | hard 최고 R@5 | 그 값을 내는 계수 | full 최고 계수(같으면 낮은 계수) |"); P("|:--|--:|:--|:--|")
  for key, lab2 in SER:
      hr = {p: sum(hit(key, "admin2_hard", p).values()) for p in PNWS}; fr = {p: sum(hit(key, "admin2_full", p).values()) for p in PNWS}
      hb, fb = max(hr.values()), max(fr.values())
      P(f"| {lab2} | {hb / 87:.3f} | {', '.join(p for p in PNWS if hr[p] == hb)} | {min((p for p in PNWS if fr[p] == fb), key=float)} |")
  P("\n### 계수 0.1~1.0 지점의 admin_single R@5 대 Vanilla RAG (A = 그 계수, B = Vanilla RAG, 탐색적)\n")
  P("| 계열 | 계수 | A | B | A만/B만 | 차이 [95% CI] (%p) | p | α 0.05 |"); P("|:--|--:|--:|--:|:--:|:--|:--|:--|")
  ids1 = sorted(gold["admin_single"])
  for key, lab2 in SER:
      for p in ["0.1", "0.2", "0.3", "0.5", "0.7", "1.0"]:
          h = hit(key, "admin_single", p); x = [h[i] for i in ids1]; y = [van_single[i] for i in ids1]
          bb, cc, d, (lo, hi), pv = mc(x, y)
          P(f"| {lab2} | {p} | {sum(x) / len(x):.3f} | {sum(y) / len(y):.3f} | {bb}/{cc} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | {fp(pv)} | {word(d, pv)} |")
text = "\n".join(L) + "\n"
(ROOT / "logs/a17_admin2_tables_seq1.md").write_text(text, encoding="utf-8")
print(text)
