# [admin2] 120.3-5~7 집계(2026-12-12, 공유 문서 120.3·122절). 한 스레드 값만 읽는다. 새 실행 없음. 모두 탐색적.
"""출력: logs/a18_admin2_tables_seq1_more.md
  T5 (120.3-5) 연결어 보유 조건을 맞춘 비교: 두 방식이 모두 연결어를 두 정답 문단에서 가진 질의만으로 comp·통계 사전 대 31B 그래프, 통계 사전 대 두 증류 사전
     (full·hard, GPT-Acc·R@5). 보유 = a5/a14 의 연결어 포착 기준(LinearRAG 는 색인 엔티티 정확 일치, 그래프는 노드 정확 일치).
     그래프 노드의 부분 포함 기준(연결어를 품은 노드가 두 정답 문단 모두에 있음) 보유율(scripts/bridge_strata.py 의 부분 포함 대응).
  T6 (120.3-6) 기술 통계: 새 코퍼스의 고유명사 비율·서로 다른 명사 수·드문 엔티티 비율·문단 절반 넘게 나오는 엔티티 수(scripts/corpus_signals 와 같은 셈),
     다리 엔티티 수(scripts/graph_connectivity.py 와 같은 셈), 4B·31B 추출에서 사실이 없는 문단 비율과 트리플 수의 비,
     새 정답 문단 620개의 문서 분류 분포, 통계 사전 구축 자료에 든 정답 문단 수, 밀집 검색 대비 새로 맞힘·잃음(analysis/four_corpora.py 와 같은 셈),
     hard 에서 연결어가 그래프 노드인지에 따른 문단 B 검색 비율
  T7 (120.3-7) 판례 다중 도약 대 새 행정문서 full 의 이득 z 검정(64.7 의 셈), 지배가 성립하지 않는 비교의 증분 비용-효과비(정답률 1%p당 색인 호출 수),
     집합별 최고 정답률과의 격차(analysis/corpora_ch5.py 와 같은 셈)
실행: python scripts/admin2/a18_tables_seq1_more.py"""
import json, math, re, statistics as st, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/admin2"))
import a14_results_seq1 as A                                     # noqa: E402  (__main__ 보호 있음: 함수만 씀)
from src.track_02.common.datasets import load_dataset             # noqa: E402
RES = ROOT / "results/track_02"; C = ROOT / "cache/track_02"; D = ROOT / "data/admin_ko"
J = A.J; mc, fp, word = A.mc, A.fp, A.word
Q, gold, ANS, RET, _ = A.load()
full, hard = "admin2_full", "admin2_hard"
ids = {s: sorted(gold[s]) for s in gold}
NAME = A.NAME
L = []; P = L.append
P("# 120.3-5~7 집계 — 새 행정문서(admin2), 한 스레드 값 (scripts/admin2/a18_tables_seq1_more.py)\n")
P("모두 탐색적 비교(120.0). 정확 McNemar 양측, 보정 없음.\n")

# ── T5 ──
new_q = [(i, Q[full][i]["bridge"], [str(d) for d in Q[full][i]["supporting_facts"]]) for i in ids[full]]
cap = A.capture("admin2_full", new_q)
P1, Pp = load_dataset("admin2_full"); pos = {p["id"]: k for k, p in enumerate(P1)}
part = {}
for lab, folder in (("31B 그래프 노드", "hipporag2"), ("4B 그래프 노드", "openie_4b")):
    d0 = C / f"{folder}_admin2_full" / "openie"
    Gn = {d: A.graph_nodes(J(d0 / f"{pos[d]}.json")) for _, _, ds in new_q for d in ds}
    part[lab] = {i for i, b, ds in new_q if all(any(A.norm_node(b) in n for n in Gn[d]) for d in ds)}
HOLD = {A.COMP: "comp", A.PMI: "gazcomp(PMI)", A.D4: "4B 증류", A.D31: "31B 증류", A.G31: "31B 그래프 노드", A.G4: "4B 그래프 노드"}
P("## T5. 연결어 보유 조건을 맞춘 비교 (120.3-5)\n")
P("| 비교 (A 대 B) | 집합 | 지표 | 둘 다 보유 n | A | B | A만/B만 | 차이 [95% CI] (%p) | p | α 0.05 |"); P("|:--|:--|:--|--:|--:|--:|:--:|:--|:--|:--|")
for a, b in ((A.COMP, A.G31), (A.PMI, A.G31), (A.PMI, A.D4), (A.PMI, A.D31)):
    both = cap[HOLD[a]] & cap[HOLD[b]]
    for s in (full, hard):
        I = [i for i in ids[s] if i in both]
        if not I:
            continue
        for key, lab in (("gpt4o", "GPT-Acc"), ("r5", "R@5")):
            x = [bool((ANS if key == "gpt4o" else RET)[a, s][i][key]) for i in I]; y = [bool((ANS if key == "gpt4o" else RET)[b, s][i][key]) for i in I]
            bb, cc, d, (lo, hi), p = mc(x, y)
            P(f"| {NAME[a]} 대 {NAME[b]} | {s[7:]} | {lab} | {len(I)} | {sum(x) / len(x):.3f} | {sum(y) / len(y):.3f} | {bb}/{cc} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | {fp(p)} | {word(d, p, 0.05)} |")
hard_set = set(ids[hard])
P("\n보유율(두 정답 문단 모두에서 연결어를 가짐):\n"); P("| 방식 | 기준 | full (312) | hard (87) |"); P("|:--|:--|--:|--:|")
for lab in ("comp", "gazcomp(PMI)", "4B 증류", "31B 증류", "31B 그래프 노드", "4B 그래프 노드"):
    P(f"| {lab} | 정확 일치 | {len(cap[lab]) / 312:.1%} ({len(cap[lab])}) | {len(cap[lab] & hard_set) / 87:.1%} ({len(cap[lab] & hard_set)}) |")
for lab, s_ in part.items():
    P(f"| {lab} | 부분 포함(연결어를 품은 노드) | {len(s_) / 312:.1%} ({len(s_)}) | {len(s_ & hard_set) / 87:.1%} ({len(s_ & hard_set)}) |")

# ── T6 ──
P("\n## T6. 기술 통계 (120.3-6)\n")
stats = {}
for m in ("nnp", "noun", "comp"):
    p2e = J(C / f"linrag_{m}_admin2_full" / "ner.json")["p2e"]; n = len(p2e); df = Counter()
    for es in p2e.values():
        df.update(set(es))
    stats[m] = (n, df, p2e)
n, dfn, _ = stats["noun"]; _, dfp, _ = stats["nnp"]; _, dfc, p2c = stats["comp"]
per_n, per_p = sum(dfn.values()) / n, sum(dfp.values()) / n
share_rare = [sum(1 for e in set(es) if dfc[e] <= 10) / max(len(set(es)), 1) for es in p2c.values()]
rare = [sum(1 for e in set(es) if dfc[e] <= 10) for es in p2c.values()]
P("### 코퍼스 신호 (scripts/corpus_signals/corpus_signals.py 와 같은 셈, 새 코퍼스 11,072문단)\n")
P(f"- 문단당 고유명사 {per_p:.1f} / 명사 {per_n:.1f} = 고유명사 비율 {per_p / per_n:.3f}")
P(f"- 서로 다른 명사 {len(dfn):,} (문단당 {len(dfn) / n:.2f})")
P(f"- comp 엔티티 가운데 문단의 50%·20%·5% 넘게 나오는 것 {sum(v > 0.5 * n for v in dfc.values())}·{sum(v > 0.2 * n for v in dfc.values())}·{sum(v > 0.05 * n for v in dfc.values())}")
P(f"- 문단의 comp 엔티티 가운데 드문 것(10개 이하 문단) 비율 중앙값 {st.median(share_rare):.2f}, 개수 중앙값 {st.median(rare):.0f}")
P("\n### 다리 엔티티 (scripts/graph_connectivity.py 와 같은 셈)\n"); P("| 추출 | 고유 엔티티 | 다리 엔티티(2개 이상 문단과 끈) | 허브 끈 비율 | 다리 없는 문단 | 문단당 엔티티 | 문단당 끈 |"); P("|:--|--:|--:|--:|--:|--:|--:|")
texts = {p["id"]: p["text"] for p in P1}
for m in ("nnp", "noun", "comp", "compsp", "gazcomp", "gazcomp_llm4b", "gazcomp_llm"):
    p2e = J(C / f"linrag_{m}_admin2_full" / "ner.json")["p2e"]; df, men = Counter(), 0
    for pid, es in p2e.items():
        for e in set(es):
            men += 1
            if texts[pid].count(e) > 0:
                df[e] += 1
    uniq = {e for es in p2e.values() for e in es}; br = {e for e, c in df.items() if c >= 2}; ed = sum(df.values())
    hub = sum(c for c in df.values() if c >= 0.05 * len(texts)); iso = sum(1 for pid, es in p2e.items() if not (set(es) & br))
    P(f"| {m} | {len(uniq):,} | {len(br):,} | {hub / ed:.1%} | {iso / len(p2e):.1%} | {men / len(p2e):.2f} | {ed / len(p2e):.2f} |")
P("\n### 추출(새 코퍼스 11,072문단 전체)\n")
tri = {}
for lab, folder in (("31B", "hipporag2_admin2_full"), ("4B", "openie_4b_admin2_full")):
    fs = sorted((C / folder / "openie").glob("*.json")); emp, nt = 0, 0
    for f in fs:
        o = J(f); t = [x for x in o.get("triples", []) if isinstance(x, list) and len(x) >= 3]; nt += len(t); emp += not t
    tri[lab] = nt
    P(f"- {lab}: 문단 {len(fs):,}, 사실 없는 문단 {emp:,} ({emp / len(fs):.1%}), 트리플 {nt:,}")
P(f"- 4B/31B 트리플 수의 비 {tri['4B'] / tri['31B']:.3f}")
docs = {d["passage_id"]: d for sp in ("docs_train", "docs_val") for d in J(D / f"{sp}.json")}
g620 = sorted({str(p) for q in J(D / "questions_admin2_full.json") for p in q["supporting_facts"]})
cls = Counter(docs[g]["doc_class"] for g in g620)
P(f"\n### 새 정답 문단 {len(g620)}개의 문서 분류\n"); P("| 분류 | 문단 | 비율 |"); P("|:--|--:|--:|")
for k, v in cls.most_common():
    P(f"| {k} | {v} | {v / len(g620):.1%} |")
excl = {str(p) for q in J(D / "questions_admin.json") for p in q["supporting_facts"]}
P(f"\n통계 사전(glossary.json)의 구축 자료 = 원천 풀(학습·검증 분할) − 예비실험 정답 문서 {len(excl)}개(데이터_출처.md 2.1). "
  f"새 정답 문단 {len(g620)}개 가운데 구축 자료에 든 것 {sum(g in docs and g not in excl for g in g620)}개, 빠진 것 {sum(g in excl for g in g620)}개.\n")
P("### 밀집 검색 대비 새로 맞힘·잃음 (analysis/four_corpora.py 와 같은 셈, GPT-Acc, full)\n")
V = {i: bool(ANS[A.V, full][i]["gpt4o"]) for i in ids[full]}
miss = [i for i in V if not V[i]]; hit = [i for i in V if V[i]]
P(f"Vanilla RAG 맞힘 {len(hit)}, 틀림 {len(miss)}.\n"); P("| 시스템 | 새로 맞힘 (비율) | 잃음 (비율) | 순 | 정답률 |"); P("|:--|--:|--:|--:|--:|")
for s in (A.G31, A.G4, A.NNP, A.NOUN, A.COMP, A.COMPSP, A.PMI, A.D4, A.D31, A.ADJ):
    R_ = {i: bool(ANS[s, full][i]["gpt4o"]) for i in ids[full]}; g = sum(R_[i] for i in miss); l_ = sum(not R_[i] for i in hit)
    P(f"| {NAME[s]} | {g} ({g / len(miss):.2f}) | {l_} ({l_ / len(hit):.2f}) | {g - l_:+d} | {sum(R_.values()) / len(R_):.3f} |")
P("\n### hard: 연결어가 그래프 노드인지(두 정답 문단 모두, 정확 일치)에 따른 문단 B 검색 비율\n")
P("| 그래프 | 연결어가 노드 | n | 문단 B 가 상위 5 | 두 문단 모두 상위 5 |"); P("|:--|:--|--:|--:|--:|")
for g, lab in ((A.G31, "31B 그래프 노드"), (A.G4, "4B 그래프 노드")):
    for yes in (True, False):
        I = [i for i in ids[hard] if (i in cap[lab]) == yes]
        if not I:
            continue
        b_in = sum(str(Q[hard][i]["supporting_facts"][1]) in set(map(str, RET[g, hard][i]["retrieved"][:5])) for i in I)
        P(f"| {NAME[g]} | {'예' if yes else '아니오'} | {len(I)} | {b_in / len(I):.3f} | {sum(bool(RET[g, hard][i]['r5']) for i in I) / len(I):.3f} |")

# ── T7 ──
P("\n## T7. 딸린 계산 (120.3-7)\n")
P("### 판례 다중 도약 대 새 행정문서 full: LLM 투입의 이득 차이 (64.7 의 셈, z 검정 양측)\n")
law = {s: {str(r["id"]): bool(r["gpt4o"]) for r in J(RES / f"{s}_law_multi" / "predictions.json")} for s in (A.G31, A.COMP, A.PMI, A.D31, A.D4)}


def gain(dct_a, dct_b, I):
    d = [int(dct_a[i]) - int(dct_b[i]) for i in I]; m = sum(d) / len(d)
    return m, (st.pstdev(d) if len(d) > 1 else 0) / math.sqrt(len(d)) * math.sqrt(len(d) / (len(d) - 1))


from math import erf                                             # noqa: E402
P("| 비교쌍 | 판례 다중 도약 (n=422) 이득 ± SE (%p) | 새 행정 full (n=312) 이득 ± SE (%p) | 이득 차이 [95% CI] (%p) | z | p |"); P("|:--|:--|:--|:--|--:|:--|")
adm = {s: {i: bool(ANS[s, full][i]["gpt4o"]) for i in ids[full]} for s in (A.G31, A.COMP, A.PMI, A.D31, A.D4)}
for a, b, lab in ((A.G31, A.COMP, "31B 그래프 − comp"), (A.G31, A.PMI, "31B 그래프 − 통계 사전"), (A.D31, A.PMI, "31B 증류 − 통계 사전"), (A.D4, A.PMI, "4B 증류 − 통계 사전")):
    ml, sl = gain(law[a], law[b], sorted(law[a])); ma, sa = gain(adm[a], adm[b], ids[full])
    dd = ml - ma; se = math.sqrt(sl ** 2 + sa ** 2); z = dd / se; p = 2 * (1 - 0.5 * (1 + erf(abs(z) / math.sqrt(2))))
    P(f"| {lab} | {100 * ml:+.1f} ± {100 * sl:.1f} | {100 * ma:+.1f} ± {100 * sa:.1f} | {100 * dd:+.1f} [{100 * (dd - 1.96 * se):+.1f}, {100 * (dd + 1.96 * se):+.1f}] | {z:+.2f} | {fp(p)} |")
P("\n### 증분 비용-효과비: 정답률 1%p 당 색인 LLM 호출 수 (지배가 성립하지 않는 비교: 비싼 쪽이 유의하게 높거나 차이 미확인이면서 비싼 쪽이 높은 것)\n")
NDOC = 11072; CALLS = 2 * NDOC
P(f"색인 호출 = 코퍼스 {NDOC:,}문단 × 문단당 2회(NER + RE) = {CALLS:,}회(31B·4B 그래프와 증류 사전이 같음, 호출 0회 쪽은 0).\n")
P("| 비교 (비싼 쪽 대 싼 쪽) | 집합 | 차이 (%p) | p | 판정 | 1%p당 호출 |"); P("|:--|:--|--:|:--|:--|--:|")
for a, b in ((A.G31, A.COMP), (A.G31, A.PMI), (A.D31, A.PMI), (A.D4, A.PMI), (A.G31, A.D31), (A.G31, A.D4), (A.G4, A.D31), (A.G4, A.D4), (A.G4, A.COMP), (A.G4, A.PMI)):
    for s in (full, hard):
        x = [bool(ANS[a, s][i]["gpt4o"]) for i in ids[s]]; y = [bool(ANS[b, s][i]["gpt4o"]) for i in ids[s]]
        bb, cc, d, _, p = mc(x, y)
        extra = CALLS if b in (A.COMP, A.PMI) else 0
        icer = "—" if d <= 0 else (f"{extra / d:,.0f}회" if extra else "추가 색인 호출 0(같은 추출)")
        P(f"| {NAME[a]} 대 {NAME[b]} | {s[7:]} | {d:+.1f} | {fp(p)} | {word(d, p, 0.05)} | {icer} |")
P("\n(31B 그래프 대 31B 증류처럼 같은 추출을 쓰는 비교는 색인 호출이 같고, 그래프는 질의마다 필터 1회를 더 부른다 — 120.2-3 측정.)\n")
P("### 집합별 최고 정답률과의 격차 (analysis/corpora_ch5.py 와 같은 셈: 10개 비교 시스템 가운데 최고, compsp 는 격차만)\n")
TEN = [A.V, A.G31, A.G4, A.NNP, A.NOUN, A.COMP, A.PMI, A.D31, A.D4, A.ADJ]
P("| 시스템 | full 격차 (%p) | hard 격차 (%p) |"); P("|:--|--:|--:|")
acc = {(s, ds): sum(bool(ANS[s, ds][i]["gpt4o"]) for i in ids[ds]) / len(ids[ds]) for s in TEN + [A.COMPSP] for ds in (full, hard)}
best = {ds: max(acc[s, ds] for s in TEN) for ds in (full, hard)}
for s in TEN + [A.COMPSP]:
    P(f"| {NAME[s]} | {100 * (best[full] - acc[s, full]):.1f} | {100 * (best[hard] - acc[s, hard]):.1f} |")
P(f"\n최고: full {max(TEN, key=lambda s: acc[s, full])} {best[full]:.3f}, hard {max(TEN, key=lambda s: acc[s, hard])} {best[hard]:.3f}")
text = "\n".join(L) + "\n"
(ROOT / "logs/a18_admin2_tables_seq1_more.md").write_text(text, encoding="utf-8")
print(text)
