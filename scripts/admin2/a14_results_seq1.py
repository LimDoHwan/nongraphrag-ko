# [admin2] a5_results.py 를 한 스레드 값으로 다시 낸 판(2026-12-12, 공유 문서 120.1-4·122절). 계산·판정 규칙은 a5 그대로이고 입력과 출력만 바꿨다:
#   답·판정 = results/track_02/admin2_seq1/(a12), 검색 = results/track_02/p1_retrieval_seq1/(a10), 출력 = logs/a14_admin2_results_seq1.md, 결과 폴더는 만들지 않는다.
"""행정문서 새 다중 도약 집합(admin2) 결과표와 115.3 판정 (2026-12-11, 결과를 보기 전에 작성). 판정 규칙은 공유 문서 115.3 그대로.
scripts/finlaw/f5_results.py 를 옮겨 115.3 의 규칙과 보조 비교를 더했다.
읽는 것: results/track_02/p1_answers/{시스템}_{admin2_full|admin2_hard}.json(31B 답 + gpt-4o 판정), p1_retrieval/admin2_{시스템}_{집합}.json(상위 5),
         data/admin_ko/questions_admin2_full.json(hard·bridge_required·bridge), 옛 행정문서 결과 폴더 {시스템}_admin_{full,hard}, 금융·법률 결과 폴더 {시스템}_finlaw_{full,hard},
         색인 캐시(연결어 포착률): cache/track_02/linrag_*_{admin2_full,admin_full}/ner.json, 추출 hipporag2_*/openie, openie_4b_*/openie.
검정: 정확 McNemar 양측. 95% CI = 차이 ± 1.96·sqrt(b+c − (b−c)²/n)/n. 차이 = A − B (%p).
판정 어휘: 우위 확인(A 가 유의하게 높음) / 차이 미확인 / 열세 확인(A 가 유의하게 낮음). 차이 미확인을 같다는 뜻으로 쓰지 않는다.
  A1 (H1)   : comp 대 Vanilla, gazcomp(PMI) 대 Vanilla, admin2_full, α 0.025. 둘 다 우위 → 지지, 하나 → 부분 지지, 없음 → 지지되지 않음.
  A2 (H2 가): compsp 대 comp, compsp 대 noun (full·hard, 4개 보고). 판정은 원고 규칙: full 에서 comp 와 noun 가운데 정답률이 낮은 쪽보다 compsp 가 유의하게 높은가.
              α 0.05 와 보정 0.0125 를 함께 적고, compsp 가 유의하게 낮은 비교도 보고.
  A3 (H3 가): comp 대 31B 그래프, PMI 대 31B 그래프, PMI 대 4B 증류, PMI 대 31B 증류, full·hard (8개). A = 호출 0회, B = LLM.
              LLM 이 유의하게 높은 비교가 있는 집합에서 지지, 집합에 따라 갈리면 부분 지지, 없으면 지지되지 않음. α 0.05 와 보정 0.00625. 호출 0회 쪽 우위도 보고.
  (나) 해석: 핵심 비교 = A3 의 comp 대 31B 그래프(admin2_full). 31B 그래프가 유의하게 높으면 "원고의 행정문서 결과는 질문을 만든 방법의 영향을 받았을 가능성이 크다",
             차이 미확인이거나 comp 가 유의하게 높으면 "질문 구성만으로는 차이가 설명되지 않는다". 어느 쪽이든 결과와 맞는 해석으로 적는다(원인이라고 쓰지 않음).
  보조: H3(나) 집합별 최고 호출 0회 후보(nnp, noun, comp, PMI 가운데 GPT-Acc 최고, 같으면 이 순서의 앞) 대 LLM 네 가지(탐색),
        비용 분석 = 증류 사전 대 관계 그래프(4개 조합, full·hard; 더 싼 쪽 = 증류 사전이 유의하게 높으면 지배, 차이 미확인이면 추가 비용의 효과 미확인),
        bridge_required 19문항(A1~A3 비교쌍, 탐색), 연결어 포착률(서술), 옛 질문·금융·법률 문서와 나란히 보기(서술, 짝 검정 없음).
옵션: --no-folders (결과 폴더 {시스템}_{admin2_full,admin2_hard}/ 를 만들지 않음)
출력: logs/a5_admin2_results.md"""
import json, math, re, sys
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
RES = ROOT / "results/track_02"; ANS, RET = RES / "admin2_seq1", RES / "p1_retrieval_seq1"; DATA = ROOT / "data/admin_ko"; C = ROOT / "cache/track_02"
SETS = [("admin2_full", "새 질문 full", "questions_admin2_full.json"), ("admin2_hard", "새 질문 hard", "questions_admin2_hard.json")]
OLD = {"admin2_full": "admin_full", "admin2_hard": "admin_hard"}
FIN = {"admin2_full": "finlaw_full", "admin2_hard": "finlaw_hard"}
V, G31, G4 = "vanillarag", "graphrag-org-fix", "graphrag-4b-fix"
NNP, NOUN, COMP, COMPSP, ADJ = "linearrag-org-nnp", "linearrag-new-noun", "linearrag-new-comp", "linearrag-new-compsp", "linearrag-new-comp-pnw0.5-prf0.6sent"
PMI, D4, D31 = "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm4b", "linearrag-new-gazcomp-llm"
SYS = [(V, "Vanilla RAG"), (G31, "HippoRAG2 (31B 그래프)"), (G4, "HippoRAG2 (4B 그래프)"), (NNP, "nnp"), (NOUN, "noun"),
       (COMP, "comp"), (COMPSP, "compsp"), (ADJ, "comp + 검색 조정(pnw 0.5, PRF β 0.6 문장)"),
       (PMI, "gazcomp(통계 사전, PMI)"), (D4, "gazcomp(4B 증류 사전)"), (D31, "gazcomp(31B 증류 사전)")]
NAME = dict(SYS)
A1 = [(COMP, V), (PMI, V)]
A2 = [(COMPSP, COMP), (COMPSP, NOUN)]
A3 = [(COMP, G31), (PMI, G31), (PMI, D4), (PMI, D31)]
LLM = [G31, G4, D31, D4]
ZERO = [NNP, NOUN, COMP, PMI]
COST = [(D4, G31), (D4, G4), (D31, G31), (D31, G4)]
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731


def mc(x, y):
    n = len(x); b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p); m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n; se = math.sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return b, c, 100 * d, (100 * (d - 1.96 * se), 100 * (d + 1.96 * se)), p


def fp(p):
    return "< .001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.9995 else "1")


def word(d, p, alpha):
    return ("우위 확인" if d > 0 else "열세 확인") if p < alpha else "차이 미확인"


def folder_results(name, ds):
    """기존 결과 폴더 → 문항 ID → (gpt4o, r5)"""
    f = RES / f"{name}_{ds}" / "predictions.json"
    if not f.exists():
        return None
    out = {}
    for x in J(f):
        g = x["gpt4o"]; g = g if isinstance(g, bool) else str(g) == "True"
        out[str(x["id"])] = (g, set(map(str, x["supporting"])) <= set(map(str, x["retrieved"][:5])))
    return out


def load():
    Q = {s: {q["id"]: q for q in J(DATA / f)} for s, _, f in SETS}
    gold = {s: {i: set(map(str, q["supporting_facts"])) for i, q in Q[s].items()} for s in Q}
    A, R = {}, {}
    for s, _, _ in SETS:
        for name, _ in SYS:
            r = J(RET / f"admin2_{name}_{s}.json")
            assert r["dataset"] == s and len(r["items"]) == len(gold[s]), (name, s)
            R[name, s] = {x["id"]: x for x in r["items"]}
            for i, x in R[name, s].items():
                assert bool(x["r5"]) == (gold[s][i] <= set(map(str, x["retrieved"][:5]))), (name, s, i)
            rows = J(ANS / f"{name}_{s}.json")
            miss = sum(not isinstance(x.get("gpt4o"), bool) for x in rows)
            if miss:
                sys.exit(f"[멈춤] {name}_{s}: 판정 없는 항목 {miss}개 — 판정이 끝난 뒤 다시 실행")
            assert len(rows) == len(gold[s]) and {x["id"] for x in rows} == set(gold[s]), (name, s)
            for x in rows:
                assert list(map(str, x["retrieved"]))[:5] == list(map(str, R[name, s][x["id"]]["retrieved"]))[:5], (name, s, x["id"])
            A[name, s] = {x["id"]: x for x in rows}
    other = {}
    for s, _, _ in SETS:
        for name, _ in SYS:
            other["old", name, s] = folder_results(name, OLD[s])
            other["fin", name, s] = folder_results(name, FIN[s])
    return Q, gold, A, R, other


# ── 연결어 포착률(서술): 연결어(띄어쓰기를 지움)가 두 정답 문단 모두에서 그 방식의 엔티티인 질문의 비율 ──
nsp = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731
norm_node = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())  # noqa: E731   그래프 구축의 노드 이름 정규화(111.1, 112.3)


def graph_nodes(o):
    s = set()
    for t in o.get("triples", []):
        if isinstance(t, list) and len(t) >= 3:
            a, b = norm_node(t[0]), norm_node(t[2])
            if a and b:
                s.update((a, b))
    s.update(x for x in (norm_node(e) for e in o.get("named_entities", []) if isinstance(e, str)) if x)
    return s


def capture(corpus, qs):
    """corpus = admin2_full | admin_full. qs = [(id, bridge, [docA, docB])]. 반환: 방식 → 포착한 문항 ID 집합"""
    from src.track_02.common.datasets import load_dataset
    P, _ = load_dataset(corpus); pos = {p["id"]: i for i, p in enumerate(P)}
    need = {d for _, _, ds in qs for d in ds}
    out = {}
    for lab, cache in (("nnp", "linrag_nnp"), ("noun", "linrag_noun"), ("comp", "linrag_comp"), ("compsp", "linrag_compsp"), ("gazcomp(PMI)", "linrag_gazcomp"),
                       ("4B 증류", "linrag_gazcomp_llm4b"), ("31B 증류", "linrag_gazcomp_llm")):
        f = C / f"{cache}_{corpus}" / "ner.json"
        if not f.exists():
            continue
        p2e = J(f)["p2e"]
        E = {d: {nsp(e) for e in p2e.get(d, [])} for d in need}
        out[lab] = {i for i, b, ds in qs if all(nsp(b) in E[d] for d in ds)}
        out[lab + " (품은 것까지)"] = {i for i, b, ds in qs if all(any(nsp(b) in e for e in E[d]) for d in ds)}
    for lab, folder in (("31B 그래프 노드", "hipporag2"), ("4B 그래프 노드", "openie_4b")):
        d0 = C / f"{folder}_{corpus}" / "openie"
        if not d0.exists():
            continue
        G = {d: graph_nodes(J(d0 / f"{pos[d]}.json")) for d in need}
        out[lab] = {i for i, b, ds in qs if all(norm_node(b) in G[d] for d in ds)}
    return out


def main():
    Q, gold, A, R, other = load()
    ids = {s: sorted(gold[s]) for s in gold}
    full, hard = "admin2_full", "admin2_hard"
    br = [i for i in ids[full] if Q[full][i]["bridge_required"]]
    acc = lambda n, s, I=None: [bool(A[n, s][i]["gpt4o"]) for i in (I or ids[s])]  # noqa: E731
    r5 = lambda n, s, I=None: [bool(R[n, s][i]["r5"]) for i in (I or ids[s])]  # noqa: E731
    out = []; P = out.append
    P("# 행정문서 새 다중 도약 집합(admin2) 결과와 115.3 판정 — 한 스레드 값 (scripts/admin2/a14_results_seq1.py, 계산은 a5_results.py 와 같음)\n")
    P("31B 답(gemma-4-31B-it, linearrag.QA_SYS, 온도 0, 출력 한도 2,000), gpt-4o-2024-08-06 지정 호출 판정. R@5 = 두 정답 문단을 상위 5에 모두 찾은 비율, "
      "Contain = 정답 문자열이 답에 그대로 있는 비율. 새 질문 full 312문항, hard 87문항(full 에서 자름), 코퍼스 11,072문단.\n")
    P("## 1. 결과표\n")
    P("| 시스템 | " + " | ".join(f"{lab} GPT-Acc | {lab} R@5 | {lab} Contain" for _, lab, _ in SETS) + f" | bridge_required({len(br)}) GPT-Acc |")
    P("|:--|" + "--:|" * (3 * len(SETS) + 1))
    for name, lab in SYS:
        cells = []
        for s, _, _ in SETS:
            n = len(ids[s])
            cells += [f"{sum(acc(name, s)) / n:.3f}", f"{sum(r5(name, s)) / n:.3f}", f"{sum(bool(A[name, s][i]['contain']) for i in ids[s]) / n:.3f}"]
        cells.append(f"{sum(acc(name, full, br)) / len(br):.3f}")
        P(f"| {lab} | " + " | ".join(cells) + " |")
    P("\n관계 그래프에서 31B 필터가 후보 사실을 모두 버려 밀집 검색으로 넘어간 문항: " + ", ".join(
        f"{NAME[g]} " + " / ".join(f"{sum(R[g, s][i].get('mode') != 'ppr' for i in ids[s])}" for s, _, _ in SETS) for g in (G31, G4)) + " (full / hard)")
    rc = ROOT / "logs/a2_hard_recheck.json"
    if rc.exists():
        r = J(rc)
        P(f"\nhard 재계산(115.4-1, 실험 쪽 Vanilla RAG): 문단 B 가 상위 5에 없는 문항 {r['recomputed_hard']}(파일 {r['file_hard']}), 어긋난 문항 {len(r['hard_mismatch'])}개"
          + (f" ({', '.join(r['hard_mismatch'])})" if r["hard_mismatch"] else "") + f"; 두 문단 모두 상위 5 {r['recomputed_both_top5']}(파일 {r['file_both_top5']}). 판정은 파일의 hard 표시로 한다.")

    P("\n## 2. 옛 질문·금융·법률 문서와 나란히 (서술, 질문이 달라 짝 검정 없음)\n")
    P("| 시스템 | 옛 admin full(279) GPT-Acc / R@5 | **새 full(312)** GPT-Acc / R@5 | 금융·법률 full(303) GPT-Acc / R@5 | 옛 admin hard(103) | **새 hard(87)** | 금융·법률 hard(104) |")
    P("|:--|:--|:--|:--|:--|:--|:--|")
    rate = lambda d: f"{sum(v[0] for v in d.values()) / len(d):.3f} / {sum(v[1] for v in d.values()) / len(d):.3f}" if d else "—"  # noqa: E731
    for name, lab in SYS:
        new = {s: f"{sum(acc(name, s)) / len(ids[s]):.3f} / {sum(r5(name, s)) / len(ids[s]):.3f}" for s in (full, hard)}
        P(f"| {lab} | {rate(other['old', name, full])} | **{new[full]}** | {rate(other['fin', name, full])} | {rate(other['old', name, hard])} | **{new[hard]}** | {rate(other['fin', name, hard])} |")

    def table(title, pairs, sets, alphas, I=None, side=True):
        P(f"\n## {title}\n")
        P("| 비교 (A 대 B) | 집합 | A | B | A만/B만 | 차이 A−B [95% CI] (%p) | p | " + " | ".join(f"판정(α {a})" for a in alphas)
          + (" | 옛 행정문서 같은 비교: 차이 (p) | 금융·법률 같은 비교: 차이 (p) |" if side else " |"))
        P("|:--|:--|--:|--:|:--:|:--|:--|" + ":--|" * len(alphas) + (":--|:--|" if side else ""))
        res = []
        for a_, b_ in pairs:
            for s in sets:
                I_ = I if (I is not None and s == full) else None
                x, y = acc(a_, s, I_), acc(b_, s, I_)
                b, c, d, ci, p = mc(x, y)
                res.append((a_, b_, s, d, p))
                lab = dict((k, v) for k, v, _ in SETS)[s] + (f" (bridge_required {len(I_)})" if I_ else "")
                sd = ""
                if side:
                    for key in ("old", "fin"):
                        oa, ob = other[key, a_, s], other[key, b_, s]
                        if oa and ob:
                            ii = sorted(set(oa) & set(ob))
                            _, _, d2, _, p2 = mc([oa[i][0] for i in ii], [ob[i][0] for i in ii])
                            sd += f" {d2:+.1f} ({fp(p2)}) |"
                        else:
                            sd += " — |"
                P(f"| {NAME[a_]} 대 {NAME[b_]} | {lab} | {sum(x) / len(x):.3f} | {sum(y) / len(y):.3f} | {b}/{c} | {d:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] | {fp(p)} | "
                  + " | ".join(word(d, p, al) for al in alphas) + " |" + sd)
        return res

    r1 = table("3. A1 (원고 H1): 호출 0회 추출 대 Vanilla RAG — 새 질문 full, α 0.025", A1, [full], [0.025])
    n1 = sum(d > 0 and p < 0.025 for *_, d, p in r1)
    P(f"\n**A1 판정: {'지지' if n1 == 2 else '부분 지지' if n1 == 1 else '지지되지 않음'}** (우위 확인 {n1}/2, α 0.025)")

    r2 = table("4. A2 (원고 H2 가): compsp 대 comp·noun — full·hard", A2, [full, hard], [0.05, 0.0125])
    table("A2 참고: comp 대 noun (어느 쪽이 맞지 않는 규칙인지)", [(COMP, NOUN)], [full, hard], [0.05])
    ac, an = sum(acc(COMP, full)), sum(acc(NOUN, full))
    lows = [COMP] if ac < an else [NOUN] if an < ac else [COMP, NOUN]
    P(f"\nfull 정답률: comp {ac / len(ids[full]):.3f}, noun {an / len(ids[full]):.3f} → 맞지 않는 쪽(정답률이 낮은 쪽): {', '.join(NAME[x] for x in lows)}" + (" (같음, 둘 다 본다)" if len(lows) == 2 else ""))
    for al in (0.05, 0.0125):
        key = [(a_, b_, s, d, p) for a_, b_, s, d, p in r2 if s == full and b_ in lows]
        win = [k for k in key if k[3] > 0 and k[4] < al]
        lo = sum(d < 0 and p < al for *_, d, p in r2)
        v = "지지" if len(win) == len(key) else "부분 지지" if win else "지지되지 않음"
        P(f"\n**A2 판정(α {al}): {v}** (full 에서 compsp 대 맞지 않는 쪽: " + ", ".join(f"{NAME[k[1]]} {k[3]:+.1f}%p p={fp(k[4])}" for k in key)
          + f"; 네 비교 가운데 compsp 우위 확인 {sum(d > 0 and p < al for *_, d, p in r2)}/4, 열세 확인 {lo}/4)")

    r3 = table("5. A3 (원고 H3 가): 호출 0회 대 LLM — full·hard", A3, [full, hard], [0.05, 0.00625])
    for al in (0.05, 0.00625):
        sets_llm = [s for s in (full, hard) if any(ss == s and d < 0 and p < al for _, _, ss, d, p in r3)]
        zero_win = sum(d > 0 and p < al for *_, d, p in r3)
        v3 = "지지" if len(sets_llm) == 2 else "부분 지지" if len(sets_llm) == 1 else "지지되지 않음"
        P(f"\n**A3 판정(α {al}): {v3}** (LLM 이 유의하게 높은 비교가 있는 집합: {', '.join(sets_llm) or '없음'}; 호출 0회 쪽 우위 확인 {zero_win}/8)")
    core = [k for k in r3 if k[0] == COMP and k[1] == G31 and k[2] == full][0]
    P("\n### (나) 해석 규칙의 적용 (핵심 비교: comp 대 31B 그래프, 새 질문 full)\n")
    for al in (0.05, 0.00625):
        d, p = core[3], core[4]
        if d < 0 and p < al:
            txt = "31B 그래프가 comp 보다 유의하게 높다(금융·법률 문서와 같은 방향). 원고의 행정문서 결과(차이 미확인)는 질문을 만든 방법의 영향을 받았을 가능성이 크다(결과와 맞는 해석)."
        else:
            txt = ("comp 가 유의하게 높다" if (d > 0 and p < al) else "차이가 확인되지 않았다") + \
                  ". 같은 방법으로 만든 질문에서도 두 코퍼스의 결과가 갈렸으므로 질문 구성만으로는 차이가 설명되지 않는다(결과와 맞는 해석)."
        P(f"- α {al}: 차이 {d:+.1f}%p, p = {fp(p)} → {txt}")

    gib = {str(x) for x in J(DATA / "gold_in_base.json")}
    P("\n핵심 비교를 정답 문단의 출처로 나눈 것(서술, 117절에서 결과 전에 정함): 새 정답 문단 518개는 12월에, 기존 코퍼스에 있던 102개는 6월에 추출했다.\n")
    P("| 질문 묶음 | n | comp | 31B 그래프 | A만/B만 | 차이 (%p) | p |"); P("|:--|--:|--:|--:|:--:|:--|:--|")
    for lab, I in (("두 정답 문단 모두 새 문단", [i for i in ids[full] if not (gold[full][i] & gib)]),
                   ("정답 문단 하나 이상이 기존 코퍼스에 있던 문단", [i for i in ids[full] if gold[full][i] & gib])):
        if I:
            b_, c_, d_, _, p_ = mc(acc(COMP, full, I), acc(G31, full, I))
            P(f"| {lab} | {len(I)} | {sum(acc(COMP, full, I)) / len(I):.3f} | {sum(acc(G31, full, I)) / len(I):.3f} | {b_}/{c_} | {d_:+.1f} | {fp(p_)} |")
    P("\n## 6. 보조 비교 (판정 문구는 원고 표 19, H3 나·bridge_required 는 탐색)")
    for s in (full, hard):
        best = max(ZERO, key=lambda n: (sum(acc(n, s)), -ZERO.index(n)))
        table(f"H3 (나) {s}: 최고 호출 0회 후보 {NAME[best]} 대 LLM (탐색)", [(best, l) for l in LLM], [s], [0.05], side=False)
    rc_ = table("비용 분석: 증류 사전 대 관계 그래프 (더 싼 쪽 = 증류 사전)", COST, [full, hard], [0.05])
    P("\n" + "; ".join(f"{NAME[a_]} 대 {NAME[b_]} {s}: " + ("지배(증류 사전이 유의하게 높음)" if d > 0 and p < 0.05 else "그래프가 유의하게 높음" if d < 0 and p < 0.05 else "추가 비용의 효과 미확인")
                       for a_, b_, s, d, p in rc_))
    table(f"bridge_required {len(br)}문항: A1~A3 비교쌍 (탐색, 문항이 적어 참고로만)", A1 + A2 + A3, [full], [0.05], I=br, side=False)

    P("\n## 7. 연결어 포착률 (서술): 연결어(띄어쓰기를 지움)가 두 정답 문단 모두에서 그 방식의 엔티티인 질문의 비율\n")
    P("색인 캐시의 실제 엔티티로 셌다. 그래프 노드는 111.1의 기준(개체명 목록 + 사실의 주어·목적어, 구축 때의 정규화).\n")
    new_q = [(i, Q[full][i]["bridge"], [str(d) for d in Q[full][i]["supporting_facts"]]) for i in ids[full]]
    old_full = J(DATA / "questions_anchored.json"); old_hard = J(DATA / "questions_admin_hard.json")
    old_q = [(q["id"], q["bridge"], [str(d) for d in q["supporting_facts"]]) for q in old_full]
    oh_q = [(q["id"], q["bridge"], [str(d) for d in q["supporting_facts"]]) for q in old_hard]
    cn = capture("admin2_full", new_q); co = capture("admin_full", old_q + oh_q)
    hard_ids = set(ids[hard]); oh_ids = {q[0] for q in oh_q}; of_ids = {q[0] for q in old_q}
    P("| 방식 | 새 full (312) | 새 hard (87) | 옛 admin full (279) | 옛 admin hard (103) |"); P("|:--|--:|--:|--:|--:|")
    for lab in cn:
        f_ = lambda S, U: f"{len(S & U) / len(U):.1%} ({len(S & U)})"  # noqa: E731
        P(f"| {lab} | {f_(cn[lab], set(ids[full]))} | {f_(cn[lab], hard_ids)} | " + (f"{f_(co[lab], of_ids)} | {f_(co[lab], oh_ids)} |" if lab in co else "— | — |"))

    P("\n## 8. 새 정답 문단 518개의 추출 사용량 (비용 분석 기록, 115.3)\n")
    for m in ("31b", "4b"):
        f = C / f"admin2_openie_usage_{m}.jsonl"
        if not f.exists():
            P(f"- {m}: 기록 없음"); continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        for st in ("NER", "RE"):
            rs = [r for r in rows if r.get("stage") == st and r.get("status", 200) == 200]
            P(f"- {m} {st}: 호출 {len(rs):,}, 입력 토큰 {sum(r.get('prompt_tokens') or 0 for r in rs):,}, 출력 토큰 {sum(r.get('completion_tokens') or 0 for r in rs):,}, "
              f"호출 시간 합 {sum(r['seconds'] for r in rs):,.0f}s, 출력 한도 도달 {sum(r.get('finish_reason') == 'length' for r in rs)}"
              + (f", 4,096 넘어 다시 보냄 {sum(bool(r.get('over_4096')) for r in rs)}" if m == "4b" else ""))
        t = [r["t"] for r in rows]
        P(f"- {m} 경과(첫 호출~마지막 호출): {(max(t) - min(t)) / 60:.1f}분")
    for m in ("31b", "4b"):
        f = C / f"admin2_graph_cost_{m}_admin2_full.json"
        if f.exists():
            g = J(f); P(f"- {m} 그래프 구축(11,072문단 전체): 엔티티 {g['entities']:,}, 트리플 {g['facts']:,}, {g['seconds_total']:.0f}초")

    text = "\n".join(out) + "\n"
    (ROOT / "logs/a14_admin2_results_seq1.md").write_text(text, encoding="utf-8")
    print(text)
    if False:   # 한 스레드 판은 결과 폴더를 만들지 않는다
        for s, _, _ in SETS:
            for name, _ in SYS:
                if (RES / f"{name}_{s}").exists():
                    sys.exit(f"[멈춤] 이미 있는 폴더: {RES / f'{name}_{s}'}")
        made = 0
        for s, _, _ in SETS:
            for name, _ in SYS:
                o = RES / f"{name}_{s}"; rows = []
                for i in ids[s]:
                    a, r = A[name, s][i], R[name, s][i]
                    rows.append({"id": i, "question": a["question"], "answer": a["answer"], "prediction": a["prediction"], "retrieved": a["retrieved"],
                                 "supporting": sorted(gold[s][i]), "mode": r.get("mode"), "contain": bool(a["contain"]), "gen_model": a["gen_model"],
                                 "qa_max_tokens": a["qa_max_tokens"], "qa_prompt": a["qa_prompt"], "qa_finish": a["qa_finish"], "gpt4o": bool(a["gpt4o"]),
                                 "judge_source": a.get("judge_source")})
                n = len(rows)
                ev = {"dataset": s, "system": name, "n": n, "topk": 5, "contain_acc": round(sum(x["contain"] for x in rows) / n, 4),
                      "both_at5": round(sum(bool(R[name, s][i]["r5"]) for i in ids[s]) / n, 4), "qa_prompt": "linearrag.QA_SYS", "qa_max_tokens": 2000,
                      "gpt4o_acc": round(sum(x["gpt4o"] for x in rows) / n, 4), "gpt4o_n": n, "judge_model": "gpt-4o-2024-08-06",
                      "corpus": "행정문서 admin2_full 11,072문단(기존 admin_full 10,554 + 새 정답 문단 518)"}
                if "graphrag" in name:
                    ev["dense_fallback"] = sum(R[name, s][i].get("mode") != "ppr" for i in ids[s])
                o.mkdir(exist_ok=False)
                json.dump(rows, open(o / "predictions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                json.dump(ev, open(o / "eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                made += 1
        print(f"[폴더] 새로 만든 결과 폴더 {made}개: results/track_02/{{시스템}}_{{admin2_full,admin2_hard}}/")


if __name__ == "__main__":
    main()
