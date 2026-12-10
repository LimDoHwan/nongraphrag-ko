"""금융·법률(151) 결과표와 86.3 판정 (2026-12-09, 결과를 보기 전에 작성). 판정 규칙은 공유 문서 86.3 그대로.
읽는 것: results/track_02/p1_answers/{시스템}_{finlaw_*}.json(31B 답 + gpt-4o 판정), p1_retrieval/finlaw_{시스템}_{집합}.json(상위 5),
         data/finlaw_ko/questions_multi151_full.json(bridge_required), 행정문서 결과 폴더 results/track_02/{시스템}_admin_{full,hard,single}/predictions.json(원고 수록 조건).
검정: 정확 McNemar 양측. 95% CI = 차이 ± 1.96·sqrt(b+c − (b−c)²/n)/n (nongraphRAG-ko/analysis/common.mcnemar 와 같은 식). 차이 = A − B.
판정 어휘: 우위 확인(A 가 유의하게 높음) / 차이 미확인 / 열세 확인(A 가 유의하게 낮음). 차이 미확인을 같다는 뜻으로 쓰지 않는다.
  F1 (H1)  : comp 대 Vanilla, gazcomp(PMI) 대 Vanilla, finlaw_full, α 0.025. 둘 다 우위 → 지지, 하나 → 부분 지지, 없음 → 지지되지 않음.
  F2 (H2)  : compsp 대 comp, compsp 대 noun, full·hard (4개). 모두 우위 → 지지, 일부 → 부분 지지, 없음 → 지지되지 않음. α 0.05 와 보정 0.0125.
  F3 (H3가): comp 대 31B 그래프, PMI 대 31B 그래프, PMI 대 4B 증류, PMI 대 31B 증류, full·hard (8개). A = 호출 0회, B = LLM.
             LLM 이 유의하게 높은(= A 열세 확인) 비교가 있는 집합에서 지지, 두 집합 모두 → 지지, 한 집합 → 부분 지지, 없음 → 지지되지 않음. α 0.05 와 보정 0.00625.
  보조(판정 문구는 원고 표 19): H3(나) 집합별 최고 호출 0회 후보(nnp, noun, comp, PMI 가운데 GPT-Acc 최고, 같으면 이 순서의 앞) 대 LLM 네 가지(탐색),
       H4 증류 사전 대 그래프(4개 조합, full·hard), 단일 도약(같은 비교쌍, 판정에 안 씀), bridge_required 72문항(탐색).
옵션: --no-folders (결과 폴더 {시스템}_{finlaw_*}/ 를 만들지 않음)
출력: logs/f5_finlaw_results.md"""
# [공개본] 실험 작업본에서 바꾼 곳: 실험 기록용. 공개하지 않은 응답 파일(results/track_02/p1_answers/)을 읽어 결과 폴더를 만들었다. 저장소에서는 analysis/corpora_tables.py 가 같은 값을 낸다
import json, math, sys
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/track_02"; ANS, RET = RES / "p1_answers", RES / "p1_retrieval"; DATA = ROOT / "data/finlaw_ko"
SETS = [("finlaw_single", "단일 도약", "questions_single151.json"), ("finlaw_full", "다중 도약 full", "questions_multi151_full.json"),
        ("finlaw_hard", "다중 도약 hard", "questions_multi151_hard.json")]
ADMIN = {"finlaw_single": "admin_single", "finlaw_full": "admin_full", "finlaw_hard": "admin_hard"}
V, G31, G4 = "vanillarag", "graphrag-org-fix", "graphrag-4b-fix"
NNP, NOUN, COMP, COMPSP, ADJ = "linearrag-org-nnp", "linearrag-new-noun", "linearrag-new-comp", "linearrag-new-compsp", "linearrag-new-comp-pnw0.5-prf0.6sent"
PMI, D4, D31 = "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm4b", "linearrag-new-gazcomp-llm"
SYS = [(V, "Vanilla RAG"), (G31, "HippoRAG2 (31B 그래프)"), (G4, "HippoRAG2 (4B 그래프)"), (NNP, "LinearRAG nnp"), (NOUN, "LinearRAG noun"),
       (COMP, "LinearRAG comp"), (COMPSP, "LinearRAG compsp"), (ADJ, "comp + 검색 조정(pnw 0.5, PRF β 0.6 문장)"),
       (PMI, "gazcomp(통계 사전, PMI)"), (D4, "gazcomp(4B 증류 사전)"), (D31, "gazcomp(31B 증류 사전)")]
NAME = dict(SYS)
F1 = [(COMP, V), (PMI, V)]
F2 = [(COMPSP, COMP), (COMPSP, NOUN)]
F3 = [(COMP, G31), (PMI, G31), (PMI, D4), (PMI, D31)]
LLM = [G31, G4, D31, D4]
ZERO = [NNP, NOUN, COMP, PMI]
H4 = [(D4, G31), (D4, G4), (D31, G31), (D31, G4)]


def mc(x, y):
    n = len(x); b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p); m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n; se = math.sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return b, c, 100 * d, (100 * (d - 1.96 * se), 100 * (d + 1.96 * se)), p


def fp(p):
    return "< .001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.9995 else "1")


def word(d, p, alpha):
    return ("우위 확인" if d > 0 else "열세 확인") if p < alpha else "차이 미확인"


def load():
    Q = {s: {q["id"]: q for q in json.load(open(DATA / f, encoding="utf-8"))} for s, _, f in SETS}
    gold = {s: {i: set(q["docs"]) for i, q in Q[s].items()} for s in Q}
    A, R = {}, {}
    for s, _, _ in SETS:
        for name, _ in SYS:
            r = json.load(open(RET / f"finlaw_{name}_{s}.json", encoding="utf-8"))
            assert r["dataset"] == s and len(r["items"]) == len(gold[s]), (name, s)
            R[name, s] = {x["id"]: x for x in r["items"]}
            for i, x in R[name, s].items():
                assert bool(x["r5"]) == (gold[s][i] <= set(map(str, x["retrieved"][:5]))), (name, s, i)
            rows = json.load(open(ANS / f"{name}_{s}.json", encoding="utf-8"))
            miss = sum(not isinstance(x.get("gpt4o"), bool) for x in rows)
            if miss:
                sys.exit(f"[멈춤] {name}_{s}: 판정 없는 항목 {miss}개 — 판정이 끝난 뒤 다시 실행")
            assert len(rows) == len(gold[s]) and {x["id"] for x in rows} == set(gold[s]), (name, s)
            for x in rows:
                assert list(map(str, x["retrieved"]))[:5] == list(map(str, R[name, s][x["id"]]["retrieved"]))[:5], (name, s, x["id"])
            A[name, s] = {x["id"]: x for x in rows}
    adm = {}
    for s, _, _ in SETS:
        for name, _ in SYS:
            f = RES / f"{name}_{ADMIN[s]}" / "predictions.json"
            if f.exists():
                adm[name, s] = {str(x["id"]): bool(x["gpt4o"]) if isinstance(x["gpt4o"], bool) else str(x["gpt4o"]) == "True"
                                for x in json.load(open(f, encoding="utf-8"))}
    return Q, gold, A, R, adm


def main():
    Q, gold, A, R, adm = load()
    ids = {s: sorted(gold[s]) for s in gold}
    br = [i for i in ids["finlaw_full"] if Q["finlaw_full"][i]["bridge_required"]]
    acc = lambda n, s, I=None: [bool(A[n, s][i]["gpt4o"]) for i in (I or ids[s])]  # noqa: E731
    out = []; P = out.append
    P("# 금융·법률(AI 허브 151) 결과와 86.3 판정 (scripts/finlaw/f5_results.py)\n")
    P("31B 답(gemma-4-31B-it, linearrag.QA_SYS, 온도 0, 출력 한도 2,000), gpt-4o-2024-08-06 판정. R@5 = 정답 문단을 상위 5에 모두 찾은 비율, "
      "Contain = 정답 문자열이 답에 그대로 있는 비율.\n")
    P("## 1. 결과표\n")
    P("| 시스템 | " + " | ".join(f"{lab} GPT-Acc | {lab} R@5 | {lab} Contain" for _, lab, _ in SETS) + " | bridge_required(72) GPT-Acc |")
    P("|:--|" + "--:|" * (3 * len(SETS) + 1))
    for name, lab in SYS:
        cells = []
        for s, _, _ in SETS:
            n = len(ids[s])
            cells += [f"{sum(acc(name, s)) / n:.3f}", f"{sum(bool(R[name, s][i]['r5']) for i in ids[s]) / n:.3f}",
                      f"{sum(bool(A[name, s][i]['contain']) for i in ids[s]) / n:.3f}"]
        cells.append(f"{sum(acc(name, 'finlaw_full', br)) / len(br):.3f}")
        P(f"| {lab} | " + " | ".join(cells) + " |")
    P("\n관계 그래프에서 31B 필터가 후보 사실을 모두 버려 벡터 검색으로 넘어간 문항: " + ", ".join(
        f"{NAME[g]} " + " / ".join(str(sum(R[g, s][i].get("mode") != "ppr" for i in ids[s])) for s, _, _ in SETS) for g in (G31, G4)) + " (단일 / full / hard)")
    rc = ROOT / "logs/f2_hard_recheck.json"
    if rc.exists():
        r = json.load(open(rc, encoding="utf-8"))
        P(f"\nhard 재계산(86.4-1, 실험 쪽 Vanilla RAG): 문단 B 가 상위 5에 없는 문항 {r['recomputed_hard']}(파일 {r['file_hard']}), 어긋난 문항 {len(r['hard_mismatch'])}개"
          + (f" ({', '.join(r['hard_mismatch'])})" if r["hard_mismatch"] else "") + ". 판정은 파일의 hard 표시로 한다.")

    def table(title, pairs, sets, alphas, I=None, admin=True):
        P(f"\n## {title}\n")
        P("| 비교 (A 대 B) | 집합 | A | B | A만/B만 | 차이 A−B [95% CI] (%p) | p | " + " | ".join(f"판정(α {a})" for a in alphas)
          + (" | 행정문서 같은 비교: 차이 (p) |" if admin else " |"))
        P("|:--|:--|--:|--:|:--:|:--|:--|" + ":--|" * len(alphas) + (":--|" if admin else ""))
        res = []
        for a_, b_ in pairs:
            for s in sets:
                I_ = I if (I is not None and s == "finlaw_full") else None
                x, y = acc(a_, s, I_), acc(b_, s, I_)
                b, c, d, ci, p = mc(x, y)
                res.append((a_, b_, s, d, p))
                lab = dict((k, v) for k, v, _ in SETS)[s] + (" (bridge_required 72)" if I_ else "")
                ad = ""
                if admin:
                    if (a_, s) in adm and (b_, s) in adm:
                        ii = sorted(set(adm[a_, s]) & set(adm[b_, s]))
                        _, _, d2, _, p2 = mc([adm[a_, s][i] for i in ii], [adm[b_, s][i] for i in ii])
                        ad = f" {d2:+.1f} ({fp(p2)}) |"
                    else:
                        ad = " — |"
                P(f"| {NAME[a_]} 대 {NAME[b_]} | {lab} | {sum(x) / len(x):.3f} | {sum(y) / len(y):.3f} | {b}/{c} | {d:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] | {fp(p)} | "
                  + " | ".join(word(d, p, al) for al in alphas) + " |" + ad)
        return res

    full, hard, single = "finlaw_full", "finlaw_hard", "finlaw_single"
    r1 = table("2. F1 (원고 H1): 호출 0회 추출 대 Vanilla RAG — finlaw_full, α 0.025", F1, [full], [0.025])
    n1 = sum(d > 0 and p < 0.025 for *_, d, p in r1)
    v1 = "지지" if n1 == 2 else "부분 지지" if n1 == 1 else "지지되지 않음"
    P(f"\n**F1 판정: {v1}** (우위 확인 {n1}/2, α 0.025)")
    table("F1 보조: 단일 도약(판정에 안 씀)", F1, [single], [0.025])
    r2 = table("3. F2 (원고 H2): compsp 대 comp·noun — full·hard", F2, [full, hard], [0.05, 0.0125])
    for al in (0.05, 0.0125):
        n2 = sum(d > 0 and p < al for *_, d, p in r2); lo = sum(d < 0 and p < al for *_, d, p in r2)
        v2 = "지지" if n2 == 4 else "부분 지지" if n2 >= 1 else "지지되지 않음"
        P(f"\n**F2 판정(α {al}): {v2}** (우위 확인 {n2}/4, compsp 열세 확인 {lo}/4)")
    r3 = table("4. F3 (원고 H3 가): 호출 0회 대 LLM — full·hard", F3, [full, hard], [0.05, 0.00625])
    for al in (0.05, 0.00625):
        sets_llm = [s for s in (full, hard) if any(ss == s and d < 0 and p < al for _, _, ss, d, p in r3)]
        zero_win = sum(d > 0 and p < al for *_, d, p in r3)
        v3 = "지지" if len(sets_llm) == 2 else "부분 지지" if len(sets_llm) == 1 else "지지되지 않음"
        P(f"\n**F3 판정(α {al}): {v3}** (LLM 이 유의하게 높은 비교가 있는 집합: {', '.join(sets_llm) or '없음'}; 호출 0회 쪽 우위 확인 {zero_win}/8)")
    P("\n## 5. 보조 비교 (판정 문구는 원고 표 19, H3 나·bridge_required 는 탐색)")
    for s in (full, hard):
        best = max(ZERO, key=lambda n: (sum(acc(n, s)), -ZERO.index(n)))
        table(f"H3 (나) {s}: 최고 호출 0회 후보 {NAME[best]} 대 LLM (탐색)", [(best, l) for l in LLM], [s], [0.05], admin=False)
    table("H4: 증류 사전 대 관계 그래프 (더 싼 쪽 = 증류 사전)", H4, [full, hard], [0.05])
    table("단일 도약: F1~F3 비교쌍 (판정에 안 씀)", F2 + F3, [single], [0.05])
    table("bridge_required 72문항: F1~F3 비교쌍 (탐색)", F1 + F2 + F3, [full], [0.05], I=br, admin=False)
    text = "\n".join(out) + "\n"
    (ROOT / "logs/f5_finlaw_results.md").write_text(text, encoding="utf-8")
    print(text)
    if "--no-folders" not in sys.argv:
        made = 0
        for s, _, _ in SETS:
            for name, _ in SYS:
                o = RES / f"{name}_{s}"
                if o.exists():
                    sys.exit(f"[멈춤] 이미 있는 폴더: {o}")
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
                      "corpus": "AI 허브 151 금융·법률 문서 " + ("단일 도약 10,300문단" if s == single else "다중 도약 10,598문단")}
                if "graphrag" in name:
                    ev["dense_fallback"] = sum(R[name, s][i].get("mode") != "ppr" for i in ids[s])
                o.mkdir(exist_ok=False)
                json.dump(rows, open(o / "predictions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                json.dump(ev, open(o / "eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                made += 1
        print(f"[폴더] 새로 만든 결과 폴더 {made}개: results/track_02/{{시스템}}_{{finlaw_single,finlaw_full,finlaw_hard}}/")


if __name__ == "__main__":
    main()
