"""법률 코퍼스 결과 정리와 가설 검정 (2026-12-09, 공유 문서 64.7·79·80절).

입력(읽기만): results/track_02/p1_answers/{시스템}_{집합}.json (31B 답 + gpt-4o 판정),
           results/track_02/p1_retrieval/law_{시스템}_{집합}.json (검색, 문항별 r5·mode),
           data/law_ko/questions_law_{single,multi,multi_hard}.json (정답 판례),
           admin full·wiki_ko 비교값은 원고 수록값과 같은 결과 폴더(아래 OTHER).
출력: results/track_02/{시스템}_{집합}/{predictions.json, eval.json} (새 폴더만, 이미 있으면 멈춤),
      logs/l5_law_results.md (결과표와 검정).

집합: law_single 300(단일 도약), law_multi 422(다중 도약, 주 집합), law_multi_hard 280(다중 도약 hard, 보조).
검정(64.7 그대로): 코퍼스 안 = 정확 McNemar 양측, 차이와 95% CI(기존 가설 검정표와 같은 식).
코퍼스 사이 = 문항별 차이 d의 평균과 표준오차(표본 표준편차 / √n), z 검정 양측.
판정 = 관계 그래프 두 쌍 모두 법률 이득 > admin full 이득이고 p < 0.05 → 지지, 한 쌍 → 부분 지지, 없음 → 지지되지 않음(보정 0.025 함께).
탐색: 집합별 최고 호출 0회 후보(nnp, noun, comp, gazcomp(PMI) 가운데 정답률 최고, 같으면 이 순서의 앞) 대 LLM 방식.

실행: python scripts/law/l5_results.py [--no-folders]
"""
# [공개본] 실험 작업본에서 바꾼 곳: 실험 기록용. 공개하지 않은 응답 파일(results/track_02/p1_answers/)과 실험 쪽 hard 280문항을 읽어 결과 폴더를 만들었다. 저장소에서는 analysis/corpora_tables.py, law_gain_compare.py 가 같은 값을 낸다
import json
import math
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/track_02"
ANS, RET = RES / "p1_answers", RES / "p1_retrieval"
DATA = ROOT / "data/law_ko"
SETS = [("law_single", "단일 도약", "questions_law_single.json"),
        ("law_multi", "다중 도약", "questions_law_multi.json"),
        ("law_multi_hard", "다중 도약 hard", "questions_law_multi_hard.json")]
SYS = [("vanillarag", "Vanilla RAG"),
       ("graphrag-org-fix", "HippoRAG2 (31B 관계 그래프)"),
       ("graphrag-4b-fix", "HippoRAG2 (4B 관계 그래프)"),
       ("graphrag-31bnocase-fix", "대조: 사건번호를 지운 31B 그래프"),
       ("graphrag-4bnocase-fix", "대조: 사건번호를 지운 4B 그래프"),
       ("linearrag-org-nnp", "LinearRAG nnp"),
       ("linearrag-new-noun", "LinearRAG noun"),
       ("linearrag-new-comp", "LinearRAG comp"),
       ("linearrag-new-compsp", "LinearRAG compsp"),
       ("linearrag-new-comp-pnw0.5-prf0.6sent", "comp + 검색 조정(문서 점수 비중 0.5, 질문 확장 β 0.6 문장 단위)"),
       ("linearrag-new-gazcomp", "gazcomp (통계 사전, PMI)"),
       ("linearrag-new-gazcomp-llm4b", "gazcomp (4B 증류 사전)"),
       ("linearrag-new-gazcomp-llm", "gazcomp (31B 증류 사전)"),
       ("linearrag-explore-compcase_idf", "(탐색) C: 흔한 낱말 출발 무게 낮춤 + 사건번호 규칙")]
RET_ONLY = [("linearrag-explore-comp_idf", "(탐색) A: 흔한 낱말 출발 무게 낮춤"),
            ("linearrag-explore-compcase", "(탐색) B: 사건번호 규칙"),
            ("linearrag-explore-comp-pnw1.0-prf0.6sent", "(탐색) D: comp + 검색 조정, 문서 점수 비중 1.0")]
NAME = dict(SYS + RET_ONLY)
G31, COMP, PMI, D31, D4 = "graphrag-org-fix", "linearrag-new-comp", "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm", "linearrag-new-gazcomp-llm4b"
PAIRS = [("관계 그래프 − comp", G31, COMP, "주"), ("관계 그래프 − gazcomp(PMI)", G31, PMI, "주"),
         ("31B 증류 − gazcomp(PMI)", D31, PMI, "보조"), ("4B 증류 − gazcomp(PMI)", D4, PMI, "보조")]
# admin full·wiki_ko: 원고 수록값과 같은 폴더(관계 그래프는 채택 조합 45·47절, wiki LinearRAG는 wiki_ko_v2 재실행판, 4B 증류는 4bv2)
OTHER = {"admin_full": {G31: "graphrag-org-fix_admin_full", COMP: "linearrag-new-comp_admin_full", PMI: "linearrag-new-gazcomp_admin_full",
                        D31: "linearrag-new-gazcomp-llm_admin_full", D4: "linearrag-new-gazcomp-llm4b_admin_full"},
         "wiki_ko": {G31: "graphrag-org-fix_wiki_ko", COMP: "linearrag-new-comp_wiki_ko_v2", PMI: "linearrag-new-gazcomp_wiki_ko_v2",
                     D31: "linearrag-new-gazcomp-llm_wiki_ko_v2", D4: "linearrag-new-gazcomp-llm4bv2_wiki_ko_v2"}}
ADMIN_FIXED = {"관계 그래프 − comp": -0.7, "관계 그래프 − gazcomp(PMI)": -1.8, "31B 증류 − gazcomp(PMI)": -0.7, "4B 증류 − gazcomp(PMI)": 0.7}  # 64.7
ZERO = [("linearrag-org-nnp", "nnp"), ("linearrag-new-noun", "noun"), (COMP, "comp"), (PMI, "gazcomp(PMI)")]
LLM = [(G31, "31B 관계 그래프"), ("graphrag-4b-fix", "4B 관계 그래프"), (D31, "31B 증류 사전"), (D4, "4B 증류 사전")]
RETRIEVAL_NOTE = {"graphrag": "원본 HippoRAG2 필터 프롬프트(지시문 + 예시 10개) + 원본 출발 가중치(상위 5 엔티티) + 사실 간선 2배"}


def mc(x, y):
    """정확 McNemar 양측. 반환: b(앞만), c(뒤만), 차이(%p), 95% CI(%p), p — CI는 nongraphRAG-ko/analysis/common.mcnemar 와 같은 식"""
    n = len(x)
    b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p)
    m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n
    se = math.sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return b, c, 100 * d, (100 * (d - 1.96 * se), 100 * (d + 1.96 * se)), p


def gain(x, y):
    """문항별 d = x − y 의 평균과 표준오차(표본 표준편차 / √n), %p"""
    n = len(x); d = [int(p) - int(q) for p, q in zip(x, y)]
    m = sum(d) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1))
    return 100 * m, 100 * sd / math.sqrt(n), n


def fp(p):
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0") if p < 1 else "1"


def load_law():
    gold = {s: {str(q["id"]): set(map(str, q["docs"])) for q in json.load(open(DATA / f, encoding="utf-8"))} for s, _, f in SETS}
    L, R = {}, {}
    for s, _, _ in SETS:
        for name, _ in SYS + RET_ONLY:
            r = json.load(open(RET / f"law_{name}_{s}.json", encoding="utf-8"))
            assert r["dataset"] == s and len(r["items"]) == len(gold[s])
            R[name, s] = {str(x["id"]): x for x in r["items"]}
            for i, x in R[name, s].items():  # r5 = 정답 판례가 상위 5에 모두 있음
                assert bool(x["r5"]) == (gold[s][i] <= set(map(str, x["retrieved"][:5]))), (name, s, i)
        for name, _ in SYS:
            rows = json.load(open(ANS / f"{name}_{s}.json", encoding="utf-8"))
            miss = sum("gpt4o" not in x for x in rows)
            if miss:
                sys.exit(f"[멈춤] {name}_{s}: 판정 없는 항목 {miss}개 — 판정이 끝난 뒤 다시 실행")
            assert len(rows) == len(gold[s]) and {str(x["id"]) for x in rows} == set(gold[s])
            for x in rows:  # 답을 만든 검색 결과가 검색 파일과 같은지
                assert list(map(str, x["retrieved"]))[:5] == list(map(str, R[name, s][str(x["id"])]["retrieved"]))[:5], (name, s, x["id"])
            L[name, s] = {str(x["id"]): x for x in rows}
    return gold, L, R


def make_folders(gold, L, R):
    made = []
    for s, _, _ in SETS:
        for name, _ in SYS:
            out = RES / f"{name}_{s}"
            if out.exists():
                sys.exit(f"[멈춤] 이미 있는 폴더: {out}")
    for s, _, _ in SETS:
        for name, _ in SYS:
            out = RES / f"{name}_{s}"
            rows = []
            for i in gold[s]:
                a, r = L[name, s][i], R[name, s][i]
                rows.append({"id": a["id"], "question": a["question"], "answer": a["answer"], "prediction": a["prediction"],
                             "retrieved": a["retrieved"], "supporting": sorted(gold[s][i]), "mode": r.get("mode", "ppr" if "graphrag" in name else name.split("-")[0]),
                             "contain": bool(a["contain"]), "gen_model": a["gen_model"], "qa_max_tokens": a["qa_max_tokens"], "qa_prompt": a["qa_prompt"],
                             "qa_finish": a["qa_finish"], "gpt4o": bool(a["gpt4o"]), "judge_source": a.get("judge_source")})
            n = len(rows)
            ev = {"dataset": s, "system": name, "n": n, "topk": 5,
                  "contain_acc": round(sum(x["contain"] for x in rows) / n, 4),
                  "both_at5": round(sum(bool(R[name, s][i]["r5"]) for i in gold[s]) / n, 4),
                  "qa_prompt": "linearrag.QA_SYS", "qa_max_tokens": 2000,
                  "gpt4o_acc": round(sum(x["gpt4o"] for x in rows) / n, 4), "gpt4o_n": n, "judge_model": "gpt-4o-2024-08-06",
                  "corpus": "law_full (민사 판례 11,364건)"}
            if "graphrag" in name:
                ev["retrieval"] = RETRIEVAL_NOTE["graphrag"]
                ev["dense_fallback"] = sum(R[name, s][i].get("mode") != "ppr" for i in gold[s])
            if "explore" in name:
                ev["explore"] = True
            out.mkdir(exist_ok=False)
            json.dump(rows, open(out / "predictions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            json.dump(ev, open(out / "eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            made.append(out.name)
    return made


def vec(L, name, s, ids, key):
    if key == "acc":
        return [bool(L[name, s][i]["gpt4o"]) for i in ids]
    raise KeyError(key)


def main():
    gold, L, R = load_law()
    out = []
    P = out.append
    made = [] if "--no-folders" in sys.argv else make_folders(gold, L, R)

    # 1. 결과표
    P("## 결과표 (31B 답, gpt-4o 판정; R@5 = 정답 판례를 상위 5에 모두 찾은 비율)\n")
    P("| 시스템 | " + " | ".join(f"{lab} {m}" for _, lab, _ in SETS for m in ("GPT-Acc", "R@5", "Contain")) + " |")
    P("|:--|" + "--:|" * 9)
    for name, lab in SYS + RET_ONLY:
        cells = []
        for s, _, _ in SETS:
            n = len(gold[s]); r5 = sum(bool(R[name, s][i]["r5"]) for i in gold[s]) / n
            if (name, s) in L:
                acc = sum(bool(L[name, s][i]["gpt4o"]) for i in gold[s]) / n
                con = sum(bool(L[name, s][i]["contain"]) for i in gold[s]) / n
                cells += [f"{acc:.3f}", f"{r5:.3f}", f"{con:.3f}"]
            else:
                cells += ["—", f"{r5:.3f}", "—"]
        P(f"| {lab} | " + " | ".join(cells) + " |")
    P("\n관계 그래프에서 31B 필터가 후보 사실을 하나도 남기지 않아 벡터 검색으로 넘어간 문항 수: " + ", ".join(
        f"{NAME[g]} " + " / ".join(str(sum(R[g, s][i].get('mode') != 'ppr' for i in gold[s])) for s, _, _ in SETS)
        for g in ("graphrag-org-fix", "graphrag-4b-fix", "graphrag-31bnocase-fix", "graphrag-4bnocase-fix")) + " (단일 도약 / 다중 도약 / 다중 도약 hard)")

    # 2. 코퍼스 안 (64.7: 법률 full = 다중 도약, 보조 hard; 단일 도약은 참고)
    P("\n## 코퍼스 안의 비교 (정확 McNemar 양측, 차이 = 앞 − 뒤, b/c = 앞만 맞힘 / 뒤만 맞힘)\n")
    P("| 비교쌍 | 구분 | 집합 | 지표 | 앞 | 뒤 | b/c | 차이 [95% CI] (%p) | p |")
    P("|:--|:--|:--|:--|--:|--:|:--:|:--|:--|")
    for lab, a, b, kind in PAIRS:
        for s, slab, _ in [SETS[1], SETS[2], SETS[0]]:
            ids = sorted(gold[s])
            for key, klab in (("acc", "GPT-Acc"), ("r5", "R@5")):
                if key == "acc":
                    x, y = vec(L, a, s, ids, "acc"), vec(L, b, s, ids, "acc")
                else:
                    x = [bool(R[a, s][i]["r5"]) for i in ids]; y = [bool(R[b, s][i]["r5"]) for i in ids]
                bb, cc, d, (lo, hi), p = mc(x, y)
                P(f"| {lab} | {kind} | {slab} | {klab} | {sum(x)/len(ids):.3f} | {sum(y)/len(ids):.3f} | {bb}/{cc} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | {fp(p)} |")

    # 3. 코퍼스 사이 (판정)
    other = {}
    for ds, m in OTHER.items():
        rows = {k: {str(x["id"]): bool(x["gpt4o"]) for x in json.load(open(RES / f / "predictions.json", encoding="utf-8"))} for k, f in m.items()}
        ids = sorted(rows[G31]); assert all(set(v) == set(ids) for v in rows.values())
        other[ds] = (rows, ids)
    G = {}
    for lab, a, b, kind in PAIRS:
        ids = sorted(gold["law_multi"])
        G["법률 다중 도약", lab] = gain(vec(L, a, "law_multi", ids, "acc"), vec(L, b, "law_multi", ids, "acc"))
        ids = sorted(gold["law_multi_hard"])
        G["법률 다중 도약 hard", lab] = gain(vec(L, a, "law_multi_hard", ids, "acc"), vec(L, b, "law_multi_hard", ids, "acc"))
        for ds, (rows, ids) in other.items():
            G[ds, lab] = gain([rows[a][i] for i in ids], [rows[b][i] for i in ids])
        assert abs(round(G["admin_full", lab][0], 1) - ADMIN_FIXED[lab]) < 1e-9, (lab, G["admin_full", lab])
    P("\n## 코퍼스별 이득 (GPT-Acc, 문항별 차이의 평균 ± 표준오차, %p)\n")
    P("| 비교쌍 | 구분 | 법률 다중 도약 (n=422) | 법률 다중 도약 hard (n=280, 보조) | admin full (n=279) | wiki_ko (n=1000) |")
    P("|:--|:--|--:|--:|--:|--:|")
    for lab, a, b, kind in PAIRS:
        P(f"| {lab} | {kind} | " + " | ".join(f"{G[c, lab][0]:+.1f} ± {G[c, lab][1]:.1f}" for c in ("법률 다중 도약", "법률 다중 도약 hard", "admin_full", "wiki_ko")) + " |")
    P("\n## 코퍼스 사이의 비교 (이득의 차이 = 앞 코퍼스 − 뒤 코퍼스, z 검정 양측)\n")
    P("| 비교쌍 | 구분 | 코퍼스 | 이득 차이 [95% CI] (%p) | z | p |")
    P("|:--|:--|:--|:--|--:|:--|")
    verdict = {}
    for lab, a, b, kind in PAIRS:
        for c1, c2 in (("법률 다중 도약", "admin_full"), ("법률 다중 도약", "wiki_ko"), ("wiki_ko", "admin_full"), ("법률 다중 도약 hard", "admin_full")):
            m1, s1, _ = G[c1, lab]; m2, s2, _ = G[c2, lab]
            diff, se = m1 - m2, math.sqrt(s1 ** 2 + s2 ** 2)
            z = diff / se; p = math.erfc(abs(z) / math.sqrt(2))
            note = " (보조, 판정 안 씀)" if "hard" in c1 else ""
            P(f"| {lab} | {kind} | {c1} 대 {c2}{note} | {diff:+.1f} [{diff - 1.96 * se:+.1f}, {diff + 1.96 * se:+.1f}] | {z:+.2f} | {fp(p)} |")
            if c1 == "법률 다중 도약" and c2 == "admin_full":
                verdict[lab] = (diff, p)
    P("\n## 판정 (주 비교 = 관계 그래프 두 쌍, 법률 다중 도약 대 admin full)\n")
    for alpha, al in ((0.05, "0.05"), (0.025, "Bonferroni 0.025")):
        k = sum(1 for lab, _, _, kind in PAIRS if kind == "주" and verdict[lab][0] > 0 and verdict[lab][1] < alpha)
        res = "지지" if k == 2 else "부분 지지" if k == 1 else "지지되지 않음"
        P(f"- 유의수준 {al}: 두 쌍 가운데 {k}쌍에서 법률 이득이 유의하게 큼 → **{res}**")
    for lab, _, _, kind in PAIRS:
        P(f"  - {lab} ({kind}): 이득 차이 {verdict[lab][0]:+.1f}%p, p {fp(verdict[lab][1])}")

    # 4. 탐색: 최고 호출 0회 후보 대 LLM 방식
    P("\n## (탐색) 집합별 최고 호출 0회 후보 대 LLM 방식 (GPT-Acc, 정확 McNemar 양측, 차이 = LLM 방식 − 후보)\n")
    P("| 집합 | 후보 | LLM 방식 | LLM | 후보 | b/c | 차이 [95% CI] (%p) | p |")
    P("|:--|:--|:--|--:|--:|:--:|:--|:--|")
    for s, slab, _ in SETS:
        ids = sorted(gold[s])
        accs = [(sum(vec(L, z, s, ids, "acc")), -k, z, zl) for k, (z, zl) in enumerate(ZERO)]
        _, _, zb, zbl = max(accs)
        y = vec(L, zb, s, ids, "acc")
        for m, ml in LLM:
            x = vec(L, m, s, ids, "acc")
            bb, cc, d, (lo, hi), p = mc(x, y)
            P(f"| {slab} | {zbl} | {ml} | {sum(x)/len(ids):.3f} | {sum(y)/len(ids):.3f} | {bb}/{cc} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | {fp(p)} |")

    txt = "\n".join(out)
    (ROOT / "logs/l5_law_results.md").write_text(f"# 법률 코퍼스 결과와 검정 (scripts/law/l5_results.py)\n\n{txt}\n", encoding="utf-8")
    print(txt)
    if made:
        print(f"\n[폴더] 새로 만든 결과 폴더 {len(made)}개: results/track_02/{{시스템}}_{{law_single,law_multi,law_multi_hard}}/")


if __name__ == "__main__":
    main()
