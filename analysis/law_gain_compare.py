"""판례 코퍼스 사이 이득 비교 (공유 문서 81.3, 원고 39단계 제4장 제6절: 판례 다중 도약 대 admin full의 차이 관계 그래프 − comp −10.9%p p = .005,
관계 그래프 − gazcomp(PMI) −7.3%p p = .049. admin full 은 2026-12-12부터 새 다중 도약 집합(312문항, 한 스레드 값, 공유 문서 120.3-7·132절).
옛 집합(279문항)에서는 −0.2%p p = .95, +0.6%p p = .87 이었다).

scripts/law/l5_results.py 의 "코퍼스 사이" 부분을 저장소의 결과 폴더를 읽도록 옮긴 것이다(README 9절). 계산은 같다.
  - 이득 = 같은 문항에서 (앞 시스템 정답 − 뒤 시스템 정답)의 평균 ± 표준오차(표본 표준편차 / √n), GPT-Acc, %p
  - 코퍼스 사이 = 두 코퍼스 이득의 차이, z 검정 양측(표준오차는 두 표준오차의 제곱합의 제곱근)
  - 판정(사전에 정한 규칙, 공유 문서 64.7): 주 비교 두 쌍(관계 그래프 − comp, 관계 그래프 − gazcomp(PMI))에서 판례 다중 도약의 이득이 admin full 보다 유의하게 큰가
판례 hard 는 보조(판정에 쓰지 않음)이다. 원고 정의 260문항과, 81.3 이 쓴 실험 쪽 정의 280문항(Vanilla RAG 가 두 판례를 다 찾지 못함)을 함께 낸다.
실행: cd analysis && python law_gain_compare.py"""
import math

from corpora_common import DATA, J, law_hard_ids, pred

G31, COMP, PMI, D31, D4 = "graphrag-org-fix", "linearrag-new-comp", "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm", "linearrag-new-gazcomp-llm4b"
PAIRS = [("관계 그래프 − comp", G31, COMP, "주"), ("관계 그래프 − gazcomp(PMI)", G31, PMI, "주"),
         ("31B 증류 − gazcomp(PMI)", D31, PMI, "보조"), ("4B 증류 − gazcomp(PMI)", D4, PMI, "보조")]
# admin full·wiki_ko: 원고 수록값과 같은 폴더(관계 그래프는 원본 방식 질의 단계, wiki LinearRAG 는 wiki_ko_v2, wiki 4B 증류는 4bv2).
# admin_full 은 corpora_common.pred 가 새 집합 파일(admin2_seq1/)로 읽는다
OTHER = {"admin_full": {G31: ("graphrag-org-fix", "admin_full"), COMP: ("linearrag-new-comp", "admin_full"), PMI: ("linearrag-new-gazcomp", "admin_full"),
                        D31: ("linearrag-new-gazcomp-llm", "admin_full"), D4: ("linearrag-new-gazcomp-llm4b", "admin_full")},
         "wiki_ko": {G31: ("graphrag-org-fix", "wiki_ko"), COMP: ("linearrag-new-comp", "wiki_ko_v2"), PMI: ("linearrag-new-gazcomp", "wiki_ko_v2"),
                     D31: ("linearrag-new-gazcomp-llm", "wiki_ko_v2"), D4: ("linearrag-new-gazcomp-llm4bv2", "wiki_ko_v2")}}


def gain(x, y):
    """문항별 d = x − y 의 평균과 표준오차(표본 표준편차 / √n), %p"""
    n = len(x)
    d = [int(p) - int(q) for p, q in zip(x, y)]
    m = sum(d) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1))
    return 100 * m, 100 * sd / math.sqrt(n), n


def fp(p):
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0") if p < 1 else "1"


def main():
    QM = {str(q["id"]): q for q in J(DATA / "law_ko/questions_law_multi.json")}
    VM = pred("vanillarag", "law_multi")
    sets = {"판례 다중 도약": sorted(QM), "판례 hard 260 (원고 정의, 보조)": law_hard_ids(),
            "판례 hard 280 (실험 쪽 정의, 81.3, 보조)": sorted(i for i in QM if not set(map(str, QM[i]["supporting_facts"])) <= set(map(str, VM[i]["retrieved"][:5])))}
    assert len(sets["판례 hard 280 (실험 쪽 정의, 81.3, 보조)"]) == 280
    law = {s: {str(r["id"]): bool(r["gpt4o"]) for r in pred(s, "law_multi").values()} for s in (G31, COMP, PMI, D31, D4)}
    other = {}
    for ds, m in OTHER.items():
        rows = {k: {i: bool(r["gpt4o"]) for i, r in pred(f, d).items()} for k, (f, d) in m.items()}
        ids = sorted(rows[G31])
        assert all(set(v) == set(ids) for v in rows.values())
        other[ds] = (rows, ids)
    G = {}
    for lab, a, b, _ in PAIRS:
        for c, ids in sets.items():
            G[c, lab] = gain([law[a][i] for i in ids], [law[b][i] for i in ids])
        for ds, (rows, ids) in other.items():
            G[ds, lab] = gain([rows[a][i] for i in ids], [rows[b][i] for i in ids])
    cols = list(sets) + ["admin_full", "wiki_ko"]
    print("## 코퍼스별 이득 (GPT-Acc, 문항별 차이의 평균 ± 표준오차, %p)\n")
    print("| 비교쌍 | 구분 | " + " | ".join(f"{c} (n={G[c, PAIRS[0][0]][2]})" for c in cols) + " |")
    print("|:--|:--|" + "--:|" * len(cols))
    for lab, _, _, kind in PAIRS:
        print(f"| {lab} | {kind} | " + " | ".join(f"{G[c, lab][0]:+.1f} ± {G[c, lab][1]:.1f}" for c in cols) + " |")
    print("\n## 코퍼스 사이의 비교 (이득의 차이 = 앞 코퍼스 − 뒤 코퍼스, z 검정 양측)\n")
    print("| 비교쌍 | 구분 | 코퍼스 | 이득 차이 [95% CI] (%p) | z | p |")
    print("|:--|:--|:--|:--|--:|:--|")
    verdict = {}
    for lab, _, _, kind in PAIRS:
        for c1, c2 in (("판례 다중 도약", "admin_full"), ("판례 다중 도약", "wiki_ko"), ("wiki_ko", "admin_full"),
                       ("판례 hard 260 (원고 정의, 보조)", "admin_full"), ("판례 hard 280 (실험 쪽 정의, 81.3, 보조)", "admin_full")):
            m1, s1, _ = G[c1, lab]
            m2, s2, _ = G[c2, lab]
            diff, se = m1 - m2, math.sqrt(s1 ** 2 + s2 ** 2)
            z = diff / se
            p = math.erfc(abs(z) / math.sqrt(2))
            print(f"| {lab} | {kind} | {c1} 대 {c2} | {diff:+.1f} [{diff - 1.96 * se:+.1f}, {diff + 1.96 * se:+.1f}] | {z:+.2f} | {fp(p)} |")
            if c1 == "판례 다중 도약" and c2 == "admin_full":
                verdict[lab] = (diff, p)
    print("\n## 판정 (주 비교 = 관계 그래프 두 쌍, 판례 다중 도약 대 admin full)\n")
    for alpha, al in ((0.05, "0.05"), (0.025, "Bonferroni 0.025")):
        k = sum(1 for lab, _, _, kind in PAIRS if kind == "주" and verdict[lab][0] > 0 and verdict[lab][1] < alpha)
        res = "지지" if k == 2 else "부분 지지" if k == 1 else "지지되지 않음"
        print(f"- 유의수준 {al}: 두 쌍 가운데 {k}쌍에서 판례 이득이 유의하게 큼 → {res}")
    for lab, _, _, kind in PAIRS:
        print(f"  - {lab} ({kind}): 이득 차이 {verdict[lab][0]:+.1f}%p, p {fp(verdict[lab][1])}")


if __name__ == "__main__":
    main()
