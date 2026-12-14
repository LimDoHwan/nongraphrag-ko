"""RQ3 방식 선택(원고 41단계 <표 34>, 제4장 제7절 제3항): 문서 성격에 따라 LLM 관계 그래프 RAG, 경량 추출 관계 없는 그래프 RAG,
밀집 검색 가운데 무엇을 고르는가. 선택 규칙(공유 문서 142.3, 원고 제3장 제5절 <표 18>의 RQ3 행)을 코퍼스마다 차례로 적용한다.

  1. 다중 도약 혼합 집합에서 Vanilla RAG보다 유의하게(정확 McNemar, 0.05) 높은 그래프 방식(HippoRAG2 31B·4B, comp, 통계 사전)이
     없으면 → 밀집 검색
  2. 있으면 가설 4: 경량 추출 LinearRAG(comp·통계 사전)가 HippoRAG2 31B 보다 실질적 차이(10%)만큼 낮지 않으면 → 경량 추출 관계 없는 그래프 RAG
  3. 그렇지 않고 HippoRAG2 가 유의하게 높으면 → LLM 관계 그래프 RAG(정당화는 비용 분석으로)
  4. 고른 방식이 단일 도약 집합에서 Vanilla RAG보다 유의하게 낮으면 함께 적는다.
탐색 필수 집합(hard)은 쓰지 않는다(Vanilla RAG가 놓친 질의로 만든 집합이라 Vanilla RAG 와의 비교가 그래프 쪽에 유리하다).

실행: python analysis/rq3_selection.py
"""
from linkfix_common import CORPORA, NAME, fd, fp, gpt, pair

GRAPH = ["HippoRAG2 31B", "HippoRAG2 4B", "comp", "통계 사전"]
LIGHT = ["comp", "통계 사전"]


def main():
    print("# RQ3 방식 선택 (원고 41단계 <표 34>)\n")
    print("## 정답률과 Vanilla RAG 대비 차이 (GPT-Acc, 방식 − Vanilla RAG %p, b/c, 정확 McNemar p)\n")
    print("| 집합 | Vanilla RAG | " + " | ".join(GRAPH) + " |")
    print("|:--|--:|" + ":--|" * len(GRAPH))
    R = {}
    for cn, (mix, _, single) in CORPORA.items():
        for ds in (d for d in (mix, single) if d):
            V = gpt("Vanilla RAG", ds)
            cells = []
            for g in GRAPH:
                r = pair(gpt(g, ds), V)
                R[(g, ds)] = r
                cells.append(f"{r['A']:.3f}, {fd(r['d'])} ({r['b']}/{r['c']}, {fp(r['p'])})")
            print(f"| {NAME[ds]} | {sum(V.values()) / len(V):.3f} | " + " | ".join(cells) + " |")
    print("\n## 규칙 적용\n")
    print("| 코퍼스 | 1단계: Vanilla RAG보다 유의하게 높은 그래프 방식 | 2단계: 가설 4 (31B − 경량, 95% 상한 / 실질적 차이) | 고른 방식 | 4단계: 단일 도약에서 유의하게 낮음 |")
    print("|:--|:--|:--|:--|:--|")
    for cn, (mix, _, single) in CORPORA.items():
        sig = [g for g in GRAPH if R[(g, mix)]["d"] > 0 and R[(g, mix)]["p"] < 0.05]
        h4 = {}
        for light in LIGHT:
            r = pair(gpt("HippoRAG2 31B", mix), gpt(light, mix))
            h4[light] = (r["hi"], r["A"] * 10)
        h4ok = all(hi < m for hi, m in h4.values())
        if not sig:
            pick, chosen = "밀집 검색", ["Vanilla RAG"]
        elif h4ok:
            pick, chosen = "경량 추출 관계 없는 그래프 RAG", LIGHT
        elif any(g.startswith("HippoRAG2") for g in sig):
            pick, chosen = "LLM 관계 그래프 RAG", ["HippoRAG2 31B"]
        else:
            pick, chosen = "판정 보류", []
        low = []
        if single and pick != "밀집 검색":
            low = [f"{c} {fd(R[(c, single)]['d'])} (p {fp(R[(c, single)]['p'])})" for c in chosen
                   if R[(c, single)]["d"] < 0 and R[(c, single)]["p"] < 0.05]
        elif single:
            low = [f"(참고) {c} {fd(R[(c, single)]['d'])} (p {fp(R[(c, single)]['p'])})" for c in LIGHT
                   if R[(c, single)]["d"] < 0 and R[(c, single)]["p"] < 0.05]
        print(f"| {cn} | {', '.join(sig) or '없음'} | " + "; ".join(f"{k} {hi:+.1f} / {m:.1f}" for k, (hi, m) in h4.items())
              + f" | {pick} | {', '.join(low) or '없음'} |")


if __name__ == "__main__":
    main()
