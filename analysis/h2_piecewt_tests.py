"""가설 2 판정(원고 41단계 <표 21>·<표 30>): compsp + 조각 몫 나눔(A) 대 comp·noun·compsp(B), GPT-Acc, 정확 McNemar.

compsp + 조각 몫 나눔: 질의에서 이어진 명사 덩어리가 띄어쓰기 조각 k개로 나뉘면, 조각 엔티티의 출발 점수에 1/k를 곱한다
(붙인 엔티티와 나뉘지 않은 엔티티는 그대로). 문서 쪽 색인과 그래프는 compsp 와 같다. 실행 스크립트 scripts/linkfix/run_piecewt.py
(공유 문서 141.3에서 고정한 판, sha256 9cca28d3…), 실행 기록 results/track_02/linkfix/linkfix_piecewt*.json.

판정 규칙(공유 문서 141.6, 결과를 보기 전에 정함): 코퍼스마다 다중 도약 혼합 집합에서 A가 comp·noun 가운데 정답률이 낮은 쪽보다
유의하게(p < 0.05) 높으면 그 코퍼스에서 지지. 단일 도약·hard 집합은 함께 보고한다.

실행: python analysis/h2_piecewt_tests.py
"""
from linkfix_common import CORPORA, NAME, fd, fp, gpt, pair

A = "compsp + 조각 몫 나눔"


def main():
    print("# 가설 2: compsp + 조각 몫 나눔(A) 대 comp·noun·compsp(B), GPT-Acc (원고 41단계 <표 21>·<표 30>)\n")
    print("| 비교 (A 대 B) | 집합 | A | B | b/c | 차이 [95% 신뢰구간] | p |")
    print("|:--|:--|:--:|:--:|:--:|:--|:--|")
    res = {}
    for cn, (mix, hard, single) in CORPORA.items():
        for b in ("comp", "noun", "compsp"):
            for i, ds in enumerate(d for d in (mix, hard, single) if d):
                r = pair(gpt(A, ds), gpt(b, ds))
                res[(b, ds)] = r
                print(f"| {'대 ' + b + ' (' + cn + ')' if i == 0 else ''} | {NAME[ds]} | {r['A']:.3f} | {r['B']:.3f} | {r['b']}/{r['c']} | "
                      f"{fd(r['d'])} [{fd(r['lo'])}, {fd(r['hi'])}] | {fp(r['p'])} |")
    print("\n## 판정 (다중 도약 혼합 집합, comp·noun 가운데 낮은 쪽 대비)\n")
    print("| 코퍼스 | 낮은 쪽 | A − 낮은 쪽 (b/c, p) | 판정 |")
    print("|:--|:--|:--|:--|")
    for cn, (mix, _, _) in CORPORA.items():
        low = min(("comp", "noun"), key=lambda b: res[(b, mix)]["B"])
        r = res[(low, mix)]
        ok = r["d"] > 0 and r["p"] < 0.05
        print(f"| {cn} | {low} ({r['B']:.3f}) | {fd(r['d'])} ({r['b']}/{r['c']}, p {fp(r['p'])}) | {'지지' if ok else '지지되지 않음'} |")


if __name__ == "__main__":
    main()
