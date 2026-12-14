"""가설 4 판정(원고 41단계 <표 26>): 경량 추출 LinearRAG(대표 구성 comp·통계 사전)가 HippoRAG2 보다 실질적 차이만큼 낮지 않은가.

차이 = HippoRAG2 − 경량 추출(GPT-Acc, %p)의 짝지은 Wald 95% 구간 상한(한쪽 2.5%)이 실질적 차이(HippoRAG2 정답률의 10%,
민감도 5%)보다 작으면 "낮지 않음", 아니면 "미확인"이다(공유 문서 141.5, 원고 제3장 제5절). 97.5% 상한도 함께 적는다.
판정 집합은 네 코퍼스의 다중 도약 혼합 집합이고, 탐색 필수 집합(hard)은 참고로 적는다. HippoRAG2 4B 대비도 함께 낸다.

실행: python analysis/h4_noninferiority.py
"""
from linkfix_common import CORPORA, NAME, fd, gpt, pair


def main():
    print("# 가설 4: HippoRAG2 − 경량 추출 LinearRAG (GPT-Acc, %p, 원고 41단계 <표 26>)\n")
    print("| 집합 | 그래프 | 경량 추출 | 그래프 / 경량 | 차이 [95% 구간] | 97.5% 상한 | 실질적 차이 10% / 5% | 판정 10% | 판정 5% |")
    print("|:--|:--|:--|:--|:--|--:|:--|:--|:--|")
    for kind in ("mix", "hard"):
        for cn, (mix, hard, _) in CORPORA.items():
            ds = mix if kind == "mix" else hard
            if ds is None:
                continue
            for g in ("HippoRAG2 31B", "HippoRAG2 4B"):
                for light in ("comp", "통계 사전"):
                    r = pair(gpt(g, ds), gpt(light, ds))
                    m10, m5 = r["A"] * 10, r["A"] * 5     # %p
                    print(f"| {NAME[ds]} | {g[-3:].strip()} | {light} | {r['A']:.3f} / {r['B']:.3f} | {fd(r['d'])} [{fd(r['lo'])}, {fd(r['hi'])}] | "
                          f"{r['hi975']:.1f} | {m10:.1f} / {m5:.1f} | {'낮지 않음' if r['hi'] < m10 else '미확인'} | "
                          f"{'낮지 않음' if r['hi'] < m5 else '미확인'} |")
        if kind == "mix":
            print("| (참고) 탐색 필수 집합 | | | | | | | | |")


if __name__ == "__main__":
    main()
