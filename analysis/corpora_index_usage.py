"""부록 F <표 98>(금융·법률 문서 코퍼스의 색인 사용량과 처리 시간)과 판례의 같은 값을 사용량 기록에서 낸다(읽기만, README 9절).

입력: results/track_02/index_usage/
  {finlaw,law}_openie_usage_{4b,31b}.jsonl : 추출 호출마다 한 줄(단계 NER/RE, 입력·출력 토큰, 시간, 종료 사유, 시각 t)
  finlaw_graph_cost_{4b,31b}_{finlaw_full,finlaw_single}.json, law_graph_cost_{4b,31b}.json : 관계 그래프 구축 시간
  finlaw_index_cost_{finlaw_full,finlaw_single}.json, law_index_cost_nollm.json : LinearRAG 색인 시간(임베딩 포함)
추출 경과 시간은 첫 호출과 마지막 호출의 시각 차이다. 31B 금융·법률 추출은 서버 두 대를 함께 쓴 구간이 있어 4B 와 그대로 견줄 수 없다(원고 주).
금융·법률은 단일 도약과 다중 도약 코퍼스를 합친 서로 다른 문단 10,898개에 한 번 추출했다. 원고의 "색인 LLM 호출"은 문서 수 × 2(NER·RE)로 적었다.
실행: cd analysis && python corpora_index_usage.py"""
import json
from collections import defaultdict

from corpora_common import RES

U = RES / "index_usage"


def usage(f):
    c = defaultdict(lambda: [0, 0, 0])
    ts = []
    for line in open(U / f, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            s = c[d["stage"]]
            s[0] += 1
            s[1] += d["prompt_tokens"] or 0
            s[2] += d["completion_tokens"] or 0
            ts.append(d["t"])
    return c, (max(ts) - min(ts)) / 60


def main():
    for corp, gfull in (("finlaw", "_finlaw_full"), ("law", "")):
        print(f"\n## {'금융·법률 문서' if corp == 'finlaw' else '판례'}\n")
        print("| 항목 | 4B (gemma-4-E4B-it) | 31B (gemma-4-31B-it) |")
        print("|:--|--:|--:|")
        u = {m: usage(f"{corp}_openie_usage_{m}.jsonl") for m in ("4b", "31b")}
        print("| 개체명 인식 호출 수 | " + " | ".join(f"{u[m][0]['NER'][0]:,}" for m in ("4b", "31b")) + " |")
        print("| 개체명 인식 입력 / 출력 토큰 | " + " | ".join(f"{u[m][0]['NER'][1]:,} / {u[m][0]['NER'][2]:,}" for m in ("4b", "31b")) + " |")
        print("| 관계 추출 호출 수 | " + " | ".join(f"{u[m][0]['RE'][0]:,}" for m in ("4b", "31b")) + " |")
        print("| 관계 추출 입력 / 출력 토큰 | " + " | ".join(f"{u[m][0]['RE'][1]:,} / {u[m][0]['RE'][2]:,}" for m in ("4b", "31b")) + " |")
        print("| 추출 경과 시간(첫 호출 ~ 마지막 호출) | " + " | ".join(f"{u[m][1]:.1f}분" for m in ("4b", "31b")) + " |")
        g = {m: json.load(open(U / f"{corp}_graph_cost_{m}{gfull}.json", encoding="utf-8")) for m in ("4b", "31b")}
        print(f"| 관계 그래프 구축 ({'finlaw full' if corp == 'finlaw' else '판례 11,364건'}) | " + " | ".join(f"{g[m]['seconds_total']:.0f}초" for m in ("4b", "31b")) + " |")
        ic = json.load(open(U / ("finlaw_index_cost_finlaw_full.json" if corp == "finlaw" else "law_index_cost_nollm.json"), encoding="utf-8"))
        run = {r["system"]: r for r in ic["runs"]}
        d4 = next(r for k, r in run.items() if k.startswith("gazcomp(4B"))
        d31 = next(r for k, r in run.items() if k.startswith("gazcomp(31B"))
        print(f"| 증류 사전 색인 | {d4['index_seconds_total']:.0f}초 | {d31['index_seconds_total']:.0f}초 |")
        print("\nLLM 을 쓰지 않는 색인의 처리 시간(임베딩 포함): " + ", ".join(
            f"{k.split(' (')[0]} {r['index_seconds_total']:.0f}초" for k, r in run.items() if "증류" not in k))


if __name__ == "__main__":
    main()
