# [admin2] 관계 그래프 구현 설정 민감도(2026-12-12, 공유 문서 120.4-6·123.2-2). 부록 D <표 63> 대응.
"""scripts/p6_synonym_check.py(12-07, 공유 문서 49·53·55절)를 admin2_full 에 그대로 돌린 출력(cache/track_02/p5_diag/syn_{org|4b}_admin2_full.json,
여섯 조건의 문항별 상위 5)을 답 생성용 검색 파일로 옮긴다. 세 조건을 쓴다.
  fix1x  : 우리 유사어 간선 + 사실 간선 1배(원본 2f52a86 이후의 간선 등록)            (둘째 조건)
  syn437 : 원본 규칙 유사어 간선 + d437bfb 간선 무게(사실 간선 방향별 등록)          (다섯째 조건)
  syn5c8 : 원본 규칙 유사어 간선 + d5c8329 간선 무게(쌍마다 간선 하나)              (여섯째 조건)
검산: 첫째 조건(우리 유사어 + 2배 = 채택한 원본 방식)이 한 스레드 그래프 검색(p1_retrieval_seq, 118.7)과 문항마다 같아야 한다.
출력: results/track_02/p1_retrieval_seq1/admin2_graphrag-{org|4b}-{fix1x|syn437|syn5c8}_{admin2_full|admin2_hard}.json (hard 는 full 에서 자름)
실행: python scripts/admin2/a20_graph_sens_export.py org 4b"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset  # noqa: E402
DS = "admin2_full"
SEQ, OUT = ROOT / "results/track_02/p1_retrieval_seq", ROOT / "results/track_02/p1_retrieval_seq1"
OUT.mkdir(parents=True, exist_ok=True)
Q = {q["id"]: q for q in load_dataset(DS)[1]}
HARD = {q["id"] for q in load_dataset("admin2_hard")[1]}
DESC = {"fix1x": (1, "원본 필터 프롬프트 + 원본 출발 가중치 + 우리 유사어 간선 + 사실 간선 1배(원본 2f52a86 이후)"),
        "syn437": (4, "원본 필터 프롬프트 + 원본 출발 가중치 + 원본 규칙 유사어 간선(영숫자 3자 이상, 0.8 이상, 최대 100개) + d437bfb 간선 무게"),
        "syn5c8": (5, "원본 필터 프롬프트 + 원본 출발 가중치 + 원본 규칙 유사어 간선(영숫자 3자 이상, 0.8 이상, 최대 100개) + d5c8329 간선 무게")}
for v in sys.argv[1:]:
    d = json.load(open(ROOT / f"cache/track_02/p5_diag/syn_{v}_{DS}.json", encoding="utf-8"))
    assert d["labels"] == ["ours_syn_2x", "ours_syn_1x", "nosyn_2x", "nosyn_1x", "origrule_d437bfb", "origrule_d5c8329"]
    fix = {str(x["id"]): x for x in json.load(open(SEQ / f"admin2_graphrag-{v}-fix_{DS}.json", encoding="utf-8"))["items"]}
    items = {str(it["id"]): it["retrieved"] for it in d["items"]}
    same = sum([str(x) for x in items[i][0]] == [str(x) for x in fix[i]["retrieved"][:5]] for i in fix)
    print(f"[graph-sens] {v}: 채택 조건 재계산 = 한 스레드 그래프 검색 {same}/{len(fix)}", flush=True)
    assert same == len(fix), "채택 조건이 한 스레드 그래프 검색과 다르다"
    for tag, (gi, desc) in DESC.items():
        its = [{"id": i, "retrieved": [str(x) for x in items[i][gi]], "mode": fix[i].get("mode"),
                "r5": int(set(map(str, Q[i]["supporting"])) <= {str(x) for x in items[i][gi]})} for i in fix]
        for ds2, sub in ((DS, its), ("admin2_hard", [x for x in its if x["id"] in HARD])):
            f = OUT / f"admin2_graphrag-{v}-{tag}_{ds2}.json"
            assert not f.exists(), f"이미 있다: {f}"
            r5 = sum(x["r5"] for x in sub) / len(sub)
            json.dump({"system": f"graphrag-{v}-{tag}", "dataset": ds2, "n": len(sub), "r5": round(r5, 4), "retrieval": desc,
                       "method": "scripts/p6_synonym_check.py(한 스레드, 필터는 filter_orig 캐시만)", "items": sub},
                      open(f, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"[graph-sens] graphrag-{v}-{tag} {ds2}: R@5 {r5:.3f}", flush=True)
