# 문단 유사도 비중 11단계 시험(완전 일치 규칙)에서 "가장 좋은 값"의 검색 결과를 답 생성용 파일로 꺼낸다 (2026-12-14, 137.7 이어서).
"""원고의 정답률 확인(문항별결과_스윕확인용.csv: comp 와 4B 증류 사전을 0.05 와 최고점에서 답까지 냄)을 완전 일치 규칙으로 다시 내기 위한 입력.
최고점 규칙은 원고(a15_h4_seq1.py ①)와 같다: 행정 full 의 R@5 가 가장 높은 값, 같으면 가장 작은 값. 그 값을 admin single 에도 그대로 쓴다.
0.05 쪽은 기본 설정 재검색 결과(comp_*, gazcomp_llm4b_*)와 같으므로 따로 만들지 않는다.
입력: results/track_02/linkfix_exact/sweep/{comp|gazcomp_llm4b}_{admin2_full|admin_single}.json (sweep_exact.py)
출력: results/track_02/linkfix_exact/{comp-peak|gazcomp_llm4b-peak}_{admin2_full|admin_single}.json (answers.py·judge.py 가 읽는 형식: items 의 id·retrieved·r5)
실행: python scripts/linkfix/h4_peak_files.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset  # noqa: E402
EX = ROOT / "results/track_02/linkfix_exact"; SW = EX / "sweep"
OLD_PEAK = {"comp": "1.0", "gazcomp_llm4b": "0.7"}          # 원고(고치기 전) 최고점, results/track_02/admin2_seq1/h4_peaks.json
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
for ser in ("comp", "gazcomp_llm4b"):
    full = J(SW / f"{ser}_admin2_full.json")
    r = full["meta"]["r5_by_pnw"]; pnws = [str(p) for p in full["meta"]["pnws"]]
    best = max(r[p] for p in pnws); peak = next(p for p in pnws if r[p] == best)
    for ds in ("admin2_full", "admin_single"):
        sw = full if ds == "admin2_full" else J(SW / f"{ser}_{ds}.json")
        top = sw["top5"][peak]
        Q = load_dataset(ds)[1]
        items = []
        for q in Q:
            ret = [str(x) for x in top[q["id"]]]
            items.append({"id": q["id"], "retrieved": ret, "r5": int(set(map(str, q["supporting"])) <= set(ret))})
        out = {"system": f"linearrag-new-{ser}-peak", "dataset": ds, "n": len(items), "pnw": float(peak), "old_peak": float(OLD_PEAK[ser]),
               "peak_rule": "행정 full R@5 최고(같으면 가장 작은 값), 완전 일치 규칙 스윕", "source": str((SW / f"{ser}_{ds}.json").relative_to(ROOT)),
               "r5": round(sum(x["r5"] for x in items) / len(items), 4), "items": items}
        f = EX / f"{ser}-peak_{ds}.json"
        assert not f.exists(), f"이미 있다: {f.name}"
        json.dump(out, open(f, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[peak] {ser} {ds}: 최고점 {peak} (원고 {OLD_PEAK[ser]}), R@5 {out['r5']:.3f}", flush=True)
