"""통합 결과표(RESULTS.md, 원고 28단계까지의 부록 B)의 17개 시스템 행 (× 4개 집합의 GPT-Acc·R@5·Contain) 재생성. 탐색 조건 6행은 integrated_table.py.
2026-12-14: 연결 규칙 보정 뒤 다시 내지 않은 24개 시스템을 뺐다(README 11절). 보정 뒤 LinearRAG 행의 기준값은 이 저장소 결과에서 센 값(회귀 점검).

문항별 결과에서 지표를 다시 계산하고, analysis/reference/appendix_b.csv(논문 수록값)와 비교한다.
불일치가 있으면 종료 코드 1.
admin full·hard 는 새 집합(312·87문항, 2026-12-12)이다. 기준값은 원고 39단계 <표 19>와 공유 문서 128.4(Contain)의 10개 비교 시스템 값이고,
새 집합에서 실행하지 않은 시스템의 칸은 —(대조 없음), 응답 없이 검색만 있는 comp 검색 조정 구성은 R@5 만 낸다.

실행: python analysis/master_table.py
"""
import csv
import sys

from common import DATASETS, ROOT, has, load, rate, systems

COLS = [("wiki_ko", "acc"), ("wiki_ko", "contain"),
        ("admin_single", "acc"), ("admin_single", "r5"), ("admin_single", "contain"),
        ("admin_full", "acc"), ("admin_full", "r5"), ("admin_full", "contain"),
        ("admin_hard", "acc"), ("admin_hard", "r5"), ("admin_hard", "contain")]


def main():
    ref = {}
    with open(ROOT / "analysis" / "reference" / "appendix_b.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[r["name"]] = r
    head = "| 시스템 | " + " | ".join(f"{d} {m}" for d, m in COLS) + " |"
    print(head)
    print("|:--|" + "--:|" * len(COLS))
    bad = rounding = 0
    for s in systems():
        res = {d: load(s, d) for d in DATASETS if has(s, d, answers=False)}
        cells = []
        for d, m in COLS:
            x = rate(res[d], m) if d in res else None
            if x is None:
                cells.append("—")
                continue
            v = f"{x:.3f}"
            r = ref.get(s["name"], {}).get(f"{d}_{m}")
            if r and r != v:
                if abs(float(r) - float(v)) <= 0.0011:
                    rounding += 1
                    v += f" (논문 {r}, 반올림)"
                else:
                    bad += 1
                    v += f" (논문 {r}, 불일치)"
            cells.append(v)
        mark = " ◆" if s["main10"] == "1" else ""
        print(f"| {s['name']}{mark} | " + " | ".join(cells) + " |")
    print(f"\n논문 수록값과 불일치: {bad}칸, 반올림 차이(±0.001): {rounding}칸")
    if rounding:
        print("반올림 차이는 논문 쪽이 소수 넷째 자리에서 한 번 반올림한 값을 다시 반올림한 것이다. 이 표의 값이 정확하다.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
