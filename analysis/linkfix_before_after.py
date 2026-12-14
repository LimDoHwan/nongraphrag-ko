"""연결 규칙 보정 전후의 비교(원고 41단계 제4장 제1절의 보정 전후 문단, README 11절).

보정 전: results/track_02/linkfix/문항별결과_시스템_원연결규칙.csv (원 연결 규칙, 저장소 fae4298 의 결과로 analysis/item_level_csv.py 가 만든 CSV)
보정 뒤: item_level/문항별결과_시스템.csv (지금 결과로 analysis/item_level_csv.py 가 만든 CSV. 먼저 그 스크립트를 돌린다)
두 CSV 에 함께 있는 (시스템, 집합) 가운데 값이 달라진 것만, 정답률(GPT-Acc)과 R@5 를 보정 전 → 보정 뒤, b/c(보정 뒤만 맞힘 / 보정 전만 맞힘),
정확 McNemar p 로 적는다. 지운 24개 시스템과 탐색 5행(공유 문서 138.3·139절)은 보정 뒤 CSV 에 없으므로 나오지 않는다.

실행: python analysis/item_level_csv.py && python analysis/linkfix_before_after.py
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results" / "track_02" / "linkfix" / "문항별결과_시스템_원연결규칙.csv"
NEW = ROOT / "item_level" / "문항별결과_시스템.csv"
ORDER = ["wiki_ko", "admin_single", "admin_full", "admin_hard", "finlaw_single", "finlaw_full", "finlaw_hard",
         "law_single", "law_multi", "law_hard"]


def read(p):
    out = defaultdict(dict)
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        out[(r["system"], r["dataset"])][r["question_id"]] = (r["gpt_acc"], r["r5"])
    return out


def test(old, new):
    ids = sorted(old)
    b = sum(1 for i in ids if new[i] and not old[i])
    c = sum(1 for i in ids if old[i] and not new[i])
    m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    return sum(old.values()) / len(ids), sum(new.values()) / len(ids), b, c, p


def fp(p):
    return "< 0.001" if p < 0.001 else ("1" if p >= 0.995 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}"))


def main():
    if not NEW.exists():
        raise SystemExit("item_level/문항별결과_시스템.csv 가 없다. 먼저 python analysis/item_level_csv.py")
    A, B = read(OLD), read(NEW)
    keys = sorted((k for k in A if k in B and set(A[k]) == set(B[k]) and A[k] != B[k]),
                  key=lambda k: (ORDER.index(k[1]) if k[1] in ORDER else 99, k[0]))
    print("# 연결 규칙 보정 전 → 보정 뒤 (값이 달라진 시스템·집합)\n")
    print("| 시스템 | 집합 | n | GPT-Acc 전 → 뒤 (b/c, p) | R@5 전 → 뒤 (b/c, p) |")
    print("|:--|:--|--:|:--|:--|")
    for s, d in keys:
        o, n = A[(s, d)], B[(s, d)]
        cells = []
        for j in (0, 1):
            if any(v[j] == "" for v in o.values()) or any(v[j] == "" for v in n.values()):
                cells.append("—")
                continue
            a, b_, bb, cc, p = test({i: int(v[j]) for i, v in o.items()}, {i: int(v[j]) for i, v in n.items()})
            cells.append(f"{a:.3f} → {b_:.3f} ({bb}/{cc}, {fp(p)})")
        print(f"| {s} | {d} | {len(o)} | {cells[0]} | {cells[1]} |")
    same = [k for k in A if k in B and A[k] == B[k]]
    print(f"\n값이 그대로인 (시스템, 집합) {len(same)}개: Vanilla RAG·HippoRAG2·dict·gazet 등 연결 규칙과 무관한 행이다.")


if __name__ == "__main__":
    main()
