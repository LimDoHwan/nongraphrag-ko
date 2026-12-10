"""평가 집합의 카테고리 분포(정답 근거 문서 기준) (2026-12-10, 공유 문서 106절).

원고 34단계 제3장 제2절 2항의 "카테고리 분포" 문단(원고 33단계의 <표 10>, 34단계에서 원고에서 빠진 표)의 값을 낸다.
원고에는 admin full의 값만 남아 있고, 이 스크립트는 admin hard와 admin single도 함께 센다.

카테고리는 AI 허브 원천의 문서 분류(doc_class)이다. 공개 파일에는 문서 분류가 없으므로 다시 세려면 원천에서 복원한
data/admin_ko/docs_train.json, docs_val.json 이 있어야 한다(재현 수준 ②: README 2절의 1~3단계 중 load_raw 까지).
그 파일이 없으면 저장된 집계(results/track_02/category_distribution.csv)를 읽어 보여 준다.

세는 단위: 질의마다의 정답 근거 문서. admin full 279문항 × 2 = 558, admin hard 103문항 × 2 = 206,
admin single 300문항 × 1 = 300. 같은 문서가 여러 질의의 정답이면 그만큼 센다(코퍼스의 고유 정답 문서 수와 다를 수 있다).

실행: python analysis/category_distribution.py                 # 복원 파일이 있으면 세고, 없으면 저장된 집계를 보여 준다
      python analysis/category_distribution.py --save          # 센 값을 results/track_02/category_distribution.csv 에 쓴다
      python analysis/category_distribution.py --docs-dir DIR  # docs_train.json·docs_val.json 이 다른 폴더에 있을 때
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "admin_ko"
SAVED = ROOT / "results" / "track_02" / "category_distribution.csv"
SETS = ("admin_full", "admin_hard", "admin_single")
# 원고에 남은 값(제3장 제2절 2항, admin full): 대조용
MANUSCRIPT_FULL = {"국토관리": 112, "공공행정": 110, "과학기술": 109, "환경기상": 77, "산업고용": 9, "문화관광": 7}


def gold_docs():
    """집합마다 질의별 정답 근거 문서 ID 목록(중복 포함)."""
    full = json.load(open(DATA / "questions_anchored.json", encoding="utf-8"))
    hard = json.load(open(DATA / "questions_admin_hard.json", encoding="utf-8"))
    single = json.load(open(DATA / "questions_admin_single_ids.json", encoding="utf-8"))  # [문항 ID, 정답 문서 ID, ...]
    return {
        "admin_full": [str(p) for q in full for p in q["supporting_facts"]],
        "admin_hard": [str(p) for q in hard for p in q["supporting_facts"]],
        "admin_single": [str(r[1]) for r in single],
    }


def count(docs_dir):
    cls = {}
    for split in ("docs_train.json", "docs_val.json"):
        for d in json.load(open(docs_dir / split, encoding="utf-8")):
            cls[str(d["passage_id"])] = d["doc_class"] or "(없음)"
    gold = gold_docs()
    return {s: Counter(cls[p] for p in gold[s]) for s in SETS}


def rows_from(counts):
    cats = sorted({c for s in SETS for c in counts[s]}, key=lambda c: (c == "기타", -counts["admin_full"][c], c))
    rows = [{"category": c, **{s: counts[s][c] for s in SETS}} for c in cats]
    rows.append({"category": "합계", **{s: sum(counts[s].values()) for s in SETS}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-dir", default=str(DATA), help="docs_train.json·docs_val.json 이 있는 폴더")
    ap.add_argument("--save", action="store_true", help=f"{SAVED.relative_to(ROOT)} 에 쓴다")
    args = ap.parse_args()
    docs_dir = Path(args.docs_dir)

    if (docs_dir / "docs_train.json").exists() and (docs_dir / "docs_val.json").exists():
        rows = rows_from(count(docs_dir))
        src = "복원한 문서 파일에서 셈"
        if args.save:
            with open(SAVED, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["category", *SETS])
                w.writeheader()
                w.writerows(rows)
    else:
        if args.save:
            raise SystemExit(f"{docs_dir}에 docs_train.json·docs_val.json 이 없어 셀 수 없다(README 2절)")
        rows = [{k: (v if k == "category" else int(v)) for k, v in r.items()}
                for r in csv.DictReader(open(SAVED, encoding="utf-8"))]
        src = f"복원 파일이 없어 저장된 집계({SAVED.relative_to(ROOT)})를 읽음"

    print(f"# 평가 집합의 카테고리 분포 (정답 근거 문서 기준, {src})\n")
    print("| 카테고리 | admin full | admin hard | admin single |")
    print("|:--|--:|--:|--:|")
    for r in rows:
        print(f"| {r['category']} | {r['admin_full']} | {r['admin_hard']} | {r['admin_single']} |")

    full = {r["category"]: r["admin_full"] for r in rows}
    diff = {c: (v, full.get(c)) for c, v in MANUSCRIPT_FULL.items() if full.get(c) != v}
    print("\n원고 제3장 제2절 2항의 admin full 값(6개 카테고리)과의 대조:", "모두 같음" if not diff else f"다름 {diff}")


if __name__ == "__main__":
    main()
