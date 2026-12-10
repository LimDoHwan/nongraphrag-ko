"""법률 단일 도약 집합(공유 문서 70절) 후보 세기 (2026-12-08, 파일만 읽음, API 없음).
Other.zip/QA데이터(사람이 쓴 상황형 질문)에서 reference_court_case 의 사건번호를 뽑아 법률 코퍼스(11,364건)와 맞춘다.
출력: 표준 출력(logs/l0_single_survey.md), data/law_ko/single_pool.json(후보와 답 유형, 원문 포함 — 비공개 대상)"""
# [공개본] 실험 작업본에서 바꾼 곳: 보고용 집계를 공개하지 않은 처음 판 424문항 대신 다중 도약 422문항으로
import json, re, zipfile
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/law_ko"
CASE = re.compile(r"(\d{2,4})\s?([가-힣]{1,4})\s?(\d{1,7})")
chunks = json.load(open(D / "chunks_law.json", encoding="utf-8"))
by_no = {re.sub(r"\s", "", c["case_no"]): str(c["passage_id"]) for c in chunks}
civil = json.load(open(D / "raw/civil_index.json", encoding="utf-8"))
civil_no = {re.sub(r"\s", "", v["case_no"]) for v in civil.values()}
multi = json.load(open(D / "questions_law_multi.json", encoding="utf-8")); mgold = {d for q in multi for d in q["docs"]}
z = zipfile.ZipFile(D / "raw/Other.zip")
qa = [json.loads(z.read(n).decode("utf-8-sig")) for n in z.namelist() if n.endswith(".json")]
YES = re.compile(r"^\s*(네|예|아니요|아니오|아니|아닙니다|그렇습니다|그렇지 않습니다|가능합니다|불가능합니다|할 수 있습니다|할 수 없습니다|없습니다|있습니다)\s*[,.!]?")


def atype(a):
    a = (a or "").strip()
    if YES.match(a):
        return "예·아니오형"
    return "그 밖(사실·설명형)"


pool, stat = [], Counter()
for x in qa:
    ref = x.get("reference_court_case") or ""
    nos = list(dict.fromkeys(f"{a}{b}{c}" for a, b, c in CASE.findall(ref)))
    inc = [n for n in nos if n in by_no]
    stat["질문 전체"] += 1
    stat["관련 판례 적힘"] += bool(nos)
    stat["관련 판례 중 민사 15,286건에 든 것이 있음"] += any(n in civil_no for n in nos)
    if len(inc) == 1:
        stat["코퍼스 안 판례가 정확히 한 건"] += 1
        only = len(nos) == 1
        stat["  그 가운데 관련 판례가 그 한 건뿐"] += only
        pool.append({"qa_id": x["id"], "title": x["title"], "question": x["question"], "answer": x["answer"], "commentary": x["commentary"],
                     "doc": by_no[inc[0]], "case_no": inc[0], "n_ref_cases": len(nos), "answer_type": atype(x["answer"]), "in_multi_gold": by_no[inc[0]] in mgold})
    elif len(inc) > 1:
        stat["코퍼스 안 판례가 두 건 이상"] += 1
for k, v in stat.items():
    print(f"- {k}: {v:,}")
print(f"- 후보(코퍼스 안 판례 정확히 한 건)의 답 유형: " + ", ".join(f"{k} {v:,}" for k, v in Counter(p["answer_type"] for p in pool).most_common()))
only = [p for p in pool if p["n_ref_cases"] == 1]
print(f"- 관련 판례가 그 한 건뿐인 후보의 답 유형: " + ", ".join(f"{k} {v:,}" for k, v in Counter(p["answer_type"] for p in only).most_common()))
print(f"- 후보의 정답 문서가 다중 도약 424문항의 정답 문서와 겹치는 것: {sum(p['in_multi_gold'] for p in pool):,}")
print(f"- 후보의 서로 다른 정답 문서: {len({p['doc'] for p in pool}):,}")
print("- 답의 첫머리 상위: " + ", ".join(f"{k!r} {v}" for k, v in Counter((p['answer'] or '')[:8] for p in pool).most_common(12)))
fact = [p for p in pool if p["answer_type"] != "예·아니오형"]
print("\n사실·설명형 답 예 5개:")
for p in fact[:5]:
    print(f"  - 질문: {p['question'][:90]} / 답: {p['answer'][:80]}")
json.dump(pool, open(D / "single_pool.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
