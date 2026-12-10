"""법률 단일 도약 선택 — 사용자 조정(2026-12-08): "반드시 통과할 조건은 '정답 판례를 주면 맞힌다' 하나. 그 안에서 '문서 없이는 틀리는 문항'을
먼저 뽑고, 모자라면 '문서 없이도 맞히는 문항'으로 채워 300문항. 문항마다 어느 쪽인지 표시. 행정문서 단일 도약에는 이 조건이 없었기 때문."
점검 결과는 scripts/law/l0_single_haiku.py 의 캐시를 그대로 쓴다(새 API 호출 없음).
규칙: 정답 문서 하나에 질문 하나(71.2의 1). 정답 문서는 시드 42로 섞은 순서(71.2와 같은 순서).
  1차: 섞은 순서대로, 그 문서의 "판례를 주면 맞고 문서 없이는 틀림" 질문 가운데 우선순위(사실·설명형 → 예·아니오형, 같은 유형은 문서별 시드) 첫 것.
  2차: 1차에서 고르지 못한 문서를 같은 순서로, "판례를 주면 맞고 문서 없이도 맞음" 질문 가운데 같은 우선순위 첫 것. 300에서 멈춘다.
산출: data/law_ko/questions_law_single.json (필드 nodoc_correct: 문서 없이도 맞힌 문항이면 true)"""
# [공개본] 실험 작업본에서 바꾼 곳: 보고용 집계를 공개하지 않은 처음 판 424문항 대신 다중 도약 422문항으로(선택 결과는 같음)
import json, random
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/law_ko"
rows = json.load(open(D / "single_checked.json", encoding="utf-8"))
by = defaultdict(list)
for r in rows:
    by[r["doc"]].append(r)
docs = sorted(by); random.Random(42).shuffle(docs)


def order(d):
    qs = by[d][:]; rng = random.Random(f"42-{d}")
    fact = [q for q in qs if q["answer_type"] != "예·아니오형"]; yn = [q for q in qs if q["answer_type"] == "예·아니오형"]
    rng.shuffle(fact); rng.shuffle(yn)
    return fact + yn


sel, used = [], set()
for stage, cond in ((1, lambda q: q["check"]["doc"] is True and q["check"]["none"] is False), (2, lambda q: q["check"]["doc"] is True and q["check"]["none"] is True)):
    for d in docs:
        if len(sel) == 300:
            break
        if d in used:
            continue
        pick = next((q for q in order(d) if cond(q)), None)
        if pick:
            sel.append((stage, pick)); used.add(d)
out = [{"id": f"lsg_{q['qa_id']}", "question": q["question"], "answer": q["answer"], "commentary": q["commentary"], "docs": [q["doc"]], "supporting_facts": [q["doc"]],
        "answer_type": q["answer_type"], "nodoc_correct": q["check"]["none"] is True, "select_stage": st, "qa_id": q["qa_id"], "case_no": q["case_no"],
        "question_type": "single-hop", "source": "aihub71723_QA", "check": q["check"]} for st, q in sel]
json.dump(out, open(D / "questions_law_single.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
from collections import Counter
print(f"선택 {len(out)}: 문서 없이는 틀림 {sum(not q['nodoc_correct'] for q in out)}, 문서 없이도 맞음 {sum(q['nodoc_correct'] for q in out)}")
print("답 유형(전체):", dict(Counter(q["answer_type"] for q in out)), "/ 문서 없이는 틀림만:", dict(Counter(q["answer_type"] for q in out if not q["nodoc_correct"])))
print(f"판례를 주면 맞는 질문이 있는 정답 문서 {len({r['doc'] for r in rows if r['check']['doc']})}건, 서로 다른 정답 문서 {len({q['docs'][0] for q in out})}")
multi = {d for x in json.load(open(D / "questions_law_multi.json", encoding="utf-8")) for d in x["docs"]}
print(f"다중 도약 정답 문서와 겹치는 문항 {sum(q['docs'][0] in multi for q in out)}")
