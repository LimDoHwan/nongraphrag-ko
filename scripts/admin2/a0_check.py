"""행정문서 새 다중 도약 집합(admin2) 파일 점검 (2026-12-11, 공유 문서 115.6-1). 읽기만 한다. 결과를 보기 전의 점검이다.
점검: 문항 수(312·87), hard ⊂ full·hard 표시, 정답 문단이 코퍼스에 있음, 기존 10,554문단이 순서·글자 그대로, 새 문단 518개는 기존에 없음,
     gold_in_base 102개가 기존 방해 문단, 옛 정답 문단 852개와 겹침 없음, 다리·답이 질문에 없음, 다리가 두 문단에 있음, 답이 문단 B에 있음.
실행: python scripts/admin2/a0_check.py"""
import json, re
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / "data/admin_ko"
J = lambda f: json.load(open(A / f, encoding="utf-8"))
F, H, C2, C1, GB = J("questions_admin2_full.json"), J("questions_admin2_hard.json"), J("chunks_full2.json"), J("chunks_full.json"), J("gold_in_base.json")
ok = lambda c, m: print(("  통과 " if c else "  실패 ") + m)
print(f"full {len(F)}, hard {len(H)}, 코퍼스 {len(C2):,} (기존 {len(C1):,})")
ok(len(F) == 312 and len(H) == 87, "문항 수 312·87")
fid = {q["id"]: q for q in F}
ok(len(fid) == len(F), "full 문항 ID 중복 없음")
ok(all(q["id"] in fid and q == fid[q["id"]] for q in H), "hard 의 모든 문항이 full 에 같은 내용으로 있음")
ok({q["id"] for q in F if q["hard"]} == {q["id"] for q in H}, "full 의 hard 표시 = hard 파일")
ok(C2[:len(C1)] == C1, "기존 10,554문단이 순서·필드·글자 그대로")
new = C2[len(C1):]
ok([c["chunk_id"] for c in C2] == list(range(len(C2))), "chunk_id 0~11071 연속")
base_pid = {str(c["passage_id"]) for c in C1}
ok(len(new) == 518 and all(str(c["passage_id"]) not in base_pid for c in new), "새 문단 518개, 모두 기존에 없음")
ok(Counter(c.get("role") for c in new) == Counter({"gold2": 518}), "새 문단 role = gold2")
pid2 = {str(c["passage_id"]): c for c in C2}
ok(len(pid2) == len(C2), "passage_id 중복 없음")
gold = {str(d) for q in F for d in q["supporting_facts"]}
ok(all([str(d) for d in q["docs"]] == [str(d) for d in q["supporting_facts"]] and len(q["docs"]) == 2 for q in F), "docs = supporting_facts, 문단 2개")
ok(gold <= set(pid2), f"정답 문단 {len(gold)}개 모두 코퍼스에 있음")
gb = {str(x) for x in GB}
ok(len(gb) == 102 and gb <= base_pid and gb <= gold and gold - gb == {str(c['passage_id']) for c in new}, "gold_in_base 102 = 기존에 있던 정답 문단, 나머지 518 = 새 문단")
ok(all(pid2[p].get("role") == "distractor" for p in gb), "gold_in_base 102개의 role 은 distractor 그대로")
old = {str(d) for f in ("questions_anchored.json", "questions_admin_single.json", "questions_admin_hard.json") for q in J(f) for d in q.get("supporting_facts", [])}
ok(not (gold & old), f"옛 정답 문단 {len(old)}개와 겹침 없음")
norm = lambda s: re.sub(r"\s+", "", str(s))
T = {p: norm(c["text"]) for p, c in pid2.items()}
ok(all(norm(q["bridge"]) not in norm(q["question"]) for q in F), "다리 문자열이 질문에 없음")
ok(all(norm(q["answer"]) not in norm(q["question"]) for q in F), "답 문자열이 질문에 없음")
ok(all(norm(q["bridge"]) in T[str(q["docs"][0])] and norm(q["bridge"]) in T[str(q["docs"][1])] for q in F), "다리가 문단 A·B 모두에 있음")
ok(all(norm(q["answer"]) in T[str(q["docs"][1])] for q in F), "답이 문단 B에 있음")
ok(sum(q["bridge_required"] for q in F) == 19, f"bridge_required {sum(q['bridge_required'] for q in F)} (115.2: 19)")
print(f"  writer: {Counter(q.get('writer') for q in F).most_common(2)}")
print(f"  질문 글자 수 중앙값 {sorted(len(q['question']) for q in F)[len(F)//2]}, 두 정답 문단 모두 상위 5(파일) {sum(q['dense_both_top5'] for q in F)/len(F):.3f}")
