"""법률 단일 도약 집합(법률 single) 질 점검과 선택 (2026-12-08, 공유 문서 70·71절). 기준은 71.2 그대로(점검 전에 고정).
점검: Claude Haiku 5.5, 후보 966문항 × 두 조건(문서 없이 / 정답 문서). 답 형식은 "최종 답만"(scripts/law/l0_questions_haiku.CHECK_SYS 와 같은 문구).
채점: Haiku 5.5 가 evaluation._EVAL_PROMPT 로 YES/NO. 정답 = answer + 해설(commentary).
산출: data/law_ko/questions_law_single.json(선택), data/law_ko/single_checked.json(후보 전부와 점검 결과),
      cache/track_02/law_single_haiku/{qa_id}_{조건}.json, {qa_id}_{조건}_judge.json
실행: python scripts/law/l0_single_haiku.py [--workers 8]"""
import argparse, json, random, re, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_01.common.evaluation import _EVAL_PROMPT, contain_acc     # noqa: E402
MODEL = "claude-haiku-5-5"
D = ROOT / "data/law_ko"; C = ROOT / "cache/track_02/law_single_haiku"
CHECK_SYS = "주어진 지문들과 질문을 읽고, 최종 답만 간결하게 한 줄로 적으세요. 지문이 없으면 알고 있는 지식으로 답하세요."
N_SELECT = 300
pool = json.load(open(D / "single_pool.json", encoding="utf-8"))
text = {str(c["passage_id"]): c["text"] for c in json.load(open(D / "chunks_law.json", encoding="utf-8"))}
CL = None


def call(system, user, max_tokens):
    global CL
    if CL is None:
        import anthropic
        key = next(l.split("=", 1)[1].strip().strip("\"'") for l in open(ROOT / ".env", encoding="utf-8") if l.startswith("ANTHROPIC_KEY="))
        CL = anthropic.Anthropic(api_key=key, max_retries=6, timeout=600.0)
    t0 = time.time()
    r = CL.messages.create(model=MODEL, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}], thinking={"type": "disabled"})
    return "".join(b.text for b in r.content if b.type == "text"), {"model": r.model, "stop_reason": r.stop_reason, "input_tokens": r.usage.input_tokens,
                                                                      "output_tokens": r.usage.output_tokens, "seconds": round(time.time() - t0, 2)}


def gold(p):
    return (p["answer"] or "").strip() + ("\n(해설) " + p["commentary"].strip() if p.get("commentary") else "")


def work(job):
    p, cond = job
    f = C / f"{p['qa_id']}_{cond}.json"; fj = C / f"{p['qa_id']}_{cond}_judge.json"
    try:
        if not f.exists():
            ctx = text[p["doc"]] if cond == "doc" else ""
            t, info = call(CHECK_SYS, f"{ctx}\n\n질문: {p['question']}", 512)
            json.dump({"qa_id": p["qa_id"], "cond": cond, "prediction": t.strip(), **info}, open(f, "w", encoding="utf-8"), ensure_ascii=False)
        r = json.load(open(f, encoding="utf-8"))
        if not fj.exists() and r["stop_reason"] != "refusal":
            t, info = call("판정자입니다. 지시대로 YES 또는 NO로만 답합니다.", _EVAL_PROMPT.format(question=p["question"], ground_truth=gold(p), prediction=r["prediction"]), 8)
            json.dump({"qa_id": p["qa_id"], "cond": cond, "raw": t.strip(), "yes": "YES" in t.upper(), **info}, open(fj, "w", encoding="utf-8"), ensure_ascii=False)
        return True
    except Exception as e:   # noqa: BLE001
        print(f"[single] 오류 {p['qa_id']} {cond}: {type(e).__name__}: {str(e)[:150]}", flush=True); return False


def result(p, cond):
    fj = C / f"{p['qa_id']}_{cond}_judge.json"
    return json.load(open(fj, encoding="utf-8"))["yes"] if fj.exists() else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.limit:
        pool = pool[:a.limit]
    C.mkdir(parents=True, exist_ok=True)
    jobs = [(p, c) for p in pool for c in ("none", "doc")]
    done = err = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for ok in ex.map(work, jobs):
            done += 1; err += not ok
            if done % 300 == 0 or done == len(jobs):
                print(f"[single] {done}/{len(jobs)} (오류 {err})", flush=True)
    # 71.2 의 선택
    rows = []
    for p in pool:
        rn, rd = result(p, "none"), result(p, "doc")
        rows.append({**p, "check": {"none": rn, "doc": rd}, "check_pass": rd is True and rn is False})
    json.dump(rows, open(D / "single_checked.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    by = defaultdict(list)
    for r in rows:
        by[r["doc"]].append(r)
    docs = sorted(by); random.Random(42).shuffle(docs)
    sel = []
    for d in docs:
        qs = by[d][:]; rng = random.Random(f"42-{d}")
        fact = [q for q in qs if q["answer_type"] != "예·아니오형"]; yn = [q for q in qs if q["answer_type"] == "예·아니오형"]
        rng.shuffle(fact); rng.shuffle(yn)
        pick = next((q for q in fact + yn if q["check_pass"]), None)
        if pick:
            sel.append(pick)
        if len(sel) == N_SELECT:
            break
    out = [{"id": f"lsg_{q['qa_id']}", "question": q["question"], "answer": q["answer"], "commentary": q["commentary"], "docs": [q["doc"]],
            "supporting_facts": [q["doc"]], "answer_type": q["answer_type"], "qa_id": q["qa_id"], "case_no": q["case_no"], "question_type": "single-hop",
            "source": "aihub71723_QA", "check": q["check"]} for q in sel]
    json.dump(out, open(D / "questions_law_single.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = len(rows); k = lambda rs, c: sum(r["check"][c] is True for r in rs)   # noqa: E731
    ref = sum(r["check"][c] is None for r in rows for c in ("none", "doc"))
    print(f"[single] 후보 {n}: 문서 없이 맞음 {k(rows, 'none')} ({k(rows, 'none') / n:.3f}), 정답 문서를 주고 맞음 {k(rows, 'doc')} ({k(rows, 'doc') / n:.3f}), 판정 없음(거절 등) {ref}")
    for t in ("그 밖(사실·설명형)", "예·아니오형"):
        rs = [r for r in rows if r["answer_type"] == t]
        if not rs:
            continue
        print(f"[single]   {t} {len(rs)}: 문서 없이 맞음 {k(rs, 'none') / len(rs):.3f}, 정답 문서를 주고 맞음 {k(rs, 'doc') / len(rs):.3f}, 통과 {sum(r['check_pass'] for r in rs)}")
    print(f"[single] 통과 {sum(r['check_pass'] for r in rows)}문항, 통과 문항이 있는 정답 문서 {len({r['doc'] for r in rows if r['check_pass']})}건 → 선택 {len(out)} "
          f"(사실·설명형 {sum(q['answer_type'] != '예·아니오형' for q in out)}, 예·아니오형 {sum(q['answer_type'] == '예·아니오형' for q in out)})")
    us = [json.load(open(f, encoding="utf-8")) for f in C.glob("*.json")]
    i, o = sum(u["input_tokens"] for u in us), sum(u["output_tokens"] for u in us)
    print(f"[usage] 호출 {len(us):,}, 입력 {i:,} · 출력 {o:,}, 어림 ${i / 1e6 * 0.1 + o / 1e6 * 0.5:.2f}, 거절 {sum(u['stop_reason'] == 'refusal' for u in us)}")
