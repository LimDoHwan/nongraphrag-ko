# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""법률 다중 도약 질문 2판 (2026-12-08, 원고 쪽이 사용자 지시 "니가 직접 해줘"로 실행).

1판(scripts/law/l0_questions_haiku.py, 424문항)의 결함(공유 문서 77절): 질문 뒷부분에 판례 B에만 있는 말이 들어 있어
뒷부분만으로 밀집 검색이 B를 78% 찾는다. 2판 규칙(시스템을 돌리기 전에 고정, 공유 문서에 기록):
  - 씨앗: data/law_ko/seeds.json 그대로(2,922개, 같은 순서).
  - 작성·점검 모델: OpenAI gpt-4o-2024-08-06(Claude API가 막혀 사용자 결정). 판정자와 같은 모델이라는 점은 한계로 적는다.
  - 1판 규칙(synthesize_law.check) 전부 + 아래 2판 규칙(check_v2):
      (a) 질문의 명사(Kiwi NNG·NNP, 2자 이상) 가운데 판례 B 코퍼스 본문에 있고 판례 A 코퍼스 본문에 없는 말이 0개(GENERIC 제외).
      (b) 질문 100자 이하, 물음표 1개, 두 질문을 이은 꼴(…이며/…이고 … ?, 그리고, 또한) 없음.
  - 점검(gpt-4o, 1판과 같은 CHECK_SYS, 정답 문자열 포함으로 채점): 문서 없이 / A만 / B만 / A와 B.
    더해서 형식 점검 FORM: "질문이 하나의 물음이고 정답이 그 물음의 답으로 알맞은가" YES/NO.
  - 선택: 규칙 통과 + FORM YES + (A와 B 맞음) + (문서 없이 틀림) + (A만 틀림), 씨앗 순서. 상한 없음(통과 전부).
    1순위 씨앗을 먼저 쓰고, 통과가 500에 못 미치면 2순위를 이어서 쓴다(1판과 같은 규칙).
  - "B만"과 밀집 검색 진단(질문 뒷부분만으로 B 찾음)은 보고만 하고 거르지 않는다.
산출: data/law_ko/questions_law_v2_cand.json, questions_law_v2.json / cache/track_02/synth_law_v2_gpt4o/, law_qcheck_v2_gpt4o/
실행: python q_v2.py write|check|select|usage|all [--tier 1|2] [--limit N] [--workers 8]
"""
import argparse, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path('.'); sys.path.insert(0, str(ROOT))
from src.track_02.data.synthesize_law import parse_json, check, nz          # noqa: E402
from src.track_01.common.evaluation import contain_acc                      # noqa: E402

MODEL = "gpt-4o-2024-08-06"
D = ROOT / "data/law_ko"; C1 = ROOT / "cache/track_02/synth_law_v2_gpt4o"; C2 = ROOT / "cache/track_02/law_qcheck_v2_gpt4o"
COND = ("none", "a", "b", "ab")
CHECK_SYS = "주어진 지문들과 질문을 읽고, 최종 답만 간결하게 한 줄로 적으세요. 지문이 없으면 알고 있는 지식으로 답하세요."
GENERIC = set("""판결 선례 판례 참조 경우 무엇 어떤 여부 사안 이유 판단 취지 관계 기준 요건 시점 주체 권리 의무 금액 기간 범위 대상 방법 절차 종류
내용 효력 성질 사유 근거 조건 결론 의미 해당 인정 법리 문제 사항 성립 행위 결과 정도 법원 당사자 청구 사람 누구 언제 어디 얼마 계약 소송""".split())

SYSTEM = ("당신은 한국어 multi-hop QA 작성자입니다. 판례 A와, A가 선례로 참조한 판례 B를 보고, "
          "판례 A를 거쳐야만 판례 B를 찾을 수 있고 판례 B를 읽어야만 답할 수 있는 2-hop 질문을 만듭니다. JSON만 답합니다.")
PROMPT = """[판례 A]  (판례 B를 선례로 참조한 판결)
{ca}

[판례 B]  (판례 A가 참조한 선례)
{cb}

작업:
1. **판례 A** 에서 판례 A의 사안을 특정하는 구체적 표현 anchor 하나를 고른다(판례 A 본문에 글자 그대로 있는 4자 이상의 구절, 판례 B에는 나오지 않는 것).
2. **판례 B** 에서 답이 될 짧은 사실형 표현 C 하나를 고른다.
   - 판례 B 본문에 글자 그대로 있는 2~30자의 명사구(기간, 금액, 비율, 대상, 주체, 절차·제도·권리의 이름, 법률 용어 등).
   - 판례 A 본문에는 나오지 않는 것. 예/아니오, 긍정/부정, 인정/부정처럼 둘 중 하나를 고르는 답은 안 된다.
3. 2-hop 질문을 쓴다. 다음을 모두 지킨다.
   - 질문은 anchor를 글자 그대로 포함하고 "이 판결이 따른 선례" 또는 "이 판결이 참조한 선례"를 거쳐 C를 묻는다.
   - **판례 B에만 나오는 낱말을 하나도 쓰지 않는다.** 질문의 낱말은 판례 A에 나오는 말과, 무엇을 묻는지 나타내는 일반어
     (권리, 의무, 요건, 기준, 시점, 기간, 금액, 범위, 주체, 대상, 절차, 종류, 효력, 근거 등)만 쓴다.
     판례 B의 사안이나 판시 내용을 질문에 옮겨 적지 않는다. 질문만 보고는 판례 B를 바로 떠올릴 수 없어야 한다.
   - 사건번호, 선고일, 법원 이름, 답 C를 넣지 않는다.
   - 물음은 하나만, 100자 이내의 한 문장. 답은 정확히 C이고, 질문이 묻는 것과 C의 모양이 맞아야 한다(예: "누구"면 주체, "언제"면 시점).
4. 판례 B가 판례 A의 쟁점과 실제로 이어지고 위 조건을 모두 지킬 수 있을 때만 valid=true. 그렇지 않으면 valid=false.

JSON만 출력:
{{"valid": true/false, "anchor": "...", "question": "...", "answer": "C", "reason": "..."}}"""
FORM_SYS = "질문과 정답을 보고 형식만 판정합니다. YES 또는 NO 한 낱말로만 답합니다."
FORM = """질문: {q}
정답: {a}

다음 두 가지를 모두 만족하면 YES, 아니면 NO.
1. 질문이 물음 하나로 된 자연스러운 한국어 문장이다(두 가지를 함께 묻지 않는다).
2. 정답이 그 물음에 대한 답으로 알맞은 모양이다(묻는 것의 종류와 정답의 종류가 맞는다)."""

cases = {x["id"]: x for x in json.load(open(D / "cases_eligible.json", encoding="utf-8"))}
seeds = json.load(open(D / "seeds.json", encoding="utf-8"))
_kiwi = None
def nouns(t):
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    return {x.form for x in _kiwi.tokenize(t) if x.tag in ("NNG", "NNP") and len(x.form) >= 2}

def check_v2(o, A, B):
    q = str(o.get("question") or "").strip()
    if len(q) > 100: return "2판: 질문 100자 초과"
    if q.count("?") != 1: return "2판: 물음표가 1개가 아님"
    if re.search(r"(이며|이고)[^?]*(무엇|누구|어떤|언제|얼마)", q) or "그리고" in q or "또한" in q: return "2판: 두 질문을 이은 꼴"
    bad = (nouns(q) & nouns(B["text_cited"])) - nouns(A["text_cited"]) - GENERIC
    if bad: return "2판: 판례 B에만 있는 낱말"
    return None

CL = None
def call(system, user, max_tokens):
    global CL
    if CL is None:
        from src.track_01.common.llm_client import OpenAIClient
        CL = OpenAIClient(model=MODEL).client
    t0 = time.time()
    r = CL.chat.completions.create(model=MODEL, temperature=0.0, max_tokens=max_tokens,
                                   messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    u = r.usage
    return r.choices[0].message.content or "", {"model": r.model, "finish": r.choices[0].finish_reason,
                                                "input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens, "seconds": round(time.time() - t0, 2)}

def pool(fn, items, workers, label):
    done = err = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for ok in ex.map(fn, items):
            done += 1; err += (ok is False)
            if done % 200 == 0 or done == len(items): print(f"[{label}] {done}/{len(items)} (오류 {err})", flush=True)

def pick(tier, limit):
    s = [x for x in seeds if tier == 0 or x["tier"] == tier]
    return s[:limit] if limit else s

def write(sel, workers):
    C1.mkdir(parents=True, exist_ok=True)
    def one(s):
        f = C1 / f"{s['seed_no']}.json"
        if f.exists(): return True
        try:
            text, info = call(SYSTEM, PROMPT.format(ca=cases[s["a"]]["text_plain"], cb=cases[s["b"]]["text_plain"]), 600)
        except Exception as e:  # noqa: BLE001
            print(f"[write] 오류 {s['seed_no']}: {type(e).__name__}: {str(e)[:160]}", flush=True); return False
        json.dump({"seed_no": s["seed_no"], "raw": text, **info}, open(f, "w", encoding="utf-8"), ensure_ascii=False); return True
    todo = [s for s in sel if not (C1 / f"{s['seed_no']}.json").exists()]
    print(f"[write] 씨앗 {len(sel)}, 새로 작성 {len(todo)}", flush=True); pool(one, todo, workers, "write")

def candidates(sel):
    out, why, seen = [], {}, set()
    for s in sel:
        f = C1 / f"{s['seed_no']}.json"
        if not f.exists(): why["작성 안 됨"] = why.get("작성 안 됨", 0) + 1; continue
        o = parse_json(json.load(open(f, encoding="utf-8"))["raw"]); A, B = cases[s["a"]], cases[s["b"]]
        r = check(o, A["text_plain"], B["text_plain"], A["text_cited"], B["text_cited"]) or check_v2(o, A, B)
        if r is None and nz(o["question"]) in seen: r = "질문 중복"
        if r is not None: why[r] = why.get(r, 0) + 1; continue
        seen.add(nz(o["question"]))
        out.append({"id": f"law2_{s['seed_no']}", "hops": 2, "anchor": o["anchor"].strip(), "docs": [s["a"], s["b"]], "supporting_facts": [s["a"], s["b"]],
                    "question": o["question"].strip(), "answer": o["answer"].strip(), "question_type": "multi-hop", "source": "law_citation_v2",
                    "seed_no": s["seed_no"], "seed_tier": s["tier"], "writer": MODEL})
    return out, why

def ctx(q, c):
    A, B = cases[q["docs"][0]]["text_cited"], cases[q["docs"][1]]["text_cited"]
    return {"none": "", "a": A, "b": B, "ab": A + "\n" + B}[c]

def check_all(sel, workers):
    C2.mkdir(parents=True, exist_ok=True); cand, _ = candidates(sel)
    jobs = [(q, c) for q in cand for c in COND + ("form",) if not (C2 / f"{q['id']}_{c}.json").exists()]
    def one(job):
        q, c = job
        try:
            if c == "form": text, info = call(FORM_SYS, FORM.format(q=q["question"], a=q["answer"]), 4)
            else: text, info = call(CHECK_SYS, f"{ctx(q, c)}\n\n질문: {q['question']}", 300)
        except Exception as e:  # noqa: BLE001
            print(f"[check] 오류 {q['id']} {c}: {type(e).__name__}: {str(e)[:160]}", flush=True); return False
        json.dump({"id": q["id"], "cond": c, "raw": text, "prediction": text.strip(), **info}, open(C2 / f"{q['id']}_{c}.json", "w", encoding="utf-8"), ensure_ascii=False); return True
    print(f"[check] 후보 {len(cand)}, 새 호출 {len(jobs)}", flush=True); pool(one, jobs, workers, "check")

def select(sel):
    cand, why = candidates(sel); rows = []
    for q in cand:
        res = {}
        for c in COND:
            f = C2 / f"{q['id']}_{c}.json"; r = json.load(open(f, encoding="utf-8")) if f.exists() else None
            res[c] = None if r is None else bool(contain_acc(r["prediction"], q["answer"]))
        f = C2 / f"{q['id']}_form.json"; fr = json.load(open(f, encoding="utf-8")) if f.exists() else None
        form = None if fr is None else fr["prediction"].strip().upper().startswith("YES")
        rows.append({**q, "check_contain": res, "check_form": form,
                     "check_pass": form is True and res["ab"] is True and res["none"] is False and res["a"] is False})
    json.dump(rows, open(D / "questions_law_v2_cand.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [r for r in rows if r["check_pass"]]
    json.dump(ok, open(D / "questions_law_v2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    written = sum((C1 / f"{s['seed_no']}.json").exists() for s in sel)
    print(f"[select] 씨앗 {len(sel)}, 작성 {written}, 규칙 통과 {len(rows)}, 형식 YES {sum(r['check_form'] is True for r in rows)}, 최종 통과 {len(ok)} "
          f"(1순위 {sum(q['seed_tier'] == 1 for q in ok)}, 2순위 {sum(q['seed_tier'] == 2 for q in ok)})", flush=True)
    print("[select] 규칙 탈락 사유: " + ", ".join(f"{k} {v}" for k, v in sorted(why.items(), key=lambda x: -x[1])), flush=True)
    for name, rs in (("규칙 통과", rows), ("최종 통과", ok)):
        n = len(rs) or 1
        print(f"[select] {name} {len(rs)}: " + ", ".join(f"{k} {sum(r['check_contain'][c] is True for r in rs) / n:.3f}" for k, c in
              (("문서 없이", "none"), ("A만", "a"), ("B만", "b"), ("A와 B", "ab"))), flush=True)

def usage():
    for name, d in (("작성", C1), ("점검", C2)):
        rs = [json.load(open(f, encoding="utf-8")) for f in d.glob("*.json")] if d.exists() else []
        if rs:
            i, o = sum(r["input_tokens"] for r in rs), sum(r["output_tokens"] for r in rs)
            print(f"[usage] {name}: 호출 {len(rs):,}, 입력 {i:,} · 출력 {o:,}토큰, 어림 비용 ${i / 1e6 * 2.5 + o / 1e6 * 10:.2f}(gpt-4o 정가 가정), 모델 {sorted({r['model'] for r in rs})}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["write", "check", "select", "usage", "all"])
    ap.add_argument("--tier", type=int, default=1); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); sel = pick(a.tier, a.limit)
    if a.step in ("write", "all"): write(sel, a.workers)
    if a.step in ("check", "all"): check_all(sel, a.workers)
    if a.step in ("select", "all"): select(sel)
    usage()
