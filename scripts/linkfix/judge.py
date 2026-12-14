"""완전 일치 재검색의 31B 답을 gpt-4o 로 판정하고 문항별 결과 파일을 만든다 (2026-12-14, 사용자 승인 "판정 호출 승인합니다", 공유 문서 137.7).
판정 규칙은 원래와 같다(a12·a22): 같은 (질문, 정답, 답)의 결과 폴더 옛 판정 → 판정 캐시(cache/track_02/p1_judge) → gpt-4o-2024-08-06 지정 호출
(온도 0, 출력 8토큰, src/track_01/common/evaluation._EVAL_PROMPT). 판정 호출은 동시 8.
watch 모드: logs/linkfix_answers.json 에서 답이 끝난 파일을 골라 차례로 판정한다. answers.py 와 같은 파일 목록(+ 덧붙인 이름)이 모두 끝나면 멈춘다.
출력: results/track_02/linkfix_exact/answers/{이름}_{집합}.json — 문항별 id, question, answer, retrieved, prediction, finish_reason, gpt4o, judge_source, contain, r5
      (hard 집합은 모 집합에서 잘라 따로 쓴다: admin2_hard, finlaw_hard, law_hard), logs/linkfix_judge.json (파일별 GPT-Acc·Contain·R@5·새 판정 수)
위키(04:05 추가): 상위 5가 원래 결과 폴더의 저장값과 같은 문항은 그 폴더의 원래 답(prediction)을 쓴다(answers.py 와 같은 규칙, finish_reason 은 "원래 답").
실행: python scripts/linkfix/judge.py watch [덧붙일 이름 ...]"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_01.common.evaluation import _EVAL_PROMPT, contain_acc   # noqa: E402
from src.track_02.common import p1_gen_answers as GA                  # noqa: E402
from src.track_02.common import p1_judge as PJ                        # noqa: E402
from src.track_02.common.datasets import load_dataset                 # noqa: E402

RES = ROOT / "results/track_02"; EX = RES / "linkfix_exact"; OUT = EX / "answers"; OUT.mkdir(parents=True, exist_ok=True)
ALOG = ROOT / "logs/linkfix_answers.json"; LOG = ROOT / "logs/linkfix_judge.json"
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
SHORTS = ["nnp", "noun", "comp", "compsp", "gazcomp", "gazcomp_llm4b", "gazcomp_llm"]
QDS = {"admin2_full": "admin2_full", "admin_single": "admin_single", "finlaw_single": "finlaw_single", "finlaw_full": "finlaw_full",
       "law_single": "law_single", "law_multi": "law_multi", "wiki": "wiki_ko_v2"}
HARD = {"admin2_full": "admin2_hard", "finlaw_full": "finlaw_hard", "law_multi": "law_hard"}
FILES = [(s, st) for st in QDS for s in SHORTS]
for name in sorted(set(sys.argv[2:])):
    st = next(k for k in QDS if name.endswith("_" + k)); FILES.append((name[: -len(st) - 1], st))

# 옛 판정: a12·a22 와 같은 순서(결과 폴더의 predictions.json, 뒤의 것이 이김) + 행정 새 집합의 한 스레드 결과 파일
old = {}
for ds in ("admin_single", "finlaw_single", "finlaw_full", "finlaw_hard", "law_single", "law_multi", "law_multi_hard", "wiki_ko_v2", "admin2_full", "admin2_hard"):
    for pf in sorted(RES.glob(f"*_{ds}/predictions.json")):
        for x in J(pf):
            if "gpt4o" in x:
                g = x["gpt4o"]; old[PJ.key(x["question"], x["answer"], x.get("prediction") or "")] = g if isinstance(g, bool) else str(g) == "True"
for pf in sorted((RES / "admin2_seq1").glob("*.json")):
    d = J(pf)
    if isinstance(d, list):
        for x in d:
            if "gpt4o" in x and "question" in x:
                old.setdefault(PJ.key(x["question"], x["answer"], x.get("prediction") or ""), bool(x["gpt4o"]))
print(f"[judge] 옛 판정 {len(old):,}개", flush=True)
hard_ids = {"admin2_full": {str(q["id"]) for q in load_dataset("admin2_hard")[1]},
            "finlaw_full": {str(q["id"]) for q in load_dataset("finlaw_hard")[1]},
            "law_multi": set(map(str, J(ROOT / "nongraphRAG-ko/data/law_ko/questions_law_hard_ids.json")))}
_qs = {}


def qs(ds):
    if ds not in _qs:
        _qs[ds] = {str(q["id"]): q for q in load_dataset(ds)[1]}
    return _qs[ds]


WIKI_FOLD = {"nnp": "linearrag-org-nnp", "noun": "linearrag-new-noun", "comp": "linearrag-new-comp", "compsp": "linearrag-new-compsp",
             "gazcomp": "linearrag-new-gazcomp", "gazcomp_llm4b": "linearrag-new-gazcomp-llm4bv2", "gazcomp_llm": "linearrag-new-gazcomp-llm",
             "comp-adj": "linearrag-new-comp-pnw0.5-prf0.6sent", "compsp-adj": "linearrag-new-compsp-pnw0.5-prf0.6sent",
             "gazcompsp": "linearrag-new-gazcompsp", "gazcompsp_llm4b": "linearrag-new-gazcompsp_llm4b", "gazcompsp_llm": "linearrag-new-gazcompsp_llm",
             "compsp-piecewt": "linearrag-new-compsp"}   # 12-14 11시 compsp 보완안 ①: 상위 5가 원래 compsp 와 같으면 그 답·판정을 쓴다   # 05:1x 탐색 조건 추가(139.2)


def stored_wiki(s):
    """{문항 id: (원래 상위 5, 원래 답)} — 위키만."""
    f = RES / f"{WIKI_FOLD[s]}_wiki_ko_v2" / "predictions.json"
    return {str(x["id"]): ([str(y) for y in x["retrieved"][:5]], x.get("prediction") or "") for x in J(f)}


def ans(k):
    for c in (GA.CACHE, GA.OLD):
        f = c / f"{k}.json"
        if f.exists():
            return J(f)
    return None


from src.track_01.common.llm_client import OpenAIClient          # noqa: E402
CL = OpenAIClient(model=PJ.MODEL).client


def call(k, x):
    r = CL.chat.completions.create(model=PJ.MODEL, temperature=0.0, max_tokens=8, messages=[{
        "role": "user", "content": _EVAL_PROMPT.format(question=x["question"], ground_truth=x["answer"], prediction=x["prediction"])}])
    out = r.choices[0].message.content or ""
    json.dump({"gpt4o": out.strip().upper().startswith("YES"), "raw": out, "model": r.model}, open(PJ.CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)


report = J(LOG) if LOG.exists() else {}
done = {k for k, v in report.items() if v.get("끝")}
while True:
    areport = J(ALOG) if ALOG.exists() else {}
    ready = [(s, st) for s, st in FILES if f"{s}_{st}" not in done and areport.get(f"{s}_{st}", {}).get("끝")]
    if not ready:
        if all(f"{s}_{st}" in done for s, st in FILES):
            break
        time.sleep(60); continue
    for s, st in ready:
        key = f"{s}_{st}"; t0 = time.time()
        d = J(EX / f"{key}.json"); Q = qs(QDS[st]); rows = []
        sw = stored_wiki(s) if st == "wiki" else {}
        for x in d["items"]:
            q = Q[str(x["id"])]
            if sw and [str(y) for y in x["retrieved"]] == sw[str(x["id"])][0]:
                a = {"prediction": sw[str(x["id"])][1], "finish_reason": "원래 답"}
            else:
                a = ans(GA.key(q["question"], x["retrieved"]))
            assert a is not None, (key, x["id"], "답이 없다")
            rows.append({"id": str(x["id"]), "question": q["question"], "answer": q["answer"], "retrieved": x["retrieved"],
                         "prediction": a["prediction"], "finish_reason": a.get("finish_reason"), "contain": contain_acc(a["prediction"], q["answer"]),
                         "r5": x.get("r5")})
        jj = {}
        for r in rows:
            k = PJ.key(r["question"], r["answer"], r["prediction"])
            if k not in old and not (PJ.CACHE / f"{k}.json").exists():
                jj[k] = r
        err = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            for fut in as_completed([ex.submit(call, k, r) for k, r in jj.items()]):
                try:
                    fut.result()
                except Exception as e:  # noqa: BLE001
                    err += 1; print(f"[judge] {key} ERROR {str(e)[:160]}", flush=True)
        if err:
            print(f"[judge] {key}: 판정 실패 {err}건 — 다음 바퀴에 다시", flush=True); time.sleep(30); continue
        for r in rows:
            k = PJ.key(r["question"], r["answer"], r["prediction"])
            if k in old:
                r["gpt4o"], r["judge_source"] = old[k], "결과 폴더의 옛 판정"
            else:
                c = J(PJ.CACHE / f"{k}.json"); r["gpt4o"], r["judge_source"] = c["gpt4o"], f"판정 캐시({c.get('model')})"
        summ = {}
        for ds2, rr in ((st, rows),) + (((HARD[st], [r for r in rows if r["id"] in hard_ids[st]]),) if st in HARD else ()):
            json.dump(rr, open(OUT / f"{s}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
            n = len(rr)
            summ[ds2] = {"n": n, "GPT-Acc": round(sum(r["gpt4o"] for r in rr) / n, 4), "Contain": round(sum(r["contain"] for r in rr) / n, 4),
                         "R@5": None if rr[0]["r5"] is None else round(sum(r["r5"] for r in rr) / n, 4),
                         "출력한도": sum(r["finish_reason"] == "length" for r in rr)}
            print(f"[judge] {s} {ds2}: GPT-Acc {summ[ds2]['GPT-Acc']:.3f} Contain {summ[ds2]['Contain']:.3f} R@5 {summ[ds2]['R@5']}", flush=True)
        report[key] = {**summ, "새_판정": len(jj), "초": round(time.time() - t0, 1), "끝": True}
        json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        done.add(key)
print("[judge] 끝", flush=True)
