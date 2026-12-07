"""추출 프롬프트 조정 실험(2026-12): results/track_02/p1_answers/ 의 답변을 gpt-4o 로 판정한다.

- 판정 프롬프트는 기존과 같다(evaluation._EVAL_PROMPT, 온도 0, max_tokens 8).
- 모델은 계획서 6절대로 gpt-4o-2024-08-06 을 명시해 호출하고 응답의 model 값을 기록한다.
- 같은 (질문, 정답, 답변)의 기존 판정이 results/track_02/*/predictions.json 에 있으면 그 값을 쓴다
  (같은 답변이 비교 상대와 다른 판정을 받지 않게 한다). 새 판정은 cache/track_02/p1_judge/ 에 둔다.

실행: python -m src.track_02.common.p1_judge --names graphrag-31bp1r3 gazcomp-llm31bp1r3 --workers 16
"""
import argparse, glob, hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.track_01.common.llm_client import OpenAIClient              # noqa: E402
from src.track_01.common.evaluation import _EVAL_PROMPT              # noqa: E402

RES = ROOT / "results" / "track_02"
ANS = RES / "p1_answers"
CACHE = ROOT / "cache" / "track_02" / "p1_judge"
MODEL = "gpt-4o-2024-08-06"


def key(q, a, p):
    return hashlib.sha1(json.dumps([q, a, p], ensure_ascii=False).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True, help="p1_answers 파일 이름의 앞부분(집합 이름 앞까지)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--sets", default="admin_*", help="집합 이름 패턴(기본 admin_*, wiki_ko 재검색분은 wiki_ko*)")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    files = [f for n in a.names for f in sorted(ANS.glob(f"{n}_{a.sets}.json"))]
    old = {}
    # 읽는 순서를 고정한다(2026-12-07): 같은 (질문, 정답, 답)의 옛 판정이 폴더마다 엇갈릴 때 어느 값을 쓰는지가 실행 환경에 따라 달라지지 않게
    for pf in sorted(glob.glob(str(RES / f"*_{a.sets}" / "predictions.json"))):
        for x in json.load(open(pf, encoding="utf-8")):
            if "gpt4o" in x:
                old[key(x["question"], x["answer"], x.get("prediction") or "")] = bool(x["gpt4o"])
    data = {f: json.load(open(f, encoding="utf-8")) for f in files}
    jobs = {}
    for rows in data.values():
        for x in rows:
            k = key(x["question"], x["answer"], x["prediction"])
            if k not in old and not (CACHE / f"{k}.json").exists():
                jobs[k] = x
    n_items = sum(len(r) for r in data.values())
    print(f"[p1judge] 파일 {len(files)}, 항목 {n_items}, 기존 판정 재사용 가능 키 {len(old)}, 새 판정 {len(jobs)}", flush=True)
    if a.dry:
        return
    cl = OpenAIClient(model=MODEL).client

    def judge(k):
        x = jobs[k]
        r = cl.chat.completions.create(model=MODEL, temperature=0.0, max_tokens=8, messages=[{
            "role": "user", "content": _EVAL_PROMPT.format(
                question=x["question"], ground_truth=x["answer"], prediction=x["prediction"])}])
        out = r.choices[0].message.content or ""
        json.dump({"gpt4o": out.strip().upper().startswith("YES"), "raw": out, "model": r.model},
                  open(CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)

    done = err = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for fut in as_completed([ex.submit(judge, k) for k in jobs]):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                err += 1
                print(f"[p1judge] ERROR {str(e)[:200]}", flush=True)
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"[p1judge] {done}/{len(jobs)} (err={err})", flush=True)
    if err:
        print(f"[p1judge] 실패 {err}건: 결과 파일을 갱신하지 않음(다시 실행하면 이어서 진행)", flush=True)
        return
    for f, rows in data.items():
        for x in rows:
            k = key(x["question"], x["answer"], x["prediction"])
            if k in old:
                x["gpt4o"], x["judge_source"] = old[k], "기존 판정 재사용"
            else:
                c = json.load(open(CACHE / f"{k}.json", encoding="utf-8"))
                x["gpt4o"], x["judge_source"], x["judge_model"] = c["gpt4o"], "신규", c["model"]
        json.dump(rows, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        n = len(rows)
        print(f"[p1judge] {f.stem}: n={n} gpt_acc={sum(x['gpt4o'] for x in rows)/n:.3f} "
              f"contain={sum(bool(x['contain']) for x in rows)/n:.3f} 신규 {sum(x['judge_source']=='신규' for x in rows)}", flush=True)
    print("[p1judge] 완료", flush=True)


if __name__ == "__main__":
    main()
