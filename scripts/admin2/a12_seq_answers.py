# [admin2] 한 스레드 검색의 31B 답 생성·gpt-4o 판정과 문항별 결과 파일(2026-12-12, 공유 문서 120.1-2·120.2-1·120.2-2·122절).
"""읽는 것
  main : results/track_02/p1_retrieval_seq1/admin2_{시스템}_{admin2_full|admin2_hard}.json (a10, 11개 시스템 + compsp + 조정)
  h4   : 한 스레드 스윕(a11)의 comp·gazcomp_llm4b 계열(PRF 없음)에서 admin2_full R@5 최고 계수(같으면 낮은 계수)와 기본값 0.05 의 상위 5개
         → admin2_full·admin2_hard(pnw_sweep_admin2_seq1)와 admin_single(pnw_sweep_seq1)
하는 것
  답: p1_gen_answers 와 같은 열쇠(질문, 상위 5)·프롬프트(QA_SYS)·출력 한도 2,000·온도 0·31B. 캐시(cache/track_02/p1_answers, unify_qa)에 없는 것만 만든다.
  판정: p1_judge 와 같은 열쇠(질문, 정답, 답)·프롬프트·gpt-4o-2024-08-06. 결과 폴더의 옛 판정(같은 집합 이름의 *_{집합}/predictions.json)과
        판정 캐시를 먼저 쓰고, 없는 것만 부른다.
  자기 점검(main): 캐시에 없는 답의 수는 '원래(4스레드)와 상위 5가 다른' 고유 (질문, 상위 5) 수 + compsp + 조정(새 시스템) 이하여야 한다.
출력: results/track_02/admin2_seq1/{이름}_{집합}.json (문항별: id, question, answer, retrieved, prediction, finish_reason, gpt4o, judge_source, contain, r5, r5_text)
      r5_text = 정답 문단과 글이 같은 문단을 찾아도 맞힌 것으로 친 R@5(120.0, 주에 쓸 값)
실행: python scripts/admin2/a12_seq_answers.py main|h4 [--dry]
      python scripts/admin2/a12_seq_answers.py files --runs 이름=집합=검색파일 ...   (31B 인스턴스: 환경변수 A2_PORTS, 기본 8000,8001)"""
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_01.common.evaluation import _EVAL_PROMPT, contain_acc            # noqa: E402
from src.track_02.common import p1_gen_answers as GA                           # noqa: E402
from src.track_02.common import p1_judge as PJ                                 # noqa: E402
from src.track_02.common.datasets import load_dataset                          # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["main", "h4", "files"]); ap.add_argument("--dry", action="store_true")
ap.add_argument("--runs", nargs="*", default=[], help="files 모드: 이름=집합=검색파일(items 의 id·retrieved) ...")
ap.add_argument("--sets", nargs="*", default=None, help="files 모드에서 읽을 집합(기본: --runs 의 집합)")
a = ap.parse_args()
RES = ROOT / "results/track_02"; SEQ1 = RES / "p1_retrieval_seq1"; ORIG = RES / "p1_retrieval"
OUT = RES / "admin2_seq1"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "cache/track_02"
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
SYS = ["vanillarag", "graphrag-org-fix", "graphrag-4b-fix", "linearrag-org-nnp", "linearrag-new-noun", "linearrag-new-comp",
       "linearrag-new-compsp", "linearrag-new-comp-pnw0.5-prf0.6sent", "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm4b",
       "linearrag-new-gazcomp-llm", "linearrag-new-compsp-pnw0.5-prf0.6sent"]
NEW_SYS = {"linearrag-new-compsp-pnw0.5-prf0.6sent"}
SWEEP_SER = {"comp": "linearrag-new-comp", "gazcomp_llm4b": "linearrag-new-gazcomp-llm4b"}

sets_needed = ["admin2_full", "admin2_hard"] + (["admin_single"] if a.mode == "h4" else [])
if a.mode == "files":
    sets_needed = a.sets or sorted({r.split("=")[1] for r in a.runs})
texts, qs, twin = {}, {}, {}
for ds in sets_needed:
    P, Q = load_dataset(ds)
    texts[ds] = {str(p["id"]): p["text"] for p in P}; qs[ds] = {str(q["id"]): q for q in Q}
    by_text = {}
    for p in P:
        by_text.setdefault(p["text"], []).append(str(p["id"]))
    twin[ds] = {str(p["id"]): set(by_text[p["text"]]) for p in P}


def r5_text(ds, q, r):
    rs = set(r)
    return int(all(twin[ds][str(g)] & rs for g in q["supporting"]))


# 1) 검색 모으기: runs[(이름, 집합)] = {id: 상위 5}
runs, changed_keys = {}, set()
if a.mode == "main":
    for s in SYS:
        for ds in ("admin2_full", "admin2_hard"):
            m = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in J(SEQ1 / f"admin2_{s}_{ds}.json")["items"]}
            runs[(s, ds)] = m
            of = ORIG / f"admin2_{s}_{ds}.json"
            if of.exists():
                o = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in J(of)["items"]}
                changed_keys |= {GA.key(qs[ds][i]["question"], m[i]) for i in m if m[i] != o[i]}
            else:
                assert s in NEW_SYS, s
                changed_keys |= {GA.key(qs[ds][i]["question"], m[i]) for i in m}
elif a.mode == "files":
    for r in a.runs:
        name, ds, f = r.split("=", 2)
        d = J(ROOT / f)
        items = d["items"] if isinstance(d, dict) else d
        runs[(name, ds)] = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in items}
        assert set(runs[(name, ds)]) == set(qs[ds]), (name, ds, len(runs[(name, ds)]), len(qs[ds]))
else:
    peaks = {}
    for ser, sysname in SWEEP_SER.items():
        full = J(CACHE / f"pnw_sweep_admin2_seq1/{ser}_admin2_full.json")
        qf = qs["admin2_full"]
        r5 = {p: sum(set(map(str, qf[i]["supporting"])) <= set(t) for i, t in full["top5"][p].items()) for p in full["top5"]}
        best = max(r5.values()); peak = min((float(p) for p in r5 if r5[p] == best))
        pk = next(p for p in r5 if float(p) == peak); peaks[ser] = pk
        print(f"[h4] {ser}: admin2_full R@5 최고 계수 {pk} ({best}/312)", flush=True)
        for p in sorted({pk, "0.05"}, key=float):
            for ds, d in (("admin2_full", "pnw_sweep_admin2_seq1"), ("admin2_hard", "pnw_sweep_admin2_seq1"), ("admin_single", "pnw_sweep_seq1")):
                t = J(CACHE / f"{d}/{ser}_{ds}.json")["top5"][p]
                runs[(f"{sysname}-sweepseq1-pnw{p}", ds)] = {str(i): [str(y) for y in v] for i, v in t.items()}
    json.dump(peaks, open(OUT / "h4_peaks.json", "w"), indent=1)


def cached_ans(k):
    for c in (GA.CACHE, GA.OLD):
        f = c / f"{k}.json"
        if f.exists():
            return J(f)
    return None


jobs = {}
for (s, ds), m in runs.items():
    for i, r in m.items():
        k = GA.key(qs[ds][i]["question"], r)
        if cached_ans(k) is None:
            jobs[k] = (ds, qs[ds][i]["question"], r)
print(f"[seq1-ans] {a.mode}: 검색 {len(runs)}개, 새로 만들 답 {len(jobs)}" + (f", 바뀐·새 (질문, 상위 5) {len(changed_keys)}" if a.mode == "main" else ""), flush=True)
if a.mode == "main":
    assert set(jobs) <= changed_keys, "바뀌지 않은 검색에 캐시가 없는 답이 있다: 열쇠·경로가 원래 실행과 다르다"
if a.dry:
    sys.exit(0)
if jobs:
    import itertools                                                  # noqa: E402
    sys.path.insert(0, str(ROOT / "scripts/admin2"))
    import port31                                                     # noqa: E402
    PORTS = port31.ports_from_env()
    CL = port31.clients(PORTS); served = [f"gemma-4-31B-it@{p}" for p in PORTS]
    _rr = itertools.cycle(range(len(CL)))

    def gen(k):
        llm = CL[next(_rr)]
        ds, q, r = jobs[k]
        ctx = "\n".join(texts[ds][x] for x in r)
        out, finish = llm.chat_full([{"role": "system", "content": GA.QA_SYS}, {"role": "user", "content": f"{ctx}\nQuestion: {q}\n Thought: "}],
                                    temperature=0.0, max_tokens=GA.MAX_TOKENS)
        pred = out.split("Answer:")[-1].strip() if "Answer:" in out else out.strip()
        json.dump({"prediction": pred, "finish_reason": finish, "raw": out}, open(GA.CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
    err = 0
    with ThreadPoolExecutor(max_workers=16 * len(CL)) as ex:   # 12-12 사용자 지시: 인스턴스당 동시 16
        for n, fut in enumerate(as_completed([ex.submit(gen, k) for k in jobs])):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                err += 1; print(f"[seq1-ans] ERROR {str(e)[:200]}", flush=True)
            if (n + 1) % 200 == 0:
                print(f"  답 {n + 1}/{len(jobs)}", flush=True)
    assert err == 0, f"답 생성 실패 {err}건"
    print(f"[seq1-ans] 답 {len(jobs)}건 생성 (31B {served})", flush=True)

# 2) 판정
old = {}
for ds in sets_needed:
    for pf in sorted(RES.glob(f"*_{ds}/predictions.json")):
        for x in J(pf):
            if "gpt4o" in x:
                old[PJ.key(x["question"], x["answer"], x.get("prediction") or "")] = bool(x["gpt4o"])   # p1_judge 와 같은 순서·같은 규칙(뒤의 것)
rows = {}
for (s, ds), m in runs.items():
    rows[(s, ds)] = []
    for i, r in m.items():
        q = qs[ds][i]; c = cached_ans(GA.key(q["question"], r))
        rows[(s, ds)].append({"id": i, "question": q["question"], "answer": q["answer"], "retrieved": r, "prediction": c["prediction"],
                              "finish_reason": c.get("finish_reason"), "contain": contain_acc(c["prediction"], q["answer"]),
                              "r5": int(set(map(str, q["supporting"])) <= set(r)), "r5_text": r5_text(ds, q, r)})
jj = {}
for d in rows.values():
    for x in d:
        k = PJ.key(x["question"], x["answer"], x["prediction"])
        if k not in old and not (PJ.CACHE / f"{k}.json").exists():
            jj[k] = x
print(f"[seq1-judge] 새 판정 {len(jj)}", flush=True)
if jj:
    from src.track_01.common.llm_client import OpenAIClient          # noqa: E402
    cl = OpenAIClient(model=PJ.MODEL).client

    def judge(k):
        x = jj[k]
        r = cl.chat.completions.create(model=PJ.MODEL, temperature=0.0, max_tokens=8, messages=[{
            "role": "user", "content": _EVAL_PROMPT.format(question=x["question"], ground_truth=x["answer"], prediction=x["prediction"])}])
        out = r.choices[0].message.content or ""
        json.dump({"gpt4o": out.strip().upper().startswith("YES"), "raw": out, "model": r.model},
                  open(PJ.CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
    err = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(judge, k) for k in jj]):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                err += 1; print(f"[seq1-judge] ERROR {str(e)[:200]}", flush=True)
    assert err == 0, f"판정 실패 {err}건"
for (s, ds), d in rows.items():
    for x in d:
        k = PJ.key(x["question"], x["answer"], x["prediction"])
        if k in old:
            x["gpt4o"], x["judge_source"] = old[k], "결과 폴더의 옛 판정"
        else:
            c = J(PJ.CACHE / f"{k}.json"); x["gpt4o"], x["judge_source"] = c["gpt4o"], f"판정 캐시({c.get('model')})"
    f = OUT / f"{s}_{ds}.json"
    json.dump(d, open(f, "w", encoding="utf-8"), ensure_ascii=False)
    n = len(d)
    print(f"[seq1] {s} {ds}: GPT-Acc {sum(x['gpt4o'] for x in d) / n:.3f} R@5 {sum(x['r5'] for x in d) / n:.3f} "
          f"R@5(글) {sum(x['r5_text'] for x in d) / n:.3f} Contain {sum(x['contain'] for x in d) / n:.3f} 출력 한도 {sum(x['finish_reason'] == 'length' for x in d)}", flush=True)
print(f"[seq1] {a.mode} 끝: 새 답 {len(jobs)}, 새 판정 {len(jj)}", flush=True)
