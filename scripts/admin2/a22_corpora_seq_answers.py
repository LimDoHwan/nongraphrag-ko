# [120.1-5] 다른 코퍼스 한 스레드 점검: 검색이 바뀐 문항의 31B 답·gpt-4o 판정과 시스템별 변화(2026-12-12, 공유 문서 120.1-5·122.3-6).
"""입력: results/track_02/seq1_check/{코퍼스}_{시스템}.json (a16). 저장값은 원래 결과 폴더(results/track_02/{폴더}_{집합}/predictions.json).
바뀐 문항(상위 5가 순서까지 다른 문항)만 그 시스템의 원래 답 조건(31B, QA_SYS, 출력 한도 2,000, 온도 0; 여덟 시스템 모두 원래 2,000)으로 답을 만들고,
p1_judge 와 같은 규칙(같은 (질문, 정답, 답)의 결과 폴더 판정 → 판정 캐시 → gpt-4o-2024-08-06 지정 호출)으로 판정한다.
wiki_ko 의 답은 원래처럼 번호 없는 본문(wiki_ko)을 지문으로 쓴다(검색은 wiki_ko_v2).
집합: wiki → wiki_ko_v2, admin_single, finlaw_single, finlaw_full(+ finlaw_hard 잘라 씀), law_single, law_multi(+ law_multi_hard 260 잘라 씀).
출력: results/track_02/seq1_check/answers/{시스템}_{집합}.json (문항마다 id, retrieved_stored, retrieved_seq, gpt4o_stored, gpt4o_seq, r5_stored, r5_seq, contain_stored, contain_seq)
      logs/a22_corpora_seq_answers.md (시스템·집합별 바뀐 문항 수와 GPT-Acc·R@5 변화)
실행: python scripts/admin2/a22_corpora_seq_answers.py [--dry]   (31B 인스턴스: 환경변수 A2_PORTS)"""
import argparse, itertools, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/admin2"))
from src.track_01.common.evaluation import _EVAL_PROMPT, contain_acc            # noqa: E402
from src.track_02.common import p1_gen_answers as GA                           # noqa: E402
from src.track_02.common import p1_judge as PJ                                 # noqa: E402
from src.track_02.common.datasets import load_dataset                          # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
RES = ROOT / "results/track_02"; CHK = RES / "seq1_check"; OUT = CHK / "answers"; OUT.mkdir(parents=True, exist_ok=True)
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
SYS = ["linearrag-org-nnp", "linearrag-new-noun", "linearrag-new-comp", "linearrag-new-comp-pnw0.5-prf0.6sent", "linearrag-new-gazcomp",
       "linearrag-new-gazcomp-llm4b", "linearrag-new-gazcomp-llm", "linearrag-new-compsp"]
# 코퍼스 → [(집합, 질문 데이터셋, 지문 데이터셋, 결과 폴더 이름 함수, 자른 집합이면 (모 집합))]
WF = {"linearrag-new-gazcomp-llm4b": "linearrag-new-gazcomp-llm4bv2"}
CORP = {"wiki": [("wiki_ko_v2", "wiki_ko_v2", "wiki_ko", lambda s: f"{WF.get(s, s)}_wiki_ko_v2", None)],
        "admin_single": [("admin_single", "admin_single", "admin_single", lambda s: f"{s}_admin_single", None)],
        "finlaw_single": [("finlaw_single", "finlaw_single", "finlaw_single", lambda s: f"{s}_finlaw_single", None)],
        "finlaw_full": [("finlaw_full", "finlaw_full", "finlaw_full", lambda s: f"{s}_finlaw_full", None),
                        ("finlaw_hard", "finlaw_hard", "finlaw_full", lambda s: f"{s}_finlaw_hard", "finlaw_full")],
        "law_single": [("law_single", "law_single", "law_full", lambda s: f"{s}_law_single", None)],
        "law_multi": [("law_multi", "law_multi", "law_full", lambda s: f"{s}_law_multi", None),
                      ("law_multi_hard", "law_multi_hard", "law_full", lambda s: f"{s}_law_multi_hard", "law_multi")]}
texts, qs = {}, {}
work = []    # (코퍼스, 시스템, 집합, 지문 데이터셋, 폴더, seq 파일)
for c, sets in CORP.items():
    for s in SYS:
        f = CHK / f"{c}_{s}.json"
        if not f.exists():
            continue
        for st, qds, tds, fold, parent in sets:
            work.append((c, s, st, qds, tds, fold(s), f))
            if qds not in qs:
                qs[qds] = {str(q["id"]): q for q in load_dataset(qds)[1]}
            if tds not in texts:
                texts[tds] = {str(p["id"]): p["text"] for p in load_dataset(tds)[0]}
print(f"[seq1-corp] 점검 파일이 있는 (코퍼스, 시스템, 집합) {len(work)}", flush=True)


def cached_ans(k):
    for cdir in (GA.CACHE, GA.OLD):
        f = cdir / f"{k}.json"
        if f.exists():
            return J(f)
    return None


rows, jobs = {}, {}
for c, s, st, qds, tds, fold, f in work:
    seq = {str(x["id"]): x for x in J(f)["items"]}
    stored = {str(x["id"]): x for x in J(RES / fold / "predictions.json")}
    assert set(stored) <= set(seq), (c, s, st, len(set(stored) - set(seq)))
    out = []
    for i, x in stored.items():
        q = qs[qds][i]; sq = seq[i]
        assert [str(y) for y in x["retrieved"][:5]] == sq["stored"], (c, s, st, i, "저장값이 점검 파일과 다르다")
        r = {"id": i, "question": q["question"], "answer": q["answer"], "retrieved_stored": sq["stored"], "retrieved_seq": sq["retrieved"],
             "changed": sq["retrieved"] != sq["stored"], "gpt4o_stored": bool(x["gpt4o"] if isinstance(x["gpt4o"], bool) else str(x["gpt4o"]) == "True"),
             "prediction_stored": x.get("prediction") or "", "contain_stored": bool(x.get("contain")),
             "r5_stored": int(set(map(str, q["supporting"])) <= set(sq["stored"])), "r5_seq": int(set(map(str, q["supporting"])) <= set(sq["retrieved"]))}
        if r["changed"]:
            k = GA.key(q["question"], sq["retrieved"])
            r["ans_key"] = k
            if cached_ans(k) is None:
                jobs[k] = (tds, q["question"], sq["retrieved"])
        out.append(r)
    rows[(c, s, st)] = out
nch = sum(r["changed"] for v in rows.values() for r in v)
print(f"[seq1-corp] 바뀐 (문항, 시스템, 집합) {nch}, 새로 만들 답 {len(jobs)}", flush=True)
if a.dry:
    sys.exit(0)
if jobs:
    import port31                                                     # noqa: E402
    CL = port31.clients(port31.ports_from_env()); _rr = itertools.cycle(range(len(CL)))

    def gen(k):
        llm = CL[next(_rr)]; tds, q, r = jobs[k]
        ctx = "\n".join(texts[tds][x] for x in r)
        o, finish = llm.chat_full([{"role": "system", "content": GA.QA_SYS}, {"role": "user", "content": f"{ctx}\nQuestion: {q}\n Thought: "}],
                                  temperature=0.0, max_tokens=GA.MAX_TOKENS)
        pred = o.split("Answer:")[-1].strip() if "Answer:" in o else o.strip()
        json.dump({"prediction": pred, "finish_reason": finish, "raw": o}, open(GA.CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
    err = 0
    with ThreadPoolExecutor(max_workers=16 * len(CL)) as ex:   # 12-12 사용자 지시: 인스턴스당 동시 16
        for n, fut in enumerate(as_completed([ex.submit(gen, k) for k in jobs])):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                err += 1; print(f"[seq1-corp] ERROR {str(e)[:200]}", flush=True)
            if (n + 1) % 200 == 0:
                print(f"  답 {n + 1}/{len(jobs)}", flush=True)
    assert err == 0, f"답 생성 실패 {err}건"
old = {}
for st in sorted({w[2] for w in work}):
    for pf in sorted(RES.glob(f"*_{st}/predictions.json")):
        for x in J(pf):
            if "gpt4o" in x:
                g = x["gpt4o"]; old[PJ.key(x["question"], x["answer"], x.get("prediction") or "")] = g if isinstance(g, bool) else str(g) == "True"
jj = {}
for v in rows.values():
    for r in v:
        if r["changed"]:
            c_ = cached_ans(r["ans_key"]); r["prediction_seq"] = c_["prediction"]; r["finish_seq"] = c_.get("finish_reason")
            k = PJ.key(r["question"], r["answer"], r["prediction_seq"])
            if k not in old and not (PJ.CACHE / f"{k}.json").exists():
                jj[k] = r
print(f"[seq1-corp] 새 판정 {len(jj)}", flush=True)
if jj:
    from src.track_01.common.llm_client import OpenAIClient          # noqa: E402
    cl = OpenAIClient(model=PJ.MODEL).client

    def judge(k):
        x = jj[k]
        rr = cl.chat.completions.create(model=PJ.MODEL, temperature=0.0, max_tokens=8, messages=[{
            "role": "user", "content": _EVAL_PROMPT.format(question=x["question"], ground_truth=x["answer"], prediction=x["prediction_seq"])}])
        o = rr.choices[0].message.content or ""
        json.dump({"gpt4o": o.strip().upper().startswith("YES"), "raw": o, "model": rr.model}, open(PJ.CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
    err = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(judge, k) for k in jj]):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                err += 1; print(f"[seq1-corp] ERROR {str(e)[:200]}", flush=True)
    assert err == 0, f"판정 실패 {err}건"
L = ["# 다른 코퍼스 한 스레드 점검: 저장값 대 한 스레드 재계산 (scripts/admin2/a22_corpora_seq_answers.py)\n",
     "| 코퍼스 | 집합 | 시스템 | n | 상위 5 다름(순서까지) | 상위 5 집합 다름 | R@5 저장 → 한 스레드 | GPT-Acc 저장 → 한 스레드 | 새 답 출력 한도 도달 |",
     "|:--|:--|:--|--:|--:|--:|:--|:--|--:|"]
for (c, s, st), v in rows.items():
    for r in v:
        if r["changed"]:
            k = PJ.key(r["question"], r["answer"], r["prediction_seq"])
            r["gpt4o_seq"] = old[k] if k in old else J(PJ.CACHE / f"{k}.json")["gpt4o"]
            r["contain_seq"] = bool(contain_acc(r["prediction_seq"], r["answer"]))
        else:
            r["gpt4o_seq"], r["contain_seq"], r["prediction_seq"] = r["gpt4o_stored"], r["contain_stored"], r["prediction_stored"]
    json.dump(v, open(OUT / f"{s}_{st}.json", "w", encoding="utf-8"), ensure_ascii=False)
    n = len(v); ch = [r for r in v if r["changed"]]
    L.append(f"| {c} | {st} | {s} | {n} | {len(ch)} | {sum(set(r['retrieved_seq']) != set(r['retrieved_stored']) for r in v)} | "
             f"{sum(r['r5_stored'] for r in v) / n:.3f} → {sum(r['r5_seq'] for r in v) / n:.3f} | "
             f"{sum(r['gpt4o_stored'] for r in v) / n:.3f} → {sum(r['gpt4o_seq'] for r in v) / n:.3f} | {sum(r.get('finish_seq') == 'length' for r in ch)} |")
L.append(f"\n새 31B 답 {len(jobs)}건, 새 gpt-4o 판정 {len(jj)}건.")
(ROOT / "logs/a22_corpora_seq_answers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L), flush=True)
