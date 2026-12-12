# [admin2] 실행 민감도: 한 스레드 검색으로 바뀐 문항의 답 생성·판정과 A1~A3 다시 보기(2026-12-12, 공유 문서 118절).
"""a7_seq_check.py 가 쓴 results/track_02/p1_retrieval_seq/ 를 읽어, 검색이 바뀐 문항만 31B 답을 만들고 gpt-4o 로 판정한 뒤
115.3 의 A1~A3·보조 비교를 원래 결과(4스레드 검색)와 나란히 낸다. 원래 결과 파일(p1_retrieval, p1_answers, 결과 폴더)은 건드리지 않는다.

- 답: p1_gen_answers 와 같은 열쇠(질문, 상위 5 문서)·프롬프트(linearrag.QA_SYS)·출력 한도 2,000·온도 0, 캐시 cache/track_02/p1_answers/ (새 열쇠만 씀)
- 판정: p1_judge 와 같은 열쇠(질문, 정답, 답)·프롬프트·gpt-4o-2024-08-06, 기존 판정(결과 폴더 → 판정 캐시) 먼저, 캐시 cache/track_02/p1_judge/
- 자기 점검: 새로 만들 답의 수가 '바뀐 검색'의 고유 (질문, 상위 5) 수보다 많으면 멈춘다(열쇠나 경로가 다르다는 뜻).
출력: logs/a8_seq_results.md
실행: python scripts/admin2/a8_seq_results.py [--dry]"""
import argparse, json, math, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_01.common.evaluation import _EVAL_PROMPT, contain_acc            # noqa: E402
from src.track_02.common import p1_gen_answers as GA                           # noqa: E402
from src.track_02.common import p1_judge as PJ                                 # noqa: E402
from src.track_02.common.datasets import load_dataset                          # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
RES = ROOT / "results/track_02"; SEQ = RES / "p1_retrieval_seq"; ORIG = RES / "p1_retrieval"
OUTMD = ROOT / "logs/a8_seq_results.md"
V, G31, G4, NNP, NOUN, COMP = "vanillarag", "graphrag-org-fix", "graphrag-4b-fix", "linearrag-org-nnp", "linearrag-new-noun", "linearrag-new-comp"
COMPSP, ADJ = "linearrag-new-compsp", "linearrag-new-comp-pnw0.5-prf0.6sent"
PMI, D4, D31 = "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm4b", "linearrag-new-gazcomp-llm"
SYS = [(V, "Vanilla RAG"), (G31, "HippoRAG2 (31B 그래프)"), (G4, "HippoRAG2 (4B 그래프)"), (NNP, "nnp"), (NOUN, "noun"),
       (COMP, "comp"), (COMPSP, "compsp"), (ADJ, "comp + 검색 조정(pnw 0.5, PRF β 0.6 문장)"),
       (PMI, "gazcomp(통계 사전, PMI)"), (D4, "gazcomp(4B 증류 사전)"), (D31, "gazcomp(31B 증류 사전)")]
NAME = dict(SYS)
A1 = [(COMP, V), (PMI, V)]
A2 = [(COMPSP, COMP), (COMPSP, NOUN)]
A3 = [(COMP, G31), (PMI, G31), (PMI, D4), (PMI, D31)]
COST = [(D4, G31), (D4, G4), (D31, G31), (D31, G4)]
SETS = ["admin2_full", "admin2_hard"]
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731

texts, qs = {}, {}
for ds in SETS:
    P, Q = load_dataset(ds)
    texts[ds] = {str(p["id"]): p["text"] for p in P}; qs[ds] = {str(q["id"]): q for q in Q}

# 1) 검색: 한 스레드 파일이 있으면 그것, 없으면 원래 것(Vanilla RAG, nnp)
ret, src, changed = {}, {}, {}
for s, _ in SYS:
    for ds in SETS:
        f = SEQ / f"admin2_{s}_{ds}.json"; src[(s, ds)] = "한 스레드" if f.exists() else "원래"
        d = J(f if f.exists() else ORIG / f"admin2_{s}_{ds}.json")
        ret[(s, ds)] = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in d["items"]}
        o = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in J(ORIG / f"admin2_{s}_{ds}.json")["items"]}
        changed[(s, ds)] = [i for i in o if o[i] != ret[(s, ds)][i]]
orig_ans = {(s, ds): {str(x["id"]): x for x in J(GA.OUT / f"{s}_{ds}.json")} for s, _ in SYS for ds in SETS}


def cached_ans(k):
    for c in (GA.CACHE, GA.OLD):
        f = c / f"{k}.json"
        if f.exists():
            return J(f)
    return None


jobs, n_changed_pairs = {}, set()
for (s, ds), m in ret.items():
    for i, r in m.items():
        q = qs[ds][i]["question"]; k = GA.key(q, r)
        if i in changed[(s, ds)]:
            n_changed_pairs.add(k)
        if cached_ans(k) is None:
            jobs[k] = (ds, q, r)
print(f"[seq-ans] 바뀐 검색: " + ", ".join(f"{NAME[s]} {ds} {len(changed[(s, ds)])}" for s, _ in SYS for ds in SETS if changed[(s, ds)]), flush=True)
print(f"[seq-ans] 바뀐 검색의 고유 (질문, 상위 5) {len(n_changed_pairs)}, 새로 만들 답 {len(jobs)}", flush=True)
assert set(jobs) <= n_changed_pairs, "바뀌지 않은 검색에 캐시가 없는 답이 있다: 열쇠·경로가 원래 실행과 다르다"
if a.dry:
    sys.exit(0)

if jobs:
    import httpx                                                     # noqa: E402
    from src.track_01.common import llm_client as LC                  # noqa: E402
    llm = LC.LLMClient(); base = llm.url.split("/v1/")[0].rstrip("/")
    served = [m["id"] for m in httpx.Client(trust_env=False, timeout=10).get(base + "/v1/models", headers=llm.headers).json()["data"]]
    assert llm.model == "gemma-4-31B-it" and llm.model in served, f"31B 서버가 gemma-4-31B-it 를 서빙하지 않는다: {served}"

    def gen(k):
        ds, q, r = jobs[k]
        ctx = "\n".join(texts[ds][x] for x in r)
        out, finish = llm.chat_full([{"role": "system", "content": GA.QA_SYS}, {"role": "user", "content": f"{ctx}\nQuestion: {q}\n Thought: "}],
                                    temperature=0.0, max_tokens=GA.MAX_TOKENS)
        pred = out.split("Answer:")[-1].strip() if "Answer:" in out else out.strip()
        json.dump({"prediction": pred, "finish_reason": finish, "raw": out}, open(GA.CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
    err = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(gen, k) for k in jobs]):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                err += 1; print(f"[seq-ans] ERROR {str(e)[:200]}", flush=True)
    assert err == 0, f"답 생성 실패 {err}건"
    print(f"[seq-ans] 답 {len(jobs)}건 생성 (31B {served})", flush=True)

# 2) 판정
old = {}
for pf in sorted(RES.glob("*_admin2_*/predictions.json")):
    for x in J(pf):
        if "gpt4o" in x:
            old[PJ.key(x["question"], x["answer"], x.get("prediction") or "")] = bool(x["gpt4o"])
rows = {}
for (s, ds), m in ret.items():
    rows[(s, ds)] = {}
    for i, r in m.items():
        q = qs[ds][i]; c = cached_ans(GA.key(q["question"], r))
        rows[(s, ds)][i] = {"question": q["question"], "answer": q["answer"], "prediction": c["prediction"], "finish": c["finish_reason"],
                            "contain": contain_acc(c["prediction"], q["answer"]), "r5": int(set(map(str, q["supporting"])) <= set(r))}
jj = {}
for d in rows.values():
    for x in d.values():
        k = PJ.key(x["question"], x["answer"], x["prediction"])
        if k not in old and not (PJ.CACHE / f"{k}.json").exists():
            jj[k] = x
print(f"[seq-judge] 새 판정 {len(jj)}", flush=True)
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
                err += 1; print(f"[seq-judge] ERROR {str(e)[:200]}", flush=True)
    assert err == 0, f"판정 실패 {err}건"
for d in rows.values():
    for x in d.values():
        k = PJ.key(x["question"], x["answer"], x["prediction"])
        x["gpt4o"] = old[k] if k in old else J(PJ.CACHE / f"{k}.json")["gpt4o"]

# 3) 표
def mc(x, y):
    n = len(x); b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p); m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n; se = math.sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return b, c, 100 * d, (100 * (d - 1.96 * se), 100 * (d + 1.96 * se)), p


fp = lambda p: "< .001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.9995 else "1")  # noqa: E731
word = lambda d, p, al: (("우위 확인" if d > 0 else "열세 확인") if p < al else "차이 미확인")  # noqa: E731
ids = {ds: sorted(qs[ds]) for ds in SETS}
orig = {(s, ds): [bool(orig_ans[(s, ds)][i]["gpt4o"]) for i in ids[ds]] for s, _ in SYS for ds in SETS}
seq = {(s, ds): [bool(rows[(s, ds)][i]["gpt4o"]) for i in ids[ds]] for s, _ in SYS for ds in SETS}
L = []; P_ = L.append
P_("# 행정문서 새 다중 도약(admin2) 실행 민감도: 4스레드 검색(원래) 대 한 스레드 검색 (scripts/admin2/a8_seq_results.py)\n")
P_("원래 = 115.3 대로 판정한 결과(본 검색 4스레드). 한 스레드 = 본 검색과 스윕이 다른 문항을 한 스레드로 다시 계산한 검색(a7_seq_check.py), 관계 그래프는 312문항 전체를 한 스레드로 다시 계산. "
   "Vanilla RAG·nnp 는 원래 그대로. 바뀐 문항만 31B 답을 새로 만들고 gpt-4o 로 판정했다.\n")
P_(f"새로 만든 답 {len(jobs)}건, 새 판정 {len(jj)}건.\n")
P_("## 1. 시스템별 (full / hard)\n")
P_("| 시스템 | 검색 | 바뀐 문항 full / hard | GPT-Acc full 원래 → 한 스레드 | R@5 full 원래 → 한 스레드 | GPT-Acc hard 원래 → 한 스레드 | R@5 hard 원래 → 한 스레드 |")
P_("|:--|:--|:--:|:--|:--|:--|:--|")
for s, nm in SYS:
    def r5(ds, which):
        if which == "o":
            return sum(x["r5"] for x in J(ORIG / f"admin2_{s}_{ds}.json")["items"]) / len(ids[ds])
        return sum(rows[(s, ds)][i]["r5"] for i in ids[ds]) / len(ids[ds])
    acc = lambda v: sum(v) / len(v)  # noqa: E731
    P_(f"| {nm} | {src[(s, 'admin2_full')]} | {len(changed[(s, 'admin2_full')])} / {len(changed[(s, 'admin2_hard')])} | "
       f"{acc(orig[(s, 'admin2_full')]):.3f} → {acc(seq[(s, 'admin2_full')]):.3f} | {r5('admin2_full', 'o'):.3f} → {r5('admin2_full', 's'):.3f} | "
       f"{acc(orig[(s, 'admin2_hard')]):.3f} → {acc(seq[(s, 'admin2_hard')]):.3f} | {r5('admin2_hard', 'o'):.3f} → {r5('admin2_hard', 's'):.3f} |")


def table(title, pairs, sets, alphas):
    P_(f"\n## {title}\n")
    P_("| 비교 (A 대 B) | 집합 | 원래: 차이 [95% CI] (A만/B만), p | 한 스레드: 차이 [95% CI] (A만/B만), p | " + " | ".join(f"판정 α {al}: 원래 → 한 스레드" for al in alphas) + " |")
    P_("|:--|:--|:--|:--|" + ":--|" * len(alphas))
    out = []
    for x, y in pairs:
        for ds in sets:
            ro = mc(orig[(x, ds)], orig[(y, ds)]); rs = mc(seq[(x, ds)], seq[(y, ds)])
            f = lambda r: f"{r[2]:+.1f} [{r[3][0]:+.1f}, {r[3][1]:+.1f}] ({r[0]}/{r[1]}), {fp(r[4])}"  # noqa: E731
            P_(f"| {NAME[x]} 대 {NAME[y]} | {ds} | {f(ro)} | {f(rs)} | " + " | ".join(f"{word(ro[2], ro[4], al)} → {word(rs[2], rs[4], al)}" for al in alphas) + " |")
            out.append((x, y, ds, ro, rs))
    return out


t1 = table("2. A1 (α 0.025, full)", A1, ["admin2_full"], [0.025])
up = lambda r, al: r[4] < al and r[2] > 0  # noqa: E731
for lab, k in (("원래", 3), ("한 스레드", 4)):
    n = sum(up(t[k], 0.025) for t in t1)
    P_(f"\nA1 판정({lab}): " + ("지지" if n == 2 else "부분 지지" if n == 1 else "지지되지 않음") + f" (우위 확인 {n}/2)")
t2 = table("3. A2 (α 0.05, 0.0125)", A2, SETS, [0.05, 0.0125])
for lab, which in (("원래", orig), ("한 스레드", seq)):
    lo = COMP if sum(which[(COMP, "admin2_full")]) <= sum(which[(NOUN, "admin2_full")]) else NOUN
    r = mc(which[(COMPSP, "admin2_full")], which[(lo, "admin2_full")])
    for al in (0.05, 0.0125):
        P_(f"\nA2 판정({lab}, α {al}): 맞지 않는 쪽 {NAME[lo]}, compsp 대 {NAME[lo]} {r[2]:+.1f}%p p={fp(r[4])} → " + ("지지" if up(r, al) else "지지되지 않음"))
t3 = table("4. A3 (α 0.05, 0.00625)", A3, SETS, [0.05, 0.00625])
for lab, k in (("원래", 3), ("한 스레드", 4)):
    for al in (0.05, 0.00625):
        sets_llm = sorted({t[2] for t in t3 if t[k][4] < al and t[k][2] < 0})
        zero_up = sum(t[k][4] < al and t[k][2] > 0 for t in t3)
        v = "지지" if len(sets_llm) == 2 else "부분 지지" if len(sets_llm) == 1 else "지지되지 않음"
        P_(f"\nA3 판정({lab}, α {al}): {v} (LLM 이 유의하게 높은 비교가 있는 집합: {', '.join(sets_llm) or '없음'}; 호출 0회 쪽 우위 확인 {zero_up}/8)")
table("5. 비용 분석: 증류 사전 대 관계 그래프 (α 0.05)", COST, SETS, [0.05])
OUTMD.write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"[seq] 저장: {OUTMD}", flush=True)
