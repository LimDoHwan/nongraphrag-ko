"""완전 일치 재검색(results/track_02/linkfix_exact/)의 31B 답 생성 — 판정은 하지 않는다 (2026-12-14, 공유 문서 137.7).
답 조건은 원래와 같다: src/track_02/common/p1_gen_answers 의 QA_SYS·출력 한도 2,000·온도 0·gemma-4-31B-it, 답 캐시 열쇠 = (질문, 상위 5)
(cache/track_02/p1_answers, unify_qa 에 있으면 다시 만들지 않는다 → 상위 5가 그대로인 문항은 원래 답을 쓴다). 지문은 a12·a22 와 같다
(위키는 번호 없는 본문 wiki_ko, 판례는 law_full). hard 집합은 모 집합과 열쇠가 같아 따로 만들지 않는다.
위키(04:05 추가): 원래 위키 답은 답 캐시에 없고 원래 결과 폴더({시스템}_wiki_ko_v2/predictions.json)에만 있으므로, 상위 5가 원래 저장값과 같은 문항은
그 원래 답을 쓰고 새로 만들지 않는다(a22_corpora_seq_answers.py 와 같은 방식). 판정(judge.py)도 같은 규칙으로 원래 답을 읽는다.
watch 모드: 검색 출력 파일이 생기는 대로 답을 만들고, 기대하는 파일(목록 FILES)이 모두 생기고 답이 끝나면 멈춘다.
           31B 서버(A2_PORTS, 기본 8000,8001) 가운데 올라온 것으로 시작하고, 나머지는 파일 사이마다 확인해 올라오면 더한다. 인스턴스당 동시 16(12-12 사용자 지시).
출력: logs/linkfix_answers.json (파일별 문항 수·새 답 수·출력 한도 도달 수)
실행: python scripts/linkfix/answers.py watch | --dry"""
import itertools, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/admin2"):
    sys.path.insert(0, str(p))
from src.track_02.common import p1_gen_answers as GA          # noqa: E402
from src.track_02.common.datasets import load_dataset         # noqa: E402

RES = ROOT / "results/track_02/linkfix_exact"
LOG = ROOT / "logs/linkfix_answers.json"
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
SHORTS = ["nnp", "noun", "comp", "compsp", "gazcomp", "gazcomp_llm4b", "gazcomp_llm"]
# 집합 → (질문 데이터셋, 지문 데이터셋)
SETS = {"admin2_full": ("admin2_full", "admin2_full"), "admin_single": ("admin_single", "admin_single"),
        "finlaw_single": ("finlaw_single", "finlaw_single"), "finlaw_full": ("finlaw_full", "finlaw_full"),
        "law_single": ("law_single", "law_full"), "law_multi": ("law_multi", "law_full"), "wiki": ("wiki_ko_v2", "wiki_ko")}
FILES = [(s, st) for st in SETS for s in SHORTS]
EXTRA = sorted(set(sys.argv[2:]))   # 덧붙일 파일 이름(확장자 없음, 예: comp-adj_admin2_full) — 집합은 이름 끝에서 읽는다
for name in EXTRA:
    st = next(k for k in SETS if name.endswith("_" + k)); FILES.append((name[: -len(st) - 1], st))
MODE = sys.argv[1] if len(sys.argv) > 1 else "--dry"
_qs, _tx = {}, {}


def qs(ds):
    if ds not in _qs:
        _qs[ds] = {str(q["id"]): q for q in load_dataset(ds)[1]}
    return _qs[ds]


def tx(ds):
    if ds not in _tx:
        _tx[ds] = {str(p["id"]): p["text"] for p in load_dataset(ds)[0]}
    return _tx[ds]


# 위키 원래 결과 폴더(a22 와 같은 이름 규칙)
WIKI_FOLD = {"nnp": "linearrag-org-nnp", "noun": "linearrag-new-noun", "comp": "linearrag-new-comp", "compsp": "linearrag-new-compsp",
             "gazcomp": "linearrag-new-gazcomp", "gazcomp_llm4b": "linearrag-new-gazcomp-llm4bv2", "gazcomp_llm": "linearrag-new-gazcomp-llm",
             "comp-adj": "linearrag-new-comp-pnw0.5-prf0.6sent", "compsp-adj": "linearrag-new-compsp-pnw0.5-prf0.6sent",
             "gazcompsp": "linearrag-new-gazcompsp", "gazcompsp_llm4b": "linearrag-new-gazcompsp_llm4b", "gazcompsp_llm": "linearrag-new-gazcompsp_llm",
             "compsp-piecewt": "linearrag-new-compsp"}   # 12-14 11시 compsp 보완안 ①: 상위 5가 원래 compsp 와 같으면 그 답·판정을 쓴다   # 05:1x 탐색 조건 추가(139.2)


def stored_wiki(s):
    """{문항 id: 원래 상위 5} — 위키만. 상위 5가 이것과 같으면 원래 답을 쓴다."""
    f = ROOT / "results/track_02" / f"{WIKI_FOLD[s]}_wiki_ko_v2" / "predictions.json"
    return {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in J(f)}


def cached(k):
    return any((c / f"{k}.json").exists() for c in (GA.CACHE, GA.OLD))


def jobs_for(s, st):
    qds, tds = SETS[st]
    d = J(RES / f"{s}_{st}.json"); Q = qs(qds); out = {}
    sw = stored_wiki(s) if st == "wiki" else {}
    for x in d["items"]:
        if sw and [str(y) for y in x["retrieved"]] == sw[str(x["id"])]:
            continue                                           # 위키: 원래 답을 쓴다
        q = Q[str(x["id"])]; k = GA.key(q["question"], x["retrieved"])
        if not cached(k):
            out[k] = (tds, q["question"], [str(y) for y in x["retrieved"]])
    return out, len(d["items"])


report = J(LOG) if LOG.exists() else {}
if MODE == "--dry":
    for s, st in FILES:
        f = RES / f"{s}_{st}.json"
        if f.exists():
            j, n = jobs_for(s, st); print(f"{s}_{st}: 문항 {n}, 새로 만들 답 {len(j)}")
        else:
            print(f"{s}_{st}: 검색 출력 없음")
    sys.exit(0)

import port31                                                  # noqa: E402
PORTS = port31.ports_from_env()
CL, UP = [], set()


def refresh():
    """아직 연결하지 않은 포트를 확인해 gemma-4-31B-it 를 서빙하면 더한다(파일 사이에서만 부른다)."""
    for p in PORTS:
        if p in UP:
            continue
        try:
            CL.extend(port31.clients([p])); UP.add(p); print(f"[ans] 31B {p} 연결", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[ans] 31B {p} 대기 ({type(e).__name__})", flush=True)


while True:
    refresh()
    if CL:
        break
    time.sleep(60)
_rr = itertools.count()


def gen(k, job):
    tds, q, r = job
    if cached(k):
        return None
    ctx = "\n".join(tx(tds)[x] for x in r)
    out, finish = CL[next(_rr) % len(CL)].chat_full([{"role": "system", "content": GA.QA_SYS}, {"role": "user", "content": f"{ctx}\nQuestion: {q}\n Thought: "}],
                                          temperature=0.0, max_tokens=GA.MAX_TOKENS)
    pred = out.split("Answer:")[-1].strip() if "Answer:" in out else out.strip()
    json.dump({"prediction": pred, "finish_reason": finish, "raw": out}, open(GA.CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
    return finish


done = {k for k, v in report.items() if v.get("끝")}
while True:
    ready = [(s, st) for s, st in FILES if f"{s}_{st}" not in done and (RES / f"{s}_{st}.json").exists()]
    if not ready:
        if all(f"{s}_{st}" in done for s, st in FILES):
            break
        time.sleep(60); continue
    for s, st in ready:
        if len(UP) < len(PORTS):
            refresh()
        key = f"{s}_{st}"; t0 = time.time()
        jobs, n = jobs_for(s, st)
        for tds, _, _ in list(jobs.values())[:1]:
            tx(tds)                                            # 지문을 미리 읽어 둔다(스레드 안에서 읽지 않게)
        print(f"[ans] {key}: 문항 {n}, 새로 만들 답 {len(jobs)}", flush=True)
        err = length = 0
        with ThreadPoolExecutor(max_workers=16 * len(CL)) as ex:
            futs = [ex.submit(gen, k, j) for k, j in jobs.items()]
            for i, fut in enumerate(as_completed(futs)):
                try:
                    length += fut.result() == "length"
                except Exception as e:  # noqa: BLE001
                    err += 1; print(f"[ans] {key} ERROR {str(e)[:200]}", flush=True)
                if (i + 1) % 200 == 0:
                    print(f"  {key} 답 {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        report[key] = {"문항": n, "새_답": len(jobs), "오류": err, "출력한도_도달": length, "초": round(time.time() - t0, 1), "끝": err == 0}
        json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[ans] {key}: 새 답 {len(jobs)}, 오류 {err}, 출력 한도 {length} ({time.time() - t0:.0f}s)", flush=True)
        if err == 0:
            done.add(key)
        else:
            time.sleep(30)                                     # 오류가 난 파일은 다음 바퀴에 남은 것만 다시 만든다
print("[ans] 끝", flush=True)
