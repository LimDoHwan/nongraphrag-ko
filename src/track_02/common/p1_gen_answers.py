"""추출 프롬프트 조정 실험(2026-12): 검색 결과에 ◆ 조건(공통 프롬프트 linearrag.QA_SYS, 출력 한도 2,000,
31B, 온도 0)으로 답변을 생성한다. 기존 결과 폴더는 건드리지 않고 results/track_02/p1_answers/ 에 쓴다.
같은 (질문, 상위 5 문서)는 한 번만 생성하고, unify_qa 캐시에 같은 열쇠가 있으면 읽어서 쓴다(같은 조건).
gpt-4o 판정은 하지 않는다.

실행: python -m src.track_02.common.p1_gen_answers --workers 16
"""
import argparse, hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.track_01.common.evaluation import contain_acc               # noqa: E402
from src.track_01.common.llm_client import LLMClient                # noqa: E402
from src.track_02.common.datasets import load_dataset               # noqa: E402
from src.track_02.linearrag.engine import QA_SYS                    # noqa: E402

RES = ROOT / "results" / "track_02"
OUT = RES / "p1_answers"
CACHE = ROOT / "cache" / "track_02" / "p1_answers"
OLD = ROOT / "cache" / "track_02" / "unify_qa"
MAX_TOKENS = 2000
ALL3 = ["admin_full", "admin_hard", "admin_single"]


def key(q, retrieved):
    return hashlib.sha1(json.dumps([q, list(map(str, retrieved))], ensure_ascii=False).encode()).hexdigest()


def sources():
    """(그룹, 이름, 집합, [(id, retrieved)])"""
    for v in ("31bp1r3", "4bp1r3"):
        for ds in ALL3:
            p = json.load(open(RES / f"graphrag-{v}_{ds}" / "predictions.json", encoding="utf-8"))
            yield "1_graph", f"graphrag-{v}", ds, [(x["id"], x["retrieved"]) for x in p]
    for tag in ("llm31bp1r3", "llm31bnerp1r3", "llm4bp1r3", "llm4bnerp1r3"):
        for ds in ALL3:
            d = json.load(open(RES / "p1_retrieval" / f"{tag}_{ds}.json", encoding="utf-8"))
            yield "2_dict", f"gazcomp-{tag}", ds, [(x["id"], x["retrieved"]) for x in d["items"]]
    for tag in ("llm31bsplit", "llm31bnersplit"):
        for ds in ("admin_full", "admin_hard"):
            d = json.load(open(RES / "p1_retrieval" / f"{tag}_{ds}.json", encoding="utf-8"))
            yield "3_split", f"gazcomp-{tag}", ds, [(x["id"], x["retrieved"]) for x in d["items"]]
    for ds in ALL3:
        d = json.load(open(RES / "p1_retrieval" / f"qseed_31bp1r3_{ds}.json", encoding="utf-8"))
        for c in ("B", "C"):
            yield "4_qseed", f"graphrag-31bp1r3-qseed{c}", ds, [(x["id"], x[c]["retrieved"]) for x in d["items"]]


def sources2():
    """Haiku 5.5 추출(사전·그래프)과, 256토큰 조건이던 기존 NER 단독 사전. 파일이 있는 것만."""
    for tag in ("llmhaiku55p1r3", "llmhaiku55nerp1r3"):
        for ds in ALL3:
            f = RES / "p1_retrieval" / f"{tag}_{ds}.json"
            if f.exists():
                d = json.load(open(f, encoding="utf-8"))
                yield "5_haikudict", f"gazcomp-{tag}", ds, [(x["id"], x["retrieved"]) for x in d["items"]]
    for ds in ALL3:
        f = RES / f"graphrag-haiku55p1r3_{ds}" / "predictions.json"
        if f.exists():
            p = json.load(open(f, encoding="utf-8"))
            if not any(x.get("mode") == "error" for x in p):
                yield "6_haikugraph", "graphrag-haiku55p1r3", ds, [(x["id"], x["retrieved"]) for x in p]
    # 기존 NER 단독 사전: 저장된 검색 결과 그대로, 답변만 공통 조건(2,000토큰)으로 전량 다시 생성
    for s in ("llmner", "llm4bner"):
        for ds in ALL3:
            p = json.load(open(RES / f"linearrag-new-gazcomp-{s}_{ds}" / "predictions.json", encoding="utf-8"))
            yield "7_nerbase", f"base2k-gazcomp-{s}", ds, [(x["id"], x["retrieved"]) for x in p]


def sources3():
    """연결어 주입 실험(p1_bridge_oracle.py diag, 31B 필터 사용분). 같은 실행 안의 기준 재실행도 포함."""
    for f in sorted((RES / "p1_retrieval").glob("broracle_*_admin_*.json")):
        if not (f.stem.endswith("_admin_full") or f.stem.endswith("_admin_hard")):
            continue   # _nollm(필터 없음), _haikuflt(Haiku 필터) 결과는 답변 대상이 아니다(31B 필터분만)
        d = json.load(open(f, encoding="utf-8"))
        yield "8_broracle", f"graphrag-{d['variant']}-bro", d["dataset"], [(x["id"], x["retrieved"]) for x in d["items"]]


def sources4():
    """보조 집합 admin_neutral(src/track_02/neutral/retrieve.py)의 검색 결과."""
    for f in sorted((RES / "p1_retrieval").glob("neutral_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        yield "9_neutral", f"neu-{d['system']}", "admin_neutral", [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("neutral2_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        yield "A_neutral2", f"neu2-{d['system']}", "admin_neutral2", [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("sub111_*.json")):   # 축소 코퍼스(문서 id는 전체 코퍼스와 같음)
        d = json.load(open(f, encoding="utf-8"))
        yield "B_sub111", f"sub111-{d['system']}", "admin_neutral2", [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("gfix_*.json")):   # 그래프를 원본 방식으로 다시 검색(scripts/p5_export_fix.py, 2026-12-06)
        d = json.load(open(f, encoding="utf-8"))
        # wiki_ko 는 그룹을 따로 둔다(E): admin 그룹(D)을 다시 돌려 판정 필드가 지워지지 않게
        yield ("E_gfixwiki" if d["dataset"].startswith("wiki") else "D_gfix"), d["system"], d["dataset"], [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("gfix1x_*.json")):   # 사실 간선 2배 없는 판(민감도 분석, 2026-12-07)
        d = json.load(open(f, encoding="utf-8"))
        yield "F_gfix1x", d["system"], d["dataset"], [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("gsyn*_*.json")):   # 유사어 간선까지 원본 규칙으로 맞춘 두 판(scripts/p6_syn_export.py, 2026-12-07)
        d = json.load(open(f, encoding="utf-8"))
        yield "G_gsyn", d["system"], d["dataset"], [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("sub2fix_*.json")):   # 229문항, 그래프를 원본 방식으로 다시 검색한 것(2026-12-08)
        d = json.load(open(f, encoding="utf-8"))
        yield "H_sub2fix", f"sub2-{d['system']}", "admin_sub2", [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("neutralfix_*.json")):   # 300문항, 그래프를 원본 방식으로 다시 검색한 것(2026-12-08)
        d = json.load(open(f, encoding="utf-8"))
        yield "I_neutralfix", f"neu-{d['system']}", "admin_neutral", [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("xfix_*.json")):   # 남은 탐색·초기 실험을 원본 방식으로 다시 검색한 것(scripts/p8_orig_runs.py, 2026-12-08)
        d = json.load(open(f, encoding="utf-8"))
        yield "J_xfix", d["system"], d["dataset"], [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("law_*_law_*.json")):   # 법률 코퍼스(2026-12-08, scripts/law/l2_*.py)
        if "linearrag-explore-" in f.name and "linearrag-explore-compcase_idf_" not in f.name:
            continue   # 탐색 분석(scripts/law/l3_explore.py)은 C(compcase_idf)만 답 생성에 넣는다(사용자 결정 12-08 19:40). A·B는 검색 정확도까지
        # 다중 도약(law_multi·law_multi_hard)과 단일 도약만. 처음 만든 다중 도약 424문항의 검색 결과는 p1_retrieval/_law_v1_archive/ 로 옮겨 여기 잡히지 않는다(공유 문서 84절)
        d = json.load(open(f, encoding="utf-8"))
        yield "L_law", d["system"], d["dataset"], [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("finlaw_*_finlaw_*.json")):   # 금융·법률(AI 허브 151, 2026-12-09, 공유 문서 86절, scripts/finlaw/f2_*.py)
        # 주의: --groups N 을 다시 돌리면 이 묶음의 답 파일을 모두 새로 써서 gpt4o 판정 필드가 지워진다. 판정 뒤에는 다시 돌리지 않는다.
        d = json.load(open(f, encoding="utf-8"))
        yield "N_finlaw", d["system"], d["dataset"], [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("admin2_*_admin2_*.json")):   # 행정문서 새 다중 도약(2026-12-11, 공유 문서 115절, scripts/admin2/a2_*.py)
        # 주의: --groups O 를 다시 돌리면 이 묶음의 답 파일을 모두 새로 써서 gpt4o 판정 필드가 지워진다. 판정 뒤에는 다시 돌리지 않는다.
        d = json.load(open(f, encoding="utf-8"))
        yield "O_admin2", d["system"], d["dataset"], [(x["id"], x["retrieved"]) for x in d["items"]]
    for f in sorted((RES / "p1_retrieval").glob("sub2_*.json")):   # 229문항(111 + Sonnet 작성 118), 문서 3,226개
        d = json.load(open(f, encoding="utf-8"))
        yield "C_sub2", f"sub2-{d['system']}", "admin_sub2", [(x["id"], x["retrieved"]) for x in d["items"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=None, help="그룹 이름 앞부분(예: 5 6 7). 기본: 1~4")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    llm = LLMClient()
    texts, qs = {}, {}
    for ds in ALL3 + [n for n, f in (("admin_neutral", "questions_neutral.json"), ("admin_neutral2", "questions_neutral_v2.json"), ("admin_sub2", "questions_neutral_v3.json")) if (ROOT / "data/admin_ko" / f).exists()]:
        P, Q = load_dataset(ds)
        texts[ds] = {str(p["id"]): p["text"] for p in P}
        qs[ds] = {str(q["id"]): q for q in Q}
    if args.groups and any(g.startswith("L") for g in args.groups):   # 법률 코퍼스 세 집합(코퍼스는 같다)
        for ds in ("law_single", "law_multi", "law_multi_hard"):
            P, Q = load_dataset(ds)
            texts[ds] = {str(p["id"]): p["text"] for p in P}
            qs[ds] = {str(q["id"]): q for q in Q}
    if args.groups and any(g.startswith("N") for g in args.groups):   # 금융·법률(151) 세 집합(full·hard 코퍼스 같음, single 은 다른 코퍼스)
        for ds in ("finlaw_single", "finlaw_full", "finlaw_hard"):
            P, Q = load_dataset(ds)
            texts[ds] = {str(p["id"]): p["text"] for p in P}
            qs[ds] = {str(q["id"]): q for q in Q}
    if args.groups and any(g.startswith("O") for g in args.groups):   # 행정문서 새 다중 도약(full·hard 코퍼스 같음, 11,072문단)
        for ds in ("admin2_full", "admin2_hard"):
            P, Q = load_dataset(ds)
            texts[ds] = {str(p["id"]): p["text"] for p in P}
            qs[ds] = {str(q["id"]): q for q in Q}
    if args.groups and any(g.startswith("J") for g in args.groups):   # 줄인 코퍼스 hard(admin_hard2k)
        P, Q = load_dataset("admin_hard2k")
        texts["admin_hard2k"] = {str(p["id"]): p["text"] for p in P}
        qs["admin_hard2k"] = {str(q["id"]): q for q in Q}
    if args.groups and any(g.startswith(("E", "F")) for g in args.groups):   # wiki_ko 그래프 재검색분
        P, Q = load_dataset("wiki_ko")
        texts["wiki_ko"] = {str(p["id"]): p["text"] for p in P}
        qs["wiki_ko"] = {str(q["id"]): q for q in Q}

    def cached(k):
        for c in (CACHE, OLD):
            f = c / f"{k}.json"
            if f.exists():
                return json.load(open(f, encoding="utf-8"))
        return None

    def gen(ds, q, ret, k):
        ctx = "\n".join(texts[ds][str(r)] for r in ret)
        out, finish = llm.chat_full([{"role": "system", "content": QA_SYS},
                                     {"role": "user", "content": f"{ctx}\nQuestion: {q}\n Thought: "}],
                                    temperature=0.0, max_tokens=MAX_TOKENS)
        pred = out.split("Answer:")[-1].strip() if "Answer:" in out else out.strip()
        json.dump({"prediction": pred, "finish_reason": finish, "raw": out},
                  open(CACHE / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False)

    def avail(gen):   # --groups 를 줄 때: 입력 파일이 없는 실험 묶음은 건너뛴다(공개 저장소에는 2026-12 탐색 실험의 입력이 없다)
        try:
            yield from gen()
        except FileNotFoundError:
            return

    runs = list(sources()) if args.groups is None else \
        [r for g_ in (sources, sources2, sources3, sources4) for r in avail(g_) if any(r[0].startswith(g) for g in args.groups)]
    for grp in sorted({r[0] for r in runs}):
        mine = [r for r in runs if r[0] == grp]
        jobs = {}
        for _, name, ds, items in mine:
            for qid, ret in items:
                q = qs[ds][str(qid)]["question"]
                jobs.setdefault(key(q, ret), (ds, q, ret))
        pend = {k: v for k, v in jobs.items() if cached(k) is None}
        print(f"[p1ans] {grp}: 런 {len(mine)}, 항목 {sum(len(r[3]) for r in mine)}, 고유 {len(jobs)}, "
              f"남은 {len(pend)}, 생성기 {llm.model}", flush=True)
        if args.dry:
            continue
        done = err = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(gen, *v, k) for k, v in pend.items()]):
                try:
                    fut.result()
                except Exception as e:  # noqa: BLE001
                    err += 1
                    print(f"[p1ans] ERROR {str(e)[:200]}", flush=True)
                done += 1
                if done % 100 == 0 or done == len(pend):
                    print(f"[p1ans] {grp} 생성 {done}/{len(pend)} (err={err})", flush=True)
        if err:
            print(f"[p1ans] {grp} 실패 {err}건: 결과 파일을 쓰지 않음(다시 실행하면 이어서 진행)", flush=True)
            continue
        for _, name, ds, items in mine:
            rows = []
            for qid, ret in items:
                q = qs[ds][str(qid)]
                c = cached(key(q["question"], ret))
                rows.append({"id": qid, "question": q["question"], "answer": q["answer"],
                             "prediction": c["prediction"], "retrieved": [str(r) for r in ret],
                             "contain": contain_acc(c["prediction"], q["answer"]),
                             "gen_model": llm.model, "qa_max_tokens": MAX_TOKENS,
                             "qa_prompt": "linearrag.QA_SYS", "qa_finish": c["finish_reason"]})
            json.dump(rows, open(OUT / f"{name}_{ds}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            n = len(rows)
            print(f"[p1ans] {name}_{ds}: n={n} contain={sum(bool(r['contain']) for r in rows)/n:.3f} "
                  f"length={sum(r['qa_finish']!='stop' for r in rows)}", flush=True)
    print("[p1ans] 완료", flush=True)


if __name__ == "__main__":
    main()
