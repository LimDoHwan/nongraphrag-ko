"""완전 일치 규칙(link_exact, 공유 문서 137.5)으로 네 코퍼스 × LinearRAG 7개 방식의 검색을 다시 한다 (2026-12-14, 사용자 지시). 검색까지만.
코퍼스(순서)        LinearRAG 데이터셋   질문            한 스레드 기준(고치기 전)                                  잘라 쓰는 집합
  admin2_full       admin2_full         admin2_full     results/track_02/p1_retrieval_seq1/admin2_{시스템}_admin2_full.json   admin2_hard(87)
  admin_single      admin_single        admin_single    results/track_02/seq1_check/admin_single_{시스템}.json
  finlaw_single     finlaw_single       finlaw_single   seq1_check/finlaw_single_{시스템}.json
  finlaw_full       finlaw_full         finlaw_full     seq1_check/finlaw_full_{시스템}.json                     finlaw_hard(104)
  law_single        law_full            law_single      seq1_check/law_single_{시스템}.json
  law_multi         law_full            law_multi       seq1_check/law_multi_{시스템}.json                       law_hard(260, 저장소 data/law_ko/questions_law_hard_ids.json)
  wiki              wiki_ko_v2          wiki_ko_v2      seq1_check/wiki_{시스템}.json                            (R@5 없음: 근거가 문서 ID가 아님)
시스템 7개: nnp, noun, comp, compsp, 통계 사전, 4B 증류 사전, 31B 증류 사전. 구성·사전은 기준 파일을 만든 스크립트와 같다
(admin2_full: scripts/admin2/a10_seq_main.py, 그 밖: scripts/admin2/a16_corpora_seq.py).
시스템마다: 고치기 전 동작(fast_pw 판)으로 앞 50문항을 기준과 견주고(상위 5개가 다른 문항이 1개를 넘으면 그 시스템은 건너뛰고 기록),
link_exact.install() 뒤 그래프를 다시 만들어 전체 문항을 검색한다. 앞 10문항은 끝에 다시 계산해 같은지 적는다.
이미 있는 출력(행정 comp·compsp 시험 4개, 137.6)은 건너뛴다. 새 추출·임베딩·LLM 호출 없음. 작업자 1, 수치 라이브러리 스레드 4.
출력: results/track_02/linkfix_exact/{짧은 이름}_{집합}.json, logs/linkfix_exact_all.json
실행: python scripts/linkfix/run_all.py [코퍼스 ...]"""
import json, math, os, sys, threading, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/law", ROOT / "scripts/pnw_sweep", ROOT / "scripts/linkfix"):
    sys.path.insert(0, str(p))
import torch
torch.set_num_threads(4)


def guard():
    while True:
        avail = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
        if avail < 6000:
            print(f'[중단] 여유 메모리 {avail}MB', flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=guard, daemon=True).start()
import pnw_sweep as S                                            # noqa: E402  (메모리 감시만 띄움, CompSpNER)
import src.track_02.linearrag.engine as E                        # noqa: E402
import fast_pw                                                   # noqa: E402
import link_exact as L                                           # noqa: E402
from l1_index_nollm_ner import CompSpNER as CompSpNER_a10        # noqa: E402
from src.track_02.common.datasets import load_dataset            # noqa: E402
fast_pw.install()
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))

RES = ROOT / "results/track_02"
OUT = RES / "linkfix_exact"; OUT.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "logs/linkfix_exact_all.json"
GATE_N = 50
ORDER = ["admin2_full", "admin_single", "finlaw_single", "finlaw_full", "law_single", "law_multi", "wiki"]
CFG = {"admin2_full": ("admin2_full", "admin2_full", "data/admin_ko/"), "admin_single": ("admin_single", "admin_single", "data/admin_ko/"),
       "finlaw_single": ("finlaw_single", "finlaw_single", "data/finlaw_ko/"), "finlaw_full": ("finlaw_full", "finlaw_full", "data/finlaw_ko/"),
       "law_single": ("law_full", "law_single", "data/law_ko/"), "law_multi": ("law_full", "law_multi", "data/law_ko/"),
       "wiki": ("wiki_ko_v2", "wiki_ko_v2", "data/wiki_ko/")}
SHORT = {"linearrag-org-nnp": "nnp", "linearrag-new-noun": "noun", "linearrag-new-comp": "comp", "linearrag-new-compsp": "compsp",
         "linearrag-new-gazcomp": "gazcomp", "linearrag-new-gazcomp-llm4b": "gazcomp_llm4b", "linearrag-new-gazcomp-llm": "gazcomp_llm"}


def systems(corpus):
    G = CFG[corpus][2]
    if corpus == "admin2_full":
        D4, D31 = (G + "glossary_llm4b_full2.json", "llm4b"), (G + "glossary_llm_full2.json", "llm")
    elif corpus == "wiki":
        D4, D31 = (G + "glossary_llm4b_wiki_v2.json", "llm4bv2"), (G + "glossary_llm.json", "llm")
    elif corpus == "admin_single":
        D4, D31 = (G + "glossary_llm4b_single.json", "llm4b"), (G + "glossary_llm_single.json", "llm")
    elif corpus.startswith("finlaw"):
        K = corpus.split("_")[1]; D4, D31 = (G + f"glossary_llm4b_{K}.json", "llm4b"), (G + f"glossary_llm_{K}.json", "llm")
    else:
        D4, D31 = (G + "glossary_llm4b.json", "llm4b"), (G + "glossary_llm.json", "llm")
    # (결과 이름, extract, glossary, tag, compsp) — 문단 가중 계수 0.05, PRF 없음
    return [("linearrag-org-nnp", "nnp", None, "", False), ("linearrag-new-noun", "noun", None, "", False),
            ("linearrag-new-comp", "comp", None, "", False), ("linearrag-new-compsp", "comp", None, "", True),
            ("linearrag-new-gazcomp", "gazcomp", G + "glossary.json", "", False),
            ("linearrag-new-gazcomp-llm4b", "gazcomp", D4[0], D4[1], False), ("linearrag-new-gazcomp-llm", "gazcomp", D31[0], D31[1], False)]


def make(corpus, extract, gloss, tag, compsp):
    ragds = CFG[corpus][0]
    rag = E.LinearRAG(ragds, extract, glossary_path=str(ROOT / gloss) if gloss else None, tag=tag, pnw=0.05)
    if compsp:
        rag.ner, rag.extract = (CompSpNER_a10() if corpus == "admin2_full" else S.CompSpNER()), "compsp"
        rag.cdir = E.CACHE / f"linrag_compsp_{ragds}"
    assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다(새로 만들지 않는다): {rag.cdir}"
    return rag


def reference(corpus, name):
    f = (RES / f"p1_retrieval_seq1/admin2_{name}_admin2_full.json") if corpus == "admin2_full" else (RES / f"seq1_check/{corpus}_{name}.json")
    return {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in json.load(open(f, encoding="utf-8"))["items"]}, str(f.relative_to(ROOT))


def subsets(corpus, Q):
    allids = [str(q["id"]) for q in Q]
    if corpus == "admin2_full":
        h = {str(q["id"]) for q in load_dataset("admin2_hard")[1]}; return [("admin2_full", allids), ("admin2_hard", [i for i in allids if i in h])]
    if corpus == "finlaw_full":
        h = {str(q["id"]) for q in load_dataset("finlaw_hard")[1]}; return [("finlaw_full", allids), ("finlaw_hard", [i for i in allids if i in h])]
    if corpus == "law_multi":
        h = set(map(str, json.load(open(ROOT / "nongraphRAG-ko/data/law_ko/questions_law_hard_ids.json", encoding="utf-8"))))
        assert len(h) == 260
        return [("law_multi", allids), ("law_hard", [i for i in allids if i in h])]
    return [(corpus, allids)]


def mcn(a, b):
    x = sum(1 for i, j in zip(a, b) if i and not j); y = sum(1 for i, j in zip(a, b) if j and not i); m = x + y
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, k) for k in range(min(x, y) + 1)) / 2 ** m)
    return x, y, p


report = json.load(open(LOG, encoding="utf-8")) if LOG.exists() else {}
todo = [c for c in ORDER if not sys.argv[1:] or c in sys.argv[1:]]
for corpus in todo:
    ragds, qds, _ = CFG[corpus]
    P, _ = load_dataset(ragds)
    _, Q = load_dataset(qds)
    subs = subsets(corpus, Q)
    for name, extract, gloss, tag, compsp in systems(corpus):
        short = SHORT[name]; key = f"{short}_{corpus}"
        if (OUT / f"{short}_{subs[0][0]}.json").exists():
            print(f"[exact-all] {key}: 이미 있음, 건너뜀", flush=True); continue
        ref, src = reference(corpus, name)
        assert set(ref) == {str(q["id"]) for q in Q}, (key, len(ref), len(Q))
        L.uninstall()                                  # 원래 동작(fast_pw 판)
        t0 = time.time()
        rag = make(corpus, extract, gloss, tag, compsp); rag.index(P)
        e_before = rag.g.ecount()
        gate = [str(q["id"]) for q in Q[:GATE_N] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != ref[str(q["id"])]]
        print(f"[exact-all] {key}: 재현 확인 앞 {GATE_N}문항 중 다른 문항 {len(gate)} {gate} ({time.time() - t0:.0f}s)", flush=True)
        if len(gate) > 1:
            report[key] = {"재현확인_다른문항": gate, "기준": src, "상태": "건너뜀(원래 동작이 기준과 다름)"}
            json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[exact-all] {key}: 원래 동작이 기준과 다르다 — 이 시스템은 건너뜀", flush=True)
            del rag; continue
        L.STATS.clear(); L.install()                   # 완전 일치
        rag._build_graph()
        e_after = rag.g.ecount()
        t1 = time.time(); rets = {}
        for k, q in enumerate(Q):
            rets[str(q["id"])] = [str(x) for x in rag.retrieve_one(q["question"])][:5]
            if (k + 1) % 200 == 0:
                print(f"  {key} {k + 1}/{len(Q)} ({time.time() - t1:.0f}s)", flush=True)
        tq = time.time() - t1
        again = [str(q["id"]) for q in Q[:10] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != rets[str(q["id"])]]
        summ = {"기준": src, "재현확인_문항": GATE_N, "재현확인_다른문항": gate, "문서엔티티끈_원래": e_before, "문서엔티티끈_수정": e_after,
                "검색초": round(tq, 1), "준비초": round(t1 - t0, 1), "끝에_다시계산_다른문항(앞10)": again, "규칙_통계": dict(L.STATS)}
        sup = {str(q["id"]): set(map(str, q.get("supporting") or [])) for q in Q}
        for ds2, ids in subs:
            has_r5 = corpus != "wiki"
            items = []
            for i in ids:
                it = {"id": i, "retrieved": rets[i], "before": ref[i]}
                if has_r5:
                    it["r5"] = int(sup[i] <= set(rets[i])); it["r5_before"] = int(sup[i] <= set(ref[i]))
                items.append(it)
            out = {"system": name, "corpus": corpus, "dataset": ds2, "n": len(ids), "method": "link_exact(추출 기록으로만 대응, 공유 문서 137.5 완전 일치), 작업자 1",
                   "top5_changed": sum(rets[i] != ref[i] for i in ids)}
            if has_r5:
                new = [x["r5"] for x in items]; old = [x["r5_before"] for x in items]; x, y, p = mcn(new, old)
                out.update({"r5": round(sum(new) / len(ids), 4), "r5_before": round(sum(old) / len(ids), 4), "won": x, "lost": y, "p": round(p, 5)})
                print(f"[exact-all] {short} {ds2}: R@5 {sum(old) / len(ids):.3f} → {sum(new) / len(ids):.3f} (수정만 {x} / 원래만 {y}, p={p:.4f})", flush=True)
            else:
                print(f"[exact-all] {short} {ds2}: 상위 5가 바뀐 문항 {out['top5_changed']}/{len(ids)} (R@5 없음)", flush=True)
            json.dump({**out, "items": items}, open(OUT / f"{short}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
            summ[ds2] = {k: v for k, v in out.items() if k not in ("system", "corpus", "dataset", "method")}
        report[key] = summ
        json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        del rag
    print(f"[exact-all] {corpus} 끝", flush=True)
print("[exact-all] 끝", flush=True)
