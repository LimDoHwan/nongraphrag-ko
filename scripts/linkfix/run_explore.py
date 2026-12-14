"""완전 일치 규칙(link_exact, 공유 문서 137.5)으로 원고의 탐색 조건 행을 다시 검색한다 (2026-12-14, 139.2-2·3). 검색까지만.
  compsp-adj        compsp, 문단 가중 계수 0.5 + PRF(문장)   제4장 <표 19> 탐색 조건  기준: results/track_02/linearrag-new-compsp-pnw0.5-prf0.6sent_{집합}/predictions.json
  gazcompsp         gazcomp(PMI) + 사전 밖 명사의 공백 조각  부록 A <표 38>          기준: linearrag-new-gazcompsp_{집합}
  gazcompsp_llm4b   gazcomp(4B 증류) + 공백 조각                                       기준: linearrag-new-gazcompsp_llm4b_{집합}
  gazcompsp_llm     gazcomp(31B 증류) + 공백 조각                                      기준: linearrag-new-gazcompsp_llm_{집합}
집합: wiki(wiki_ko_v2), admin_single. 색인·사전·추출기는 원래 실행(scripts/explore_compsp/run_compsp_stack_all.py, run_gazcompsp.py, 둘 다 질문을 하나씩 처리)과 같다.
그 두 파일은 import 하면 실험을 실행하므로 추출기 클래스를 글자 그대로 옮겨 적었다.
재현 확인·출력 형식은 run_adjusted.py 와 같다(고치기 전 동작으로 앞 50문항, 상위 5가 다른 문항이 1개를 넘으면 건너뜀).
출력: results/track_02/linkfix_exact/{이름}_{wiki|admin_single}.json, logs/linkfix_exact_explore.json
실행: python scripts/linkfix/run_explore.py"""
import json, math, os, sys, threading, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/law", ROOT / "scripts/linkfix"):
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
import src.track_02.linearrag.engine as E                        # noqa: E402
import fast_pw                                                   # noqa: E402
import link_exact as L                                           # noqa: E402
from src.track_02.common.datasets import load_dataset            # noqa: E402
fast_pw.install()
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))


class CompSpNER(E.KiwiNER):
    """scripts/explore_compsp/run_compsp_stack_all.py 의 CompSpNER (글자 그대로)."""
    def __init__(self):
        super().__init__('comp')

    def _toks_to_ents(self, tokens):
        ents, run = [], []

        def flush():
            if not run: return
            ents.append(''.join(t.form for t in run))
            segs = [[run[0]]]
            for a, b in zip(run, run[1:]):
                if b.start > a.start + a.len: segs.append([b])
                else: segs[-1].append(b)
            if len(segs) > 1:
                ents.extend(''.join(t.form for t in s) for s in segs)
        for t in tokens:
            if t.tag in self.NOUN: run.append(t)
            else: flush(); run.clear()
        flush()
        return E._dedup(ents)


class GazCompSpNER(E.KiwiNER):
    """scripts/explore_compsp/run_gazcompsp.py 의 GazCompSpNER (글자 그대로)."""
    def _gazet_ents(self, sent_text):
        spans = [(end - len(w) + 1, end + 1, w) for end, w in self.auto.iter(sent_text)]
        chosen, cov, last = [], [], -1
        for s, e, w in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
            if s > last:
                chosen.append(w); cov.append((s, e)); last = e - 1
        ents, run = list(chosen), []

        def flush():
            if not run: return
            ents.append("".join(t.form for t in run))
            segs = [[run[0]]]
            for a, b in zip(run, run[1:]):
                if b.start > a.start + a.len: segs.append([b])
                else: segs[-1].append(b)
            if len(segs) > 1:
                ents.extend("".join(t.form for t in g) for g in segs)
        for t in self.kiwi.tokenize(sent_text):
            ts, te = t.start, t.start + t.len
            covered = any(cs < te and ts < ce for cs, ce in cov)
            if t.tag in self.NOUN and not covered:
                run.append(t)
            else:
                flush(); run.clear()
        flush()
        return E._dedup(ents)


GLOSS = {'':      {'wiki_ko_v2': 'data/wiki_ko/glossary.json', 'admin_single': 'data/admin_ko/glossary.json'},
         'llm4b': {'wiki_ko_v2': 'data/wiki_ko/glossary_llm4b_wiki_v2.json', 'admin_single': 'data/admin_ko/glossary_llm4b_single.json'},
         'llm':   {'wiki_ko_v2': 'data/wiki_ko/glossary_llm.json', 'admin_single': 'data/admin_ko/glossary_llm_single.json'}}
RES = ROOT / "results/track_02"
OUT = RES / "linkfix_exact"; OUT.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "logs/linkfix_exact_explore.json"
GATE_N = 50
SETS = [("wiki", "wiki_ko_v2"), ("admin_single", "admin_single")]
CONFIGS = [("compsp-adj", "linearrag-new-compsp-pnw0.5-prf0.6sent", None), ("gazcompsp", "linearrag-new-gazcompsp", ""),
           ("gazcompsp_llm4b", "linearrag-new-gazcompsp_llm4b", "llm4b"), ("gazcompsp_llm", "linearrag-new-gazcompsp_llm", "llm")]


def build(name, tag, ds):
    if name == "compsp-adj":
        rag = E.LinearRAG(ds, 'comp', pnw=0.5, prf_beta=0.6, prf_sent=True)
        rag.ner, rag.extract = CompSpNER(), 'compsp'
        rag.cdir = E.CACHE / f'linrag_compsp_{ds}'
        return rag
    gpath = str(ROOT / GLOSS[tag][ds])
    rag = E.LinearRAG(ds, 'gazcomp', glossary_path=gpath, tag=('llm4bv2' if tag == 'llm4b' and ds == 'wiki_ko_v2' else tag))
    words = [g['word'] for g in json.load(open(gpath, encoding='utf-8'))]
    rag.ner = GazCompSpNER('gazcomp', glossary=words)
    rag.extract = f'gazcompsp_{tag}' if tag else 'gazcompsp'
    rag.cdir = E.CACHE / f'linrag_{rag.extract}_{ds}'
    return rag


def mcn(a, b):
    x = sum(1 for i, j in zip(a, b) if i and not j); y = sum(1 for i, j in zip(a, b) if j and not i); m = x + y
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, k) for k in range(min(x, y) + 1)) / 2 ** m)
    return x, y, p


report = json.load(open(LOG, encoding="utf-8")) if LOG.exists() else {}
for st, ds in SETS:
    P, Q = load_dataset(ds)
    for name, fold, tag in CONFIGS:
        key = f"{name}_{st}"
        if (OUT / f"{key}.json").exists():
            print(f"[exact-explore] {key}: 이미 있음, 건너뜀", flush=True); continue
        rpath = RES / f"{fold}_{ds}" / "predictions.json"
        ref = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in json.load(open(rpath, encoding="utf-8"))}
        assert set(ref) == {str(q["id"]) for q in Q}, (key, len(ref), len(Q))
        L.uninstall(); fast_pw.install()
        t0 = time.time()
        rag = build(name, tag, ds)
        assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다(새로 만들지 않는다): {rag.cdir}"
        rag.index(P)
        e_before = rag.g.ecount()
        gate = [str(q["id"]) for q in Q[:GATE_N] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != ref[str(q["id"])]]
        print(f"[exact-explore] {key}: 재현 확인 앞 {GATE_N}문항 중 다른 문항 {len(gate)} {gate} ({time.time() - t0:.0f}s)", flush=True)
        if len(gate) > 1:
            report[key] = {"재현확인_다른문항": gate, "기준": str(rpath.relative_to(ROOT)), "상태": "건너뜀(원래 동작이 기준과 다름)"}
            json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[exact-explore] {key}: 원래 동작이 기준과 다르다 — 건너뜀", flush=True)
            del rag; continue
        L.STATS.clear(); L.install()
        rag._build_graph()
        e_after = rag.g.ecount()
        t1 = time.time(); rets = {}
        for k, q in enumerate(Q):
            rets[str(q["id"])] = [str(x) for x in rag.retrieve_one(q["question"])][:5]
            if (k + 1) % 200 == 0:
                print(f"  {key} {k + 1}/{len(Q)} ({time.time() - t1:.0f}s)", flush=True)
        tq = time.time() - t1
        again = [str(q["id"]) for q in Q[:10] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != rets[str(q["id"])]]
        has_r5 = st != "wiki"
        sup = {str(q["id"]): set(map(str, q.get("supporting") or [])) for q in Q}
        items = []
        for q in Q:
            i = str(q["id"]); it = {"id": i, "retrieved": rets[i], "before": ref[i]}
            if has_r5:
                it["r5"] = int(sup[i] <= set(rets[i])); it["r5_before"] = int(sup[i] <= set(ref[i]))
            items.append(it)
        out = {"system": f"linearrag-new-{name}", "corpus": st, "dataset": st, "n": len(items), "reference": str(rpath.relative_to(ROOT)),
               "method": "link_exact(추출 기록으로만 대응, 공유 문서 137.5 완전 일치), 작업자 1", "top5_changed": sum(rets[i] != ref[i] for i in rets)}
        if has_r5:
            new = [x["r5"] for x in items]; old = [x["r5_before"] for x in items]; x, y, p = mcn(new, old)
            out.update({"r5": round(sum(new) / len(items), 4), "r5_before": round(sum(old) / len(items), 4), "won": x, "lost": y, "p": round(p, 5)})
            print(f"[exact-explore] {name} {st}: R@5 {sum(old) / len(items):.3f} → {sum(new) / len(items):.3f} (수정만 {x} / 원래만 {y}, p={p:.4f})", flush=True)
        else:
            print(f"[exact-explore] {name} {st}: 상위 5가 바뀐 문항 {out['top5_changed']}/{len(items)} (R@5 없음)", flush=True)
        json.dump({**out, "items": items}, open(OUT / f"{key}.json", "w", encoding="utf-8"), ensure_ascii=False)
        report[key] = {**{k: v for k, v in out.items() if k not in ("method",)}, "재현확인_다른문항": gate, "문서엔티티끈_원래": e_before,
                       "문서엔티티끈_수정": e_after, "검색초": round(tq, 1), "끝에_다시계산_다른문항(앞10)": again, "규칙_통계": dict(L.STATS)}
        json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        del rag
print("[exact-explore] 끝", flush=True)
