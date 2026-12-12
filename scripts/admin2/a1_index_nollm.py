# [admin2] scripts/finlaw/f1_index_nollm.py 를 행정문서 새 다중 도약 집합(admin2_full, 11,072문단)으로 옮긴 것(2026-12-11, 공유 문서 115·116절). 계산은 같고 코퍼스·사전 경로·출력 이름만 바꿨다.
"""admin2 LLM을 쓰지 않는 색인. 원래 설명(금융·법률 판): scripts/law/l1_index_nollm.py 와 같고 코퍼스만 바꾼다.
LinearRAG nnp·noun·comp·compsp 색인과 Vanilla RAG 문서 임베딩(emb_{코퍼스}.npy)을 만든다. engine.py 는 고치지 않는다.
comp + 검색 조정(pnw0.5, PRF 0.6 문장)은 comp 색인을 그대로 쓴다. gazcomp 는 사전을 만든 뒤 f1_index_gaz.py 로.
코퍼스: finlaw_full(다중 도약 10,598문단, finlaw_hard 도 이 색인) | finlaw_single(단일 도약 10,300문단)
비용 기록 → cache/track_02/finlaw_index_cost_{코퍼스}.json
실행: python scripts/finlaw/f1_index_nollm.py finlaw_full
GPU(bge-m3), CPU 스레드 4개 제한, 여유 메모리 6GB 미만이면 멈춘다."""
import json, os, shutil, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import torch
torch.set_num_threads(4)


def guard():
    while True:
        avail = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
        if avail < 6000:
            print(f'[중단] 여유 메모리 {avail}MB', flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=guard, daemon=True).start()
import src.track_02.linearrag.engine as E          # noqa: E402
LOG = []
_real, _inst = E.Embedder, {}


def _single(*a, **k):
    if 'e' not in _inst:
        e = _real(*a, **k); enc = e.encode

        def timed(texts, *aa, **kk):
            t0 = time.time(); v = enc(texts, *aa, **kk)
            n = 1 if isinstance(texts, str) else len(texts)
            if n > 1:
                LOG.append({"items": n, "seconds": round(time.time() - t0, 1), "chars": sum(map(len, texts))})
            return v
        e.encode = timed; _inst['e'] = e
    return _inst['e']


E.Embedder = _single


class CompSpNER(E.KiwiNER):
    """scripts/explore_compsp/run_compsp.py 의 CompSpNER 를 글자 그대로 옮긴 것.
    (2026-12-08: 처음에는 그 파일을 import 했는데, 그 파일은 모듈 수준에서 행정문서 compsp 실험을 실행하므로 옮겨 적었다.)"""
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


from src.track_02.common.datasets import load_dataset   # noqa: E402
DS = sys.argv[1]; assert DS == "admin2_full", DS
passages, _ = load_dataset(DS)
CF = E.CACHE / f"admin2_index_cost_{DS}.json"
cost = json.load(open(CF, encoding="utf-8")) if CF.exists() else {"dataset": DS, "documents": len(passages), "device": None, "torch_threads": torch.get_num_threads(), "runs": []}
done_modes = {r["cache"].replace("linrag_", "").replace(f"_{DS}", "") for r in cost["runs"]}
for mode in ("comp", "compsp", "noun", "nnp"):
    if mode in done_modes:
        print(f"[admin2-index] {DS} {mode}: 이미 기록됨, 건너뜀", flush=True)
        continue
    rag = E.LinearRAG(DS, "comp" if mode == "compsp" else mode)
    if mode == "compsp":
        rag.ner, rag.extract = CompSpNER(), "compsp"
        rag.cdir = E.CACHE / f"linrag_compsp_{DS}"; rag.cdir.mkdir(parents=True, exist_ok=True)
        if not (rag.cdir / "sent_emb.npy").exists():
            shutil.copy(E.CACHE / f"linrag_comp_{DS}" / "sent_emb.npy", rag.cdir / "sent_emb.npy")
    before = len(LOG); t0 = time.time()
    rag.index(passages)
    total = time.time() - t0
    if mode == "compsp":
        comp_s = [s for s, _ in json.load(open(E.CACHE / f"linrag_comp_{DS}" / "ner.json", encoding="utf-8"))["s2e"]]
        assert rag.sentences == comp_s, "문장 목록이 comp와 다름"
    emb = LOG[before:]
    cost["device"] = _inst["e"].device
    r = {"system": {"nnp": "nnp", "noun": "noun", "comp": "comp (comp + dense0.5 + PRF(문장)도 이 색인)", "compsp": "compsp(탐색)"}[mode],
         "cache": rag.cdir.name, "entities": len(rag.entities), "sentences": len(rag.sentences),
         "graph_vertices": rag.g.vcount(), "graph_edges": rag.g.ecount(), "index_seconds_total": round(total, 1),
         "embedding_calls": emb, "embedding_seconds": round(sum(x["seconds"] for x in emb), 1),
         "non_embedding_seconds(Kiwi 추출·그래프)": round(total - sum(x["seconds"] for x in emb), 1),
         "note": f"문서 임베딩은 첫 실행(comp)에서 만들어 emb_{DS}.npy 로 공유(Vanilla RAG도 같은 파일). compsp 의 문장 임베딩은 comp 것을 복사(문장 목록 같음)."}
    cost["runs"].append(r)
    print(f"[admin2-index] {DS} {mode}: 엔티티 {r['entities']:,} 문장 {r['sentences']:,} 그래프 V={r['graph_vertices']:,} E={r['graph_edges']:,} "
          f"전체 {total:.0f}s (임베딩 {r['embedding_seconds']:.0f}s: " + ", ".join(f"{x['items']:,}개 {x['seconds']:.0f}s" for x in emb) + ")", flush=True)
    json.dump(cost, open(CF, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    del rag
print(f"[admin2-index] {DS} 끝", flush=True)
