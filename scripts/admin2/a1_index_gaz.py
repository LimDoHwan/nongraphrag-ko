# [admin2] scripts/finlaw/f1_index_gaz.py 를 행정문서 새 다중 도약 집합(admin2_full, 11,072문단)으로 옮긴 것(2026-12-11, 공유 문서 115·116절). 계산은 같고 코퍼스·사전 경로·출력 이름만 바꿨다.
"""admin2 gazcomp 색인. 원래 설명(금융·법률 판): scripts/law/l1_index_gaz.py 와 같고 코퍼스·사전 경로만 바꾼다.
  pmi   : gazcomp(통계 사전)        사전 data/finlaw_ko/glossary.json (세 집합 공용),           캐시 linrag_gazcomp_{코퍼스}
  llm4b : gazcomp(4B 증류 NER+RE)    사전 data/finlaw_ko/glossary_llm4b_{full|single}.json,    캐시 linrag_gazcomp_llm4b_{코퍼스}
  llm31b: gazcomp(31B 증류 NER+RE)   사전 data/finlaw_ko/glossary_llm_{full|single}.json,      캐시 linrag_gazcomp_llm_{코퍼스}
GPU(bge-m3), CPU 스레드 4개, 여유 메모리 6GB 미만이면 멈춘다. 비용 기록은 cache/track_02/finlaw_index_cost_{코퍼스}.json 에 이어 적는다.
실행: python scripts/finlaw/f1_index_gaz.py finlaw_full pmi"""
import json, os, sys, threading, time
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
LOG = []; _real, _inst = E.Embedder, {}


def _single(*a, **k):
    if 'e' not in _inst:
        e = _real(*a, **k); enc = e.encode

        def timed(texts, *aa, **kk):
            t0 = time.time(); v = enc(texts, *aa, **kk)
            if not isinstance(texts, str) and len(texts) > 1:
                LOG.append({"items": len(texts), "seconds": round(time.time() - t0, 1)})
            return v
        e.encode = timed; _inst['e'] = e
    return _inst['e']


E.Embedder = _single
from src.track_02.common.datasets import load_dataset   # noqa: E402
DS = sys.argv[1]; assert DS == "admin2_full", DS
K = DS.split("_")[1]
CFG = {"pmi": ("data/admin_ko/glossary.json", "", "gazcomp(통계 사전, 행정문서 원래 사전 그대로)"), "llm4b": ("data/admin_ko/glossary_llm4b_full2.json", "llm4b", "gazcomp(4B 증류 NER+RE)"),
       "llm31b": ("data/admin_ko/glossary_llm_full2.json", "llm", "gazcomp(31B 증류 NER+RE)")}
passages, _ = load_dataset(DS)
CF = E.CACHE / f"admin2_index_cost_{DS}.json"; cost = json.load(open(CF, encoding="utf-8"))
for m in sys.argv[2:]:
    gpath, tag, name = CFG[m]
    rag = E.LinearRAG(DS, "gazcomp", glossary_path=str(ROOT / gpath), tag=tag)
    before = len(LOG); t0 = time.time(); rag.index(passages); total = time.time() - t0; emb = LOG[before:]
    r = {"system": name, "cache": rag.cdir.name, "glossary": gpath, "glossary_size": len(json.load(open(ROOT / gpath, encoding="utf-8"))),
         "entities": len(rag.entities), "sentences": len(rag.sentences), "graph_vertices": rag.g.vcount(), "graph_edges": rag.g.ecount(),
         "index_seconds_total": round(total, 1), "embedding_calls": emb, "embedding_seconds": round(sum(x["seconds"] for x in emb), 1),
         "non_embedding_seconds(Kiwi 추출·그래프)": round(total - sum(x["seconds"] for x in emb), 1)}
    cost["runs"] = [x for x in cost["runs"] if x["cache"] != r["cache"]] + [r]
    json.dump(cost, open(CF, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[admin2-index] {DS} {name}: 사전 {r['glossary_size']:,} 엔티티 {r['entities']:,} 문장 {r['sentences']:,} 그래프 E={r['graph_edges']:,} 전체 {total:.0f}s (임베딩 {r['embedding_seconds']:.0f}s)", flush=True)
    del rag
