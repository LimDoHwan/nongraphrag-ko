"""67절 (2)의 대조 조건: 관계 그래프에서 사건번호 엔티티만 지운 판 (2026-12-08).
추출 결과(openie)에서 사건번호 꼴 엔티티(공백을 빼고 '숫자 2~4자 + 한글 1~4자 + 숫자 1~7자'와 전부 일치)를 named_entities 에서 지우고,
주어나 목적어가 사건번호인 트리플을 지운 사본을 만든 뒤, 같은 함수(hipporag2.build_graph_and_embeddings)로 그래프를 다시 만든다.
  4b : openie_4b_law_full → openie_4bnocase_law_full, 그래프 hipporag2_4bnocase_law_full
  31b: hipporag2_law_full/openie → openie_31bnocase_law_full, 그래프 hipporag2_31bnocase_law_full
증류 사전은 숫자가 든 낱말을 규칙상 빼므로(distill_glossary.valid) 사건번호가 처음부터 없다 — 대조 조건이 주 조건과 같다.
실행: OPENBLAS_NUM_THREADS=4 python scripts/law/l1_nocase.py 4b"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
import json, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import torch                                                   # noqa: E402
torch.set_num_threads(4)
import src.track_02.graphrag.hipporag2 as H                   # noqa: E402
CASE = re.compile(r"\d{2,4}[가-힣]{1,4}\d{1,7}")
isc = lambda e: isinstance(e, str) and bool(CASE.fullmatch(re.sub(r"\s", "", e)))   # noqa: E731
model = sys.argv[1]; C = ROOT / "cache/track_02"
src = {"4b": C / "openie_4b_law_full/openie", "31b": C / "hipporag2_law_full/openie"}[model]
v = f"{model}nocase"; oe = C / f"openie_{v}_law_full/openie"; gc = C / f"hipporag2_{v}_law_full"
chunks = json.load(open(ROOT / "data/law_ko/chunks_law.json", encoding="utf-8"))
assert len(list(src.glob("*.json"))) == len(chunks), "추출이 덜 끝났다"
oe.mkdir(parents=True, exist_ok=True); ne = nt = 0
for i in range(len(chunks)):
    d = json.load(open(src / f"{i}.json", encoding="utf-8"))
    e2 = [e for e in d["named_entities"] if not isc(e)]; t2 = [t for t in d["triples"] if not (isc(t[0]) or isc(t[2]))]
    ne += len(d["named_entities"]) - len(e2); nt += len(d["triples"]) - len(t2)
    json.dump({"named_entities": e2, "triples": t2}, open(oe / f"{i}.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"[nocase] {model}: 지운 엔티티 {ne:,}, 지운 트리플 {nt:,}", flush=True)
_paths = H.paths
H.paths = lambda ds, variant="": (gc, ROOT / "results/track_02" / f"graphrag-{v}_{ds}", oe) if variant == v else _paths(ds, variant)
H.load_pp = lambda ds: ([c["text"] for c in chunks], [str(c["passage_id"]) for c in chunks], [])
gc.mkdir(parents=True, exist_ok=True); t0 = time.time()
g, ent_list, _, facts, *_ = H.build_graph_and_embeddings("law_full", v)
print(f"[nocase] {model}: 엔티티 {len(ent_list):,} 트리플 {len(facts):,} 그래프 V={g.vcount():,} E={g.ecount():,} {time.time() - t0:.0f}s", flush=True)
