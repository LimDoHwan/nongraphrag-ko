"""admin2 증류 사전(4B·31B) 만들기 (2026-12-11, 공유 문서 115.4-3, 116절).
통계 사전(gazcomp PMI)은 원천 문서 풀이 바뀌지 않았으므로 행정문서 원래 사전 data/admin_ko/glossary.json 을 그대로 쓴다(이 스크립트는 만들지 않음).
증류 사전은 원고와 같은 방식(검색 코퍼스의 OpenIE 결과, nerre, df ≥ 2, 행정문서 규칙: 목록 꼴 항목은 str() 로 한 낱말, 20자 넘는 낱말 제외 — 공유 문서 89절,
scripts/finlaw/f1_glossary.py 의 distill 과 같은 코드)으로 새 코퍼스 admin2_full(11,072문단)의 추출에서 다시 만든다.
  llm4b  : cache/track_02/openie_4b_admin2_full/openie → data/admin_ko/glossary_llm4b_full2.json
  llm31b : cache/track_02/hipporag2_admin2_full/openie → data/admin_ko/glossary_llm_full2.json
점검: 같은 규칙으로 원래 추출(openie_4b_admin_full)에서 원래 사전 data/admin_ko/glossary_llm4b_full.json 이 (낱말, df) 그대로 나오는지 먼저 확인한다.
실행: python scripts/admin2/a1_glossary.py llm4b"""
import json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset   # noqa: E402
from src.track_02.data.distill_glossary import load_openie, valid   # noqa: E402
D = ROOT / "data/admin_ko"; C = ROOT / "cache/track_02"


def distill(docs, mode="nerre", min_df=2, max_len=20):
    """scripts/finlaw/f1_glossary.py 의 distill 과 같다(행정문서 증류 사전을 그대로 다시 만드는 규칙)."""
    cnt = Counter()
    for d in docs:
        cnt.update(e if isinstance(e, str) else str(e) for e in d["named_entities"])
        if mode == "nerre":
            cnt.update(x for t in d["triples"] for x in (t[0], t[2]))
    items = [{"word": w, "df": c} for w, c in cnt.items() if c >= min_df and valid(w) and len(w) <= max_len]
    return sorted(items, key=lambda x: -x["df"])


which = sys.argv[1]; assert which in ("llm4b", "llm31b")
if which == "llm4b":   # 규칙 점검(원래 사전 재현)
    old = {x["word"]: x["df"] for x in json.load(open(D / "glossary_llm4b_full.json", encoding="utf-8"))}
    new = {x["word"]: x["df"] for x in distill(load_openie(C / "openie_4b_admin_full" / "openie"))}
    print(f"[점검] 원래 4B 추출로 다시 만든 사전 {len(new):,} 대 원래 사전 {len(old):,}: (낱말, df) {'같음' if new == old else '다름'}"
          + ("" if new == old else f" — 원래에만 {len(set(old) - set(new))}, 새로만 {len(set(new) - set(old))}, df 다름 {sum(old[w] != new[w] for w in set(old) & set(new))}"), flush=True)
ps, _ = load_dataset("admin2_full")
src = {"llm4b": C / "openie_4b_admin2_full" / "openie", "llm31b": C / "hipporag2_admin2_full" / "openie"}[which]
docs = load_openie(src); assert len(docs) == len(ps), f"추출이 덜 끝났다: {len(docs)}/{len(ps)}"
g = distill(docs, "nerre")
out = D / {"llm4b": "glossary_llm4b_full2.json", "llm31b": "glossary_llm_full2.json"}[which]
assert not out.exists(), f"이미 있다: {out}"
json.dump(g, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
base = {"llm4b": "glossary_llm4b_full.json", "llm31b": "glossary_llm_full.json"}[which]
ob = {x["word"] for x in json.load(open(D / base, encoding="utf-8"))}
print(f"증류 사전 {which} admin2_full {len(g):,}개 → {out.name} (원래 {base} {len(ob):,}개, 새로 생긴 낱말 {len({x['word'] for x in g} - ob):,}). "
      "상위: " + ", ".join(f"{x['word']}({x['df']})" for x in g[:10]), flush=True)
