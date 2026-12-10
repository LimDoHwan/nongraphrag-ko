"""금융·법률(151) 사전 만들기 (2026-12-09, 공유 문서 86.4-3). scripts/law/l1_glossary.py 와 같은 계산, 풀·코퍼스만 바꾼다.
  pmi            : 통계 사전(gazcomp PMI). src/track_02/data/build_glossary.py 의 계산(연속 명사 run, 인접 bigram NPMI 최소값, df ≥ 5, NPMI ≥ 0.3).
                   구축 풀 = 151 전체 문단 126,160개(정답 문단 포함, 행정문서의 "원천 문서 풀"에 대응). 원본 zip 은 읽기만 한다.
                   → data/finlaw_ko/glossary.json, npmi_bigrams.json (세 집합 공용, 행정문서와 같음)
  llm4b | llm31b : 증류 사전(nerre, df ≥ 2, 행정문서 사전을 그대로 다시 만드는 규칙 — 아래 distill 참고). 재료 = 그 검색 코퍼스의 OpenIE 결과(행정문서와 같이 코퍼스별).
                   → data/finlaw_ko/glossary_llm4b_{full,single}.json, glossary_llm_{full,single}.json (finlaw_hard 는 full 것을 쓴다)
실행: python scripts/finlaw/f1_glossary.py pmi
      python scripts/finlaw/f1_glossary.py llm4b finlaw_full"""
# [공개본] 실험 작업본에서 바꾼 곳: 원천 데이터 위치를 data/finlaw_ko/raw/ 로
import json, math, os, sys, time, zipfile
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset   # noqa: E402
D = ROOT / "data/finlaw_ko"
RAW = str(ROOT / "data/finlaw_ko/raw/01-1.정식개방데이터")   # AI 허브 71610 원천(README 9절)


def load151_paragraphs():
    """원고 쪽 tools/multi151/build_full.py 의 load151() 에서 문단 부분만 옮김(그 파일은 모듈 수준에서 폴더를 만들므로 불러오지 않는다)."""
    P = {}
    for dp, dn, fn in os.walk(RAW):
        for f in sorted(fn):
            if not f.endswith(".zip") or "라벨링" not in dp:
                continue
            z = zipfile.ZipFile(os.path.join(dp, f))
            for i in z.infolist():
                if i.is_dir():
                    continue
                o = json.loads(z.read(i).decode("utf-8-sig"))
                for d in o["data"]:
                    for p in d["paragraphs"]:
                        P[str(p["context_id"])] = p["context"]
    return P


which = sys.argv[1]
if which == "pmi":
    from kiwipiepy import Kiwi
    from src.track_02.data.build_glossary import noun_runs, _NOUN
    for f in ("glossary.json", "npmi_bigrams.json"):
        assert not (D / f).exists(), f"이미 있다: {f}"
    MIN_DF, NPMI = 5, 0.3
    t0 = time.time(); P = load151_paragraphs()
    print(f"151 전체 문단 {len(P):,} ({time.time() - t0:.0f}s)", flush=True)
    assert len(P) == 126160, len(P)
    for ds in ("finlaw_full", "finlaw_single"):
        ps, qs = load_dataset(ds)
        assert all(P[p["id"]] == p["text"] for p in ps), f"{ds} 코퍼스 본문과 풀 본문이 다르다"
        gold = {d for q in qs for d in q["supporting"]}
        print(f"  {ds}: 코퍼스 {len(ps):,}문단 모두 풀에 같은 본문으로 있음, 정답 문단 {len(gold):,}개 포함(빼지 않음)", flush=True)
    pool = [P[k] for k in sorted(P)]
    kiwi = Kiwi(num_workers=4); uni, big, comp_df, comp_parts = Counter(), Counter(), Counter(), {}   # 형태소 분석 스레드 4개(결과는 1개와 같다)
    n_uni = n_big = 0; t0 = time.time()
    for i, toks in enumerate(kiwi.tokenize(pool)):          # 여러 문단을 넘기면 순서대로 돌려준다
        nouns = [t.form for t in toks if t.tag in _NOUN]
        for w in nouns:
            uni[w] += 1
        n_uni += len(nouns)
        doc_comps = set()
        for r in noun_runs(toks):
            for a, b in zip(r, r[1:]):
                big[(a, b)] += 1; n_big += 1
            j = "".join(r); doc_comps.add(j); comp_parts[j] = r
        for j in doc_comps:
            comp_df[j] += 1
        if (i + 1) % 10000 == 0:
            print(f"  형태소 분석 {i + 1:,}/{len(pool):,} ({time.time() - t0:.0f}s)", flush=True)

    def npmi(a, b):
        c = big[(a, b)]
        if c == 0:
            return -1.0
        p_ab = c / n_big; p_a, p_b = uni[a] / n_uni, uni[b] / n_uni
        return math.log(p_ab / (p_a * p_b)) / (-math.log(p_ab))
    glossary = []
    for j, df in comp_df.items():
        if df < MIN_DF:
            continue
        parts = comp_parts[j]; mn = min(npmi(a, b) for a, b in zip(parts, parts[1:]))
        if mn >= NPMI:
            glossary.append({"word": j, "df": df, "npmi": round(mn, 3), "n_parts": len(parts)})
    glossary.sort(key=lambda x: (-x["df"]))
    json.dump(glossary, open(D / "glossary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({f"{a}\t{b}": round(npmi(a, b), 3) for (a, b), c in big.items() if c >= MIN_DF}, open(D / "npmi_bigrams.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"통계 사전 {len(glossary):,}개 ({time.time() - t0:.0f}s). 상위: " + ", ".join(f"{g['word']}({g['df']})" for g in glossary[:15]), flush=True)
else:
    from src.track_02.data.distill_glossary import load_openie, valid

    def distill(docs, mode="nerre", min_df=2, max_len=20):
        """행정문서 증류 사전과 같은 규칙(2026-12-09 재현 확인). distill_glossary.distill 과 같되 두 가지가 다르다:
        (1) 4B 가 named_entities 안에 목록·사전 꼴을 넣은 항목은 str() 로 찍힌 모양 그대로 한 낱말로 센다(예: "['경기도']").
        (2) 20자가 넘는 낱말은 뺀다.
        이 규칙으로 openie_4b_admin_full·admin_single 에서 data/admin_ko/glossary_llm4b_full.json·_single.json 을 (낱말, df) 까지 그대로 다시 만든다.
        31B 사전(glossary_llm_full·_single)은 같은 규칙으로 차이 1~5개(사전을 만든 뒤 추출 캐시가 조금 바뀐 것으로 봄). 공유 문서 89절."""
        from collections import Counter as _C
        cnt = _C()
        for d in docs:
            cnt.update(e if isinstance(e, str) else str(e) for e in d["named_entities"])
            if mode == "nerre":
                cnt.update(x for t in d["triples"] for x in (t[0], t[2]))
        items = [{"word": w, "df": c} for w, c in cnt.items() if c >= min_df and valid(w) and len(w) <= max_len]
        return sorted(items, key=lambda x: -x["df"])
    ds = sys.argv[2]; assert ds in ("finlaw_full", "finlaw_single"), ds
    ps, _ = load_dataset(ds)
    src = {"llm4b": ROOT / f"cache/track_02/openie_4b_{ds}/openie", "llm31b": ROOT / f"cache/track_02/hipporag2_{ds}/openie"}[which]
    docs = load_openie(src); assert len(docs) == len(ps), f"추출이 덜 끝났다: {len(docs)}/{len(ps)}"
    g = distill(docs, "nerre")
    out = D / {"llm4b": f"glossary_llm4b_{ds.split('_')[1]}.json", "llm31b": f"glossary_llm_{ds.split('_')[1]}.json"}[which]
    assert not out.exists(), f"이미 있다: {out}"
    json.dump(g, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"증류 사전 {which} {ds} {len(g):,}개 → {out.name}. 상위: " + ", ".join(f"{x['word']}({x['df']})" for x in g[:15]), flush=True)
