"""법률 코퍼스 사전 만들기 (2026-12-08). 두 평가 집합(다중 도약 424, 단일 도약)이 정해진 뒤에 한다.
행정문서와 같은 규칙(공유 문서 955행 부근의 정정 기록 참고):
  - 통계 사전(gazcomp PMI): src/track_02/data/build_glossary.py 의 계산을 그대로 옮김(연속 명사 run, 인접 bigram NPMI 최소값, df ≥ 5, NPMI ≥ 0.3).
    구축 풀 = 원천 데이터의 민사 판례 전부(학습 + 검증 15,286건)를 코퍼스와 같은 본문 꼴(사건 표시 + 판시사항 + 판결요지 + 참조판례, 꼬리표 없음)로 만든 것.
    평가 집합의 정답 문서는 빼지 않는다(2026-12-08 사용자 조정: 행정문서와 똑같이). 행정문서는 원천 문서 풀 75,917건(학습 63,932 + 검증 11,985)에서
    예비실험 240문항의 정답 문서 326건만 뺐고(75,539건), 평가 집합(full·hard·single)의 정답 문서 852건 가운데 845건이 풀에 들었다.
    법률에는 예비실험 질문이 없으므로 뺄 것이 없다. (처음에는 두 평가 집합의 정답 문서 1,087건을 뺀 코퍼스 10,277건으로 만들었다가 이 조정으로 버렸다.)
  - 증류 사전(gazcomp 4B/31B 증류 NER+RE): src/track_02/data/distill_glossary.distill(mode="nerre", df ≥ 2) 그대로.
    구축 자료 = 코퍼스 전체의 OpenIE 결과(정답 문서 포함). 행정문서도 같다. 숫자가 든 낱말은 규칙상 빠진다(사건번호 포함).
산출: data/law_ko/glossary.json, npmi_bigrams.json, glossary_llm4b.json (31B 는 추출 뒤 glossary_llm.json)
실행: python scripts/law/l1_glossary.py pmi | llm4b | llm31b"""
# [공개본] 실험 작업본에서 바꾼 곳: 보고용 정답 문서 집계를 공개하지 않은 처음 판 424문항 대신 다중 도약 422문항으로(사전은 같음)
import json, math, sys, time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
D = ROOT / "data/law_ko"
which = sys.argv[1]
chunks = json.load(open(D / "chunks_law.json", encoding="utf-8"))
gold = {d for q in json.load(open(D / "questions_law_multi.json", encoding="utf-8")) for d in q["docs"]} | \
       {d for q in json.load(open(D / "questions_law_single.json", encoding="utf-8")) for d in q["docs"]}   # 보고용(빼지 않음)


def civil_pool():
    """원천 민사 판례 전부를 코퍼스와 같은 본문 꼴로(scripts/law/l0_corpus_nolabel.body 와 같은 규칙, 길이 조건 없음, 꼬리표 없음)."""
    sys.path.insert(0, str(ROOT / "scripts/law"))
    from l0_corpus_nolabel import body, raw_cases
    return {k: body(d) for k, d in raw_cases().items()}


if which == "pmi":
    from kiwipiepy import Kiwi
    from src.track_02.data.build_glossary import noun_runs, _NOUN
    MIN_DF, NPMI = 5, 0.3
    cp = civil_pool(); corpus = {str(c["passage_id"]): c["text"] for c in chunks}
    assert all(cp[k] == v for k, v in corpus.items()), "코퍼스 본문과 풀 본문의 꼴이 다르다"
    pool = [{"text": t} for _, t in sorted(cp.items())]
    print(f"구축 풀 {len(pool):,}(원천 민사 판례 전부). 코퍼스 {len(corpus):,}건 모두 포함, 두 평가 집합의 정답 문서 {len(gold):,}건 모두 포함(빼지 않음)", flush=True)
    kiwi = Kiwi(); uni, big, comp_df, comp_parts = Counter(), Counter(), Counter(), {}
    n_uni = n_big = 0; t0 = time.time()
    for i, d in enumerate(pool):
        toks = kiwi.tokenize(d["text"])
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
    from src.track_02.data.distill_glossary import distill, load_openie
    src = {"llm4b": ROOT / "cache/track_02/openie_4b_law_full/openie", "llm31b": ROOT / "cache/track_02/hipporag2_law_full/openie"}[which]
    docs = load_openie(src); assert len(docs) == len(chunks), f"추출이 덜 끝났다: {len(docs)}"
    g = distill(docs, "nerre")
    out = D / {"llm4b": "glossary_llm4b.json", "llm31b": "glossary_llm.json"}[which]
    json.dump(g, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"증류 사전 {which} {len(g):,}개 → {out.name}. 상위: " + ", ".join(f"{x['word']}({x['df']})" for x in g[:15]), flush=True)
