"""65절에서 미리 정한 점검: LLM 추출이 사건번호를 실제로 엔티티로 뽑았는가 (2026-12-08, 파일만 읽음).
- 사건번호 꼴 엔티티가 있는 문서 수
- 코퍼스 안의 인용 쌍(A의 [참조판례]에 B의 사건번호) 가운데 A와 B가 같은 사건번호 엔티티를 공유하는 비율(그래프에서 이어지는가)
- 원고 표 23과 같은 연결성 지표(관계 그래프의 문서–엔티티 끈 기준)
실행: python scripts/law/l1_casenum_check.py 4b   (31b 는 31B 추출 뒤)"""
import json, re, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.graphrag.hipporag2 import paths, norm_ent   # noqa: E402
model = sys.argv[1]; _, _, oe = paths("law_full", "4b" if model == "4b" else "")
chunks = json.load(open(ROOT / "data/law_ko/chunks_law.json", encoding="utf-8"))
CASE = re.compile(r"(\d{2,4})\s?([가-힣]{1,4})\s?(\d{1,7})")
key = lambda s: "".join(CASE.search(s).groups()) if CASE.search(s) else None   # noqa: E731
ents = []
for i in range(len(chunks)):
    d = json.load(open(oe / f"{i}.json", encoding="utf-8"))
    es = {norm_ent(e) for e in d["named_entities"]} | {norm_ent(t[0]) for t in d["triples"] if len(t) == 3} | {norm_ent(t[2]) for t in d["triples"] if len(t) == 3}
    ents.append({e for e in es if e})
casek = [{key(e) for e in es if key(e) and re.fullmatch(r"\s*\d{2,4}\s?[가-힣]{1,4}\s?\d{1,7}\s*", e)} for es in ents]
by_no = {re.sub(r"\s", "", c["case_no"]): i for i, c in enumerate(chunks)}
# 참조판례 부분: 본문에 꼬리표가 없으므로(2026-12-08 꼬리표 제거) 원천의 참조판례 필드(cases_eligible.json 의 ref_raw)를 쓴다
ref = {x["id"]: x["ref_raw"] for x in json.load(open(ROOT / "data/law_ko/cases_eligible.json", encoding="utf-8"))}
pairs = []
for i, c in enumerate(chunks):
    t = ref.get(str(c["passage_id"])) or ""
    for a, b, d in CASE.findall(t):
        k = f"{a}{b}{d}"
        if k in by_no and by_no[k] != i:
            pairs.append((i, by_no[k], k))
own = sum(re.sub(r"\s", "", c["case_no"]) in casek[i] for i, c in enumerate(chunks))
share = sum(k in casek[a] and k in casek[b] for a, b, k in pairs)
print(f"[{model}] 사건번호 꼴 엔티티가 있는 문서 {sum(bool(s) for s in casek):,}/{len(chunks):,}, 자기 사건번호를 엔티티로 뽑은 문서 {own:,}")
print(f"[{model}] 코퍼스 안 인용 쌍 {len(pairs):,}개 가운데 A와 B가 그 사건번호 엔티티를 함께 가진 쌍 {share:,}개 ({share / len(pairs):.1%})")
# 연결성(문서–엔티티 끈 = 문서에서 나온 엔티티, 관계 그래프의 ent_passages 와 같은 기준)
df = Counter(e for es in ents for e in es); n = len(chunks)
bridge = {e for e, c in df.items() if c >= 2}; edges = sum(df.values()); hub = sum(c for c in df.values() if c >= 0.05 * n)
iso = sum(1 for es in ents if not (es & bridge))
print(f"[{model}] 고유 엔티티 {len(df):,}, 다리 엔티티 {len(bridge):,}, 허브 끈 비율 {hub / edges:.1%}, 다리 없는 문서 {iso / n:.1%}, 문서당 엔티티 {edges / n:.2f}")
