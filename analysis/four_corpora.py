"""네 코퍼스(위키, 행정문서, 금융·법률, 판례)의 다중 도약 집합에서, 밀집 검색 대비
'정답 문서를 모두 찾음'을 새로 얻은 문항 수와 잃은 문항 수를 같은 방식으로 센다(읽기만, 탐색).
원고 제4장 제6절 6항의 밀집 검색 대비 새로 맞힘/잃음(원고 33단계 <표 47>, 34단계에서 원고에서 빠진 표). 원고 쪽 tools/multi151/four_corpora.py 를 저장소 경로로 옮긴 것이다(README 9절).
실행: cd analysis && python four_corpora.py"""
import json
from corpora_common import ADMIN2, RES
def load(s, ds):
    # 행정문서 다중 도약은 2026-12-12부터 새 집합(312문항, 한 스레드 값, admin2_seq1/)
    p = RES / "admin2_seq1" / f"{s}_{ADMIN2[ds]}.json" if ds in ADMIN2 else RES / f"{s}_{ds}" / "predictions.json"
    return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else None
both = lambda r: set(map(str, r["supporting"])) <= set(map(str, r["retrieved"]))
SETS = [("위키", "wiki_ko", "wiki_ko_v2"), ("행정문서", "admin_full", None), ("금융·법률", "finlaw_full", None), ("판례", "law_multi", None)]
SYS = [("graphrag-org-fix", "31B 그래프"), ("graphrag-4b-fix", "4B 그래프"), ("linearrag-org-nnp", "nnp"), ("linearrag-new-noun", "noun"),
       ("linearrag-new-comp", "comp"), ("linearrag-new-compsp", "compsp"), ("linearrag-new-gazcomp", "통계 사전")]
for nm, ds, alt in SETS:
    V = load("vanillarag", ds)
    # 위키는 정답 문서 번호가 없어 검색으로 나눌 수 없다. 네 코퍼스 모두 '답이 맞았는가'로 나눈다.
    miss = [i for i in V if not V[i]["gpt4o"]]; hit = [i for i in V if V[i]["gpt4o"]]
    print(f"\n== {nm} ({ds}) n={len(V)}: 밀집 검색이 맞힘 {len(hit)}, 틀림 {len(miss)}, 밀집 검색 정답률 {len(hit)/len(V):.3f}")
    for s, sn in SYS:
        R = (load(s, alt) if alt else None) or load(s, ds)
        if R is None:
            print(f"  {sn:8s} (없음)"); continue
        g = sum(1 for i in miss if R[i]["gpt4o"]); l = sum(1 for i in hit if not R[i]["gpt4o"])
        print(f"  {sn:8s} 새로 맞힘 {g:3d} ({g/len(miss):.2f})  잃음 {l:3d} ({l/len(hit):.2f})  순 {g-l:+4d} | 정답률 {sum(R[i]['gpt4o'] for i in R)/len(R):.3f}")
