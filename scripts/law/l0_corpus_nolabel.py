"""법률 코퍼스 본문에서 구분 꼬리표([판시사항]·[판결요지]·[참조판례])를 뺀다 (2026-12-08 사용자 결정 "꼬리표 빼고 다시 만들어 주세요").
꼬리표가 모든 판례에 들어 있어 거의 모든 색인에서 가장 흔한 엔티티가 되었다(공유 문서 75절). 내용은 그대로 두고 꼬리표 줄만 뺀다.
본문 = 사건 표시 한 줄 + 판시사항 + 판결요지 + 참조판례(있으면), 줄바꿈으로 잇는다. 판례 목록과 순서는 cases_eligible.json 그대로.
질문(424, 300)과 그 점검은 꼬리표가 든 본문으로 했다(내용은 같다).
산출: data/law_ko/chunks_law.json (꼬리표 판은 data/law_ko/_labeled_20261208/ 에 보관)"""
import json, re, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/law_ko"
strip_head = lambda s: re.sub(r"^【[^】]*】\s*", "", (s or "").strip())   # noqa: E731


def body(d):
    a, b, ref = strip_head(d["판시사항"]), strip_head(d["판결요지"]), strip_head(d["참조판례"])
    y, m, dd = (d["선고일자"] or "0000-00-00").split("-")
    head = f"{d['법원명']} {int(y)}. {int(m)}. {int(dd)}. 선고 {d['사건번호']} 판결 [{d['사건명']}]"
    return "\n".join(x for x in (head, a, b, ref) if x)


def raw_cases():
    docs = {}
    for f in ("TS_1_판례_01_민사.zip", "VS_1_판례_01_민사.zip"):
        z = zipfile.ZipFile(D / "raw" / f)
        for n in z.namelist():
            if n.endswith(".json"):
                d = json.loads(z.read(n).decode("utf-8-sig")); docs.setdefault(str(d["판례일련번호"]), d)
    return docs


if __name__ == "__main__":
    raw = raw_cases(); el = json.load(open(D / "cases_eligible.json", encoding="utf-8"))
    chunks = [{"chunk_id": c["id"], "passage_id": c["id"], "text": body(raw[c["id"]]), "case_no": c["case_no"], "court": c["court"], "date": c["date"], "split": c["split"]} for c in el]
    old = json.load(open(D / "_labeled_20261208/chunks_law.json", encoding="utf-8"))
    assert [c["passage_id"] for c in old] == [c["passage_id"] for c in chunks]
    for o, c in zip(old, chunks):          # 꼬리표 줄만 빠졌는지 확인
        assert re.sub(r"\[(판시사항|판결요지|참조판례)\]\n", "", o["text"]) == c["text"], c["passage_id"]
    json.dump(chunks, open(D / "chunks_law.json", "w", encoding="utf-8"), ensure_ascii=False)
    import statistics as st
    print(f"chunks_law.json {len(chunks):,}건, 꼬리표 판과 비교해 꼬리표 줄만 빠짐(전부 확인). 글자 수 중앙값 {int(st.median(len(c['text']) for c in chunks))}"
          f" (꼬리표 판 {int(st.median(len(c['text']) for c in old))}). 꼬리표가 남은 판례 {sum('[판결요지]' in c['text'] or '[판시사항]' in c['text'] for c in chunks)}")
