"""AI 허브 원천 데이터와 저장소의 문서 ID 목록으로 금융·법률 문서와 판례의 검색 코퍼스와 원 질문을 복원한다 (README 9절).

원천 데이터는 AI 허브 데이터 이용정책상 재배포할 수 없어 저장소에는 ID 목록과 체크섬만 있다. 원천을 받아 아래 위치에 두고 실행한다.

  금융·법률 문서 (AI 허브 71610 「금융, 법률 문서 기계독해 데이터」)
    data/finlaw_ko/raw/01-1.정식개방데이터/{Training,Validation}/02.라벨링데이터/*.zip   (라벨링 데이터 10개만 읽는다)
    → data/finlaw_ko/corpus_multi151.json, corpus_single151.json, questions_single151.json
      questions_multi151_{full,hard}_with_hops.json (저장소 파일에 hop1·hop2 원 질문 문장·원 정답을 채운 것. 저장소 파일은 그대로 둔다)
  판례 (AI 허브 71723 「생성형AI 법률/규정 텍스트 분석 데이터 (고도화) - 상황에 따른 판례 데이터」의 민사 판례)
    data/law_ko/raw/TS_1_판례_01_민사.zip, VS_1_판례_01_민사.zip   (원천 데이터, 학습·검증)
    data/law_ko/raw/Other.zip                                       (질의응답 데이터 QA데이터/)
    → data/law_ko/chunks_law.json, questions_law_single.json

복원한 파일은 항목의 열쇠 순서와 공백에 영향을 받지 않는 정규화 MD5(CHECKSUMS.json 의 canon_md5)로 실험 때의 파일과 대조한다.
실행: python scripts/build_corpora_from_ids.py [finlaw] [law]   (인자가 없으면 둘 다)
"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def canon_md5(obj):
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def J(p):
    return json.load(open(p, encoding="utf-8"))


def save(obj, p):
    json.dump(obj, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def check(name, obj, sums):
    ok = canon_md5(obj) == sums[name]["canon_md5"] and len(obj) == sums[name]["n"]
    print(f"  {name:32s} {len(obj):6,d}건  {'일치' if ok else '불일치'}")
    return ok


# ── 금융·법률 문서 ────────────────────────────────────────────────────────
def finlaw():
    D = DATA / "finlaw_ko"
    raw = D / "raw" / "01-1.정식개방데이터"
    zips = sorted(raw.glob("*/02.라벨링데이터/*.zip"))
    if not zips:
        sys.exit(f"원천 라벨링 데이터가 없다: {raw}/{{Training,Validation}}/02.라벨링데이터/*.zip (README 9절)")
    para, qa = {}, {}
    for zp in zips:
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            if n.endswith("/"):
                continue
            o = json.loads(z.read(n).decode("utf-8-sig"))
            for d in o["data"]:
                for p in d["paragraphs"]:
                    cid = str(p["context_id"])
                    para.setdefault((cid, d["doc_id"]), {"chunk_id": cid, "doc_id": d["doc_id"], "title": d.get("doc_title"), "text": p["context"]})
                    for q in p.get("qas") or []:
                        qa.setdefault(str(q["question_id"]), (q["question"].strip(), str((q.get("answer") or {}).get("text", "")).strip()))
    sums = J(D / "CHECKSUMS.json")
    ok = True
    for name in ("multi", "single"):
        ids = J(D / "corpus_ids" / f"{name}.json")
        ch = [para[(str(c), str(d))] for c, d in ids]
        save(ch, D / f"corpus_{name}151.json")
        ok &= check(f"corpus_{name}151.json", ch, sums)
    single = []
    for q in J(D / "questions_single151_ids.json"):
        question, answer = qa[q["qid"]]
        single.append({"id": q["id"], "question": question, "answer": answer, **{k: v for k, v in q.items() if k != "id"}})
    save(single, D / "questions_single151.json")
    ok &= check("questions_single151.json", single, sums)
    for f in ("questions_multi151_full.json", "questions_multi151_hard.json"):
        qs = J(D / f)
        for q in qs:
            for h in ("hop1", "hop2"):
                question, answer = qa[q[h]["qid"]]
                assert answer == (q["bridge"] if h == "hop1" else q["answer"]), (q["id"], h)
                q[h] = {"qid": q[h]["qid"], "question": question, "answer": answer, "doc_id": q[h]["doc_id"]}
        save(qs, D / f.replace(".json", "_with_hops.json"))   # 원 질문 문장이 들어 있으므로 저장소 파일을 덮어쓰지 않는다(.gitignore)
        ok &= check(f, qs, sums)
    return ok


# ── 판례 ────────────────────────────────────────────────────────────────
strip_head = lambda s: re.sub(r"^【[^】]*】\s*", "", (s or "").strip())   # noqa: E731


def law_body(d):
    """본문 = 사건 표시 한 줄 + 판시사항 + 판결요지 + 참조판례(있으면). scripts/law/l0_corpus_nolabel.body 와 같다."""
    a, b, ref = strip_head(d["판시사항"]), strip_head(d["판결요지"]), strip_head(d["참조판례"])
    y, m, dd = (d["선고일자"] or "0000-00-00").split("-")
    head = f"{d['법원명']} {int(y)}. {int(m)}. {int(dd)}. 선고 {d['사건번호']} 판결 [{d['사건명']}]"
    return "\n".join(x for x in (head, a, b, ref) if x)


def law():
    D = DATA / "law_ko"
    need = [D / "raw" / f for f in ("TS_1_판례_01_민사.zip", "VS_1_판례_01_민사.zip", "Other.zip")]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        sys.exit("원천 데이터가 없다: " + ", ".join(miss) + " (README 9절)")
    docs = {}
    for split, f in (("train", "TS_1_판례_01_민사.zip"), ("val", "VS_1_판례_01_민사.zip")):
        z = zipfile.ZipFile(D / "raw" / f)
        for n in z.namelist():
            if n.endswith(".json"):
                d = json.loads(z.read(n).decode("utf-8-sig"))
                docs.setdefault(str(d["판례일련번호"]), (split, d))
    sums = J(D / "CHECKSUMS.json")
    chunks = []
    for k in J(D / "corpus_ids.json"):
        split, d = docs[str(k)]
        chunks.append({"chunk_id": str(k), "passage_id": str(k), "text": law_body(d), "case_no": d["사건번호"],
                       "court": d["법원명"], "date": d["선고일자"], "split": split})
    save(chunks, D / "chunks_law.json")
    ok = check("chunks_law.json", chunks, sums)
    z = zipfile.ZipFile(D / "raw" / "Other.zip")
    qa = {}
    for n in z.namelist():
        if n.endswith(".json"):
            x = json.loads(z.read(n).decode("utf-8-sig"))
            if "id" in x and "question" in x:
                qa[x["id"]] = x
    single = []
    for q in J(D / "questions_law_single_ids.json"):
        x = qa[q["qa_id"]]
        single.append({"id": q["id"], "question": x["question"], "answer": x["answer"], "commentary": x["commentary"],
                       **{k: v for k, v in q.items() if k != "id"}})
    save(single, D / "questions_law_single.json")
    ok &= check("questions_law_single.json", single, sums)
    return ok


if __name__ == "__main__":
    which = sys.argv[1:] or ["finlaw", "law"]
    allok = True
    for w in which:
        print(f"[{w}]")
        allok &= {"finlaw": finlaw, "law": law}[w]()
    print("모두 일치" if allok else "불일치가 있다: 원천 파일과 README 9절의 MD5를 확인할 것")
    sys.exit(0 if allok else 1)
