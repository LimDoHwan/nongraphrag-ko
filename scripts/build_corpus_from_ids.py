"""AI-Hub 원천에서 admin 검색 코퍼스와 admin single 질의를 복원한다.

AI-Hub 이용정책상 원문이 든 코퍼스와 원본 질의응답은 재배포할 수 없으므로, 이 저장소에는
문서 ID 목록만 들어 있다. 이 스크립트는 그 목록으로 원천 문서에서 코퍼스를 다시 만들고,
data/admin_ko/CHECKSUMS.json 의 정규화 해시와 비교해 실험에 쓴 것과 같은지 확인한다.

선행: AI-Hub 「행정 문서 대상 기계독해 데이터」(데이터셋 번호 569)의 span_extraction 라벨링 데이터를
      data/admin_ko/raw/ 에 두고 `python -m src.track_02.data.load_raw` 를 실행해
      data/admin_ko/docs_train.json, docs_val.json 을 만든다 (README 참조).

산출: data/admin_ko/chunks_{single,full2}.json, data/admin_ko/questions_admin_single.json,
      data/admin_ko/questions_admin2_{full,hard}_with_hops.json (저장소의 다중 도약 질의 파일에 hop1·hop2 의 원 질문 문장·원 정답을
      AI 허브 원천의 질문 ID로 채운 것. 저장소 파일은 그대로 둔다. 실험에 쓴 원래 파일과 정규화 MD5 로 대조)
2026-12-12(공유 문서 132절): 행정문서 다중 도약을 새 집합(312·87문항, 코퍼스 chunks_full2.json 11,072문단)으로 바꿨다.
      chunks_full2.json 의 앞 10,554문단은 옛 chunks_full.json 과 순서까지 같다. 옛 코퍼스(full·hard·hard2k)의 ID 목록은 git 이력(d33fc60 까지)에 있다.
      hop 원 질문은 라벨링 데이터 zip(README 2절의 두 파일)을 직접 읽어 채운다(load_raw 의 docs_*.json 에는 질문 ID가 없다).
실행: python scripts/build_corpus_from_ids.py
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "admin_ko"
CORPORA = ("single", "full2")
RAW = D / "raw"
ZIPS = (RAW / "1.Training" / "라벨링데이터" / "TL_span_extraction.zip", RAW / "2.Validation" / "라벨링데이터" / "VL_span_extraction.zip")


def canon_md5(obj):
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def main():
    docs = {}
    for split in ("docs_train.json", "docs_val.json"):
        f = D / split
        if not f.exists():
            sys.exit(f"{f} 없음 — 먼저 AI-Hub 원천을 받아 load_raw 를 실행하세요 (README 참조)")
        for d in json.load(open(f, encoding="utf-8")):
            docs[str(d["passage_id"])] = d
    expected = json.load(open(D / "CHECKSUMS.json", encoding="utf-8"))
    ok = True

    for name in CORPORA:
        ids = json.load(open(D / "corpus_ids" / f"{name}.json", encoding="utf-8"))
        chunks = [{"chunk_id": cid, "passage_id": pid, "text": docs[pid]["text"], "role": role}
                  for cid, pid, role in ids]
        json.dump(chunks, open(D / f"chunks_{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
        h = canon_md5(chunks)
        good = h == expected[f"chunks_{name}.json"]
        ok &= good
        print(f"chunks_{name}.json  {len(chunks):,}건  {'일치' if good else '불일치'}")

    qids = json.load(open(D / "questions_admin_single_ids.json", encoding="utf-8"))
    qs = []
    for qid, pid, k in qids:
        qa = docs[pid]["orig_qas"][k]
        qs.append({"id": qid, "question": qa["question"], "answer": qa["answer"].strip(),
                   "supporting_facts": [pid]})
    json.dump(qs, open(D / "questions_admin_single.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    h = canon_md5(qs)
    good = h == expected["questions_admin_single.json"]
    ok &= good
    print(f"questions_admin_single.json  {len(qs)}문항  {'일치' if good else '불일치'}")

    # 행정문서 다중 도약(새 집합): hop1·hop2 의 원 질문 문장·원 정답을 원천 라벨링 데이터의 질문 ID로 채운다
    qa = {}
    for zp in ZIPS:
        if not zp.exists():
            sys.exit(f"{zp} 없음 — README 2절의 라벨링 데이터 두 파일을 두세요")
        with zipfile.ZipFile(zp) as z:
            for name in (n for n in z.namelist() if n.endswith(".json")):
                for doc in json.loads(z.read(name).decode("utf-8-sig"))["data"]:
                    for p in doc["paragraphs"]:
                        for q in p.get("qas") or []:
                            qa.setdefault(str(q["question_id"]), (q["question"].strip(), str((q.get("answers") or {}).get("text", "")).strip()))
    for f in ("questions_admin2_full.json", "questions_admin2_hard.json"):
        qs = json.load(open(D / f, encoding="utf-8"))
        for q in qs:
            for h in ("hop1", "hop2"):
                question, answer = qa[q[h]["qid"]]
                assert answer == (q["bridge"] if h == "hop1" else q["answer"]), (q["id"], h)
                q[h] = {"qid": q[h]["qid"], "question": question, "answer": answer, "passage_id": q[h]["passage_id"]}
        out = D / f.replace(".json", "_with_hops.json")   # 원 질문 문장이 들어 있으므로 저장소 파일을 덮어쓰지 않는다(.gitignore)
        json.dump(qs, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        good = canon_md5(qs) == expected[f]
        ok &= good
        print(f"{out.name}  {len(qs)}문항  {'일치' if good else '불일치'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
