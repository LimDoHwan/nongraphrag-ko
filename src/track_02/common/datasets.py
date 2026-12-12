"""Track 2 - 데이터셋 추상화 (baseline 공통 로더 / §3.1).

wiki_ko(Track 1) 와 admin_ko(Track 2) 를 동일 인터페이스로 반환한다.
  load_dataset(name) -> (passages, questions)
    passages  = [{"id": str, "text": str}, ...]   # 검색 코퍼스
    questions = [{"id": str, "question": str, "answer": str,
                  "supporting": [pid...]}, ...]
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def _load_wiki_ko(keep_index=False):
    """keep_index=False: 본문만(기존 wiki_ko). True: 원 LinearRAG처럼 "번호:본문"을 유지(wiki_ko_v2).
    원 구현은 이 번호로 인접 문단 간선을 만들고 번호째 임베딩한다(engine._build_graph 의 "idx:" 처리)."""
    chunks = json.load(open(DATA / "2wiki_ko" / "chunks.json", encoding="utf-8"))
    passages = []
    for s in chunks:                       # "idx:본문"
        i, _, text = s.partition(":")
        i, text = i.strip(), text.strip()
        passages.append({"id": i, "text": f"{i}:{text}" if keep_index else text})
    qs = json.load(open(DATA / "2wiki_ko" / "questions.json", encoding="utf-8"))
    questions = [{"id": str(q["id"]), "question": q["question"],
                  "answer": q["answer"], "supporting": q.get("evidence", [])}
                 for q in qs]
    return passages, questions


def _load_admin_ko():
    chunks = json.load(open(DATA / "admin_ko" / "chunks.json", encoding="utf-8"))
    passages = [{"id": str(c["passage_id"]), "text": c["text"]} for c in chunks]
    qs = json.load(open(DATA / "admin_ko" / "questions_admin.json", encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"], "answer": q["answer"],
                  "supporting": [str(p) for p in q.get("supporting_facts", [])]}
                 for q in qs]
    return passages, questions


def _load_admin_hard():
    """적대적 필터로 선별한 traversal-필수 hard 셋 + 전용 코퍼스."""
    chunks = json.load(open(DATA / "admin_ko" / "chunks_hard.json", encoding="utf-8"))
    passages = [{"id": str(c["passage_id"]), "text": c["text"]} for c in chunks]
    qs = json.load(open(DATA / "admin_ko" / "questions_admin_hard.json", encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"], "answer": q["answer"],
                  "supporting": [str(p) for p in q.get("supporting_facts", [])]}
                 for q in qs]
    return passages, questions


def _load_admin_full():
    chunks = json.load(open(DATA / "admin_ko" / "chunks_full.json", encoding="utf-8"))
    passages = [{"id": str(c["passage_id"]), "text": c["text"]} for c in chunks]
    qs = json.load(open(DATA / "admin_ko" / "questions_anchored.json", encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"], "answer": q["answer"],
                  "supporting": [str(p) for p in q.get("supporting_facts", [])]}
                 for q in qs]
    return passages, questions


def _load_admin_single():
    chunks = json.load(open(DATA / "admin_ko" / "chunks_single.json", encoding="utf-8"))
    passages = [{"id": str(c["passage_id"]), "text": c["text"]} for c in chunks]
    qs = json.load(open(DATA / "admin_ko" / "questions_admin_single.json", encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"], "answer": q["answer"],
                  "supporting": [str(p) for p in q.get("supporting_facts", [])]} for q in qs]
    return passages, questions


def _load_admin_neutral(fname="questions_neutral.json", cfile="chunks_full.json"):
    """보조 집합(2026-12-05 탐색): admin_full 코퍼스 그대로 + 중립 규칙 연결어로 합성한 질문."""
    chunks = json.load(open(DATA / "admin_ko" / cfile, encoding="utf-8"))
    passages = [{"id": str(c["passage_id"]), "text": c["text"]} for c in chunks]
    qs = json.load(open(DATA / "admin_ko" / fname, encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"], "answer": q["answer"],
                  "supporting": [str(p) for p in q.get("supporting_facts", [])]} for q in qs]
    return passages, questions


def _load_admin2(qfile):
    """행정문서 새 다중 도약 집합(2026-12-11, 공유 문서 115절). 원고 쪽 tools/admin_mh/ 의 파일을 data/admin_ko/ 로 복사.
    코퍼스 chunks_full2.json = 기존 chunks_full.json 10,554문단(순서·글 그대로) + 새 정답 문단 518개 = 11,072문단(full·hard 공용).
    질문은 사람이 쓴 단일 도약 질문 두 개를 다리로 이어 합친 것(금융·법률 문서와 같은 방법)."""
    chunks = json.load(open(DATA / "admin_ko" / "chunks_full2.json", encoding="utf-8"))
    passages = [{"id": str(c["passage_id"]), "text": c["text"]} for c in chunks]
    qs = json.load(open(DATA / "admin_ko" / qfile, encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"], "answer": q["answer"],
                  "supporting": [str(p) for p in q["supporting_facts"]]} for q in qs]
    return passages, questions


def _load_admin_hard2k():
    chunks = json.load(open(DATA / "admin_ko" / "chunks_hard2k.json", encoding="utf-8"))
    passages = [{"id": str(c["passage_id"]), "text": c["text"]} for c in chunks]
    qs = json.load(open(DATA / "admin_ko" / "questions_admin_hard.json", encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"], "answer": q["answer"],
                  "supporting": [str(p) for p in q.get("supporting_facts", [])]} for q in qs]
    return passages, questions


def _load_law(single=False, qfile=None):
    """법률 코퍼스(2026-12-08, 계획서 docs/Track02_실험추가계획서_20261208_관계중심코퍼스추가.md).
    민사 판례 11,364건, 본문 = 사건 표시 + 판시사항 + 판결요지 + 참조판례(data/law_ko/chunks_law.json).
    질문 = 다중 도약 422문항(questions_law_multi.json, 원고 쪽 작성, 공유 문서 78·79절) 또는 단일 도약 300문항(single=True).
    qfile: 다른 질문 파일(다중 도약 hard questions_law_multi_hard.json). 코퍼스는 같다.
    처음 만든 다중 도약 424문항과 그 hard 141문항은 data/law_ko/_v1_archive/ 로 옮겼다(12-09 사용자 결정, 공유 문서 84절)."""
    chunks = json.load(open(DATA / "law_ko" / "chunks_law.json", encoding="utf-8"))
    passages = [{"id": str(c["passage_id"]), "text": c["text"]} for c in chunks]
    qf = DATA / "law_ko" / (qfile or ("questions_law_single.json" if single else "questions_law_multi.json"))
    if not qf.exists():
        raise FileNotFoundError(f"{qf} 가 아직 없다(질문 합성·선택 전)")
    qs = json.load(open(qf, encoding="utf-8"))
    # 단일 도약의 정답은 answer + 해설(commentary) (공유 문서 70절). 정답 문자열 포함 지표는 참고값이다.
    questions = [{"id": q["id"], "question": q["question"],
                  "answer": (q["answer"] + ("\n(해설) " + q["commentary"] if single and q.get("commentary") else "")),
                  "supporting": [str(p) for p in q.get("supporting_facts", [])]} for q in qs]
    return passages, questions


def _load_finlaw(corpus, qfile):
    """금융·법률 문서(AI 허브 151) 코퍼스 (2026-12-09, 공유 문서 86절). 원고 쪽 tools/multi151/full/ 의 다섯 파일을 data/finlaw_ko/ 로 복사.
    문단 본문 = text 만(제목 제외). 원고 쪽 hard 표시(bge-m3)와 같은 입력이다.
    corpus: "multi"(정답 598 + 방해 10,000 = 10,598, finlaw_full·finlaw_hard 공용) | "single"(정답 300 + 방해 10,000 = 10,300)
            | "union"(두 코퍼스의 합 10,898, 문단별 OpenIE 추출을 한 번만 하려는 용도, 질문 없음)."""
    D = DATA / "finlaw_ko"
    if corpus == "union":
        m = json.load(open(D / "corpus_multi151.json", encoding="utf-8")); s = json.load(open(D / "corpus_single151.json", encoding="utf-8"))
        seen = {c["chunk_id"] for c in m}
        chunks = m + [c for c in s if c["chunk_id"] not in seen]
    else:
        chunks = json.load(open(D / f"corpus_{corpus}151.json", encoding="utf-8"))
    passages = [{"id": str(c["chunk_id"]), "text": c["text"]} for c in chunks]
    if qfile is None:
        return passages, []
    qs = json.load(open(D / qfile, encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"], "answer": q["answer"], "supporting": [str(p) for p in q["docs"]]} for q in qs]
    return passages, questions


def load_dataset(name: str):
    if name == "finlaw_full":    # 다중 도약 303문항 (86.1)
        return _load_finlaw("multi", "questions_multi151_full.json")
    if name == "finlaw_hard":    # 다중 도약 가운데 bge-m3 상위 5에 문단 B가 없는 104문항, 코퍼스는 finlaw_full 과 같다
        return _load_finlaw("multi", "questions_multi151_hard.json")
    if name == "finlaw_single":  # 단일 도약 300문항 (사람이 쓴 원 질문)
        return _load_finlaw("single", "questions_single151.json")
    if name == "finlaw_union":   # 추출용 합 코퍼스(질문 없음)
        return _load_finlaw("union", None)
    if name == "wiki_ko":
        return _load_wiki_ko()
    if name == "wiki_ko_v2":
        return _load_wiki_ko(keep_index=True)
    if name == "admin_ko":
        return _load_admin_ko()
    if name == "admin_hard":
        return _load_admin_hard()
    if name == "admin_full":
        return _load_admin_full()
    if name == "admin_single":
        return _load_admin_single()
    if name == "admin_neutral":
        return _load_admin_neutral()
    if name == "admin_neutral2":  # 31B 품질 채점으로 고른 111문항
        return _load_admin_neutral("questions_neutral_v2.json")
    if name == "admin_sub2":  # 111문항 + Sonnet 작성 문항, 확장 코퍼스(scripts/p4_build_sub2.py)
        return _load_admin_neutral("questions_neutral_v3.json", "chunks_sub2.json")
    if name == "admin_sub111":  # 111문항 + 축소 코퍼스(scripts/p3_build_sub111.py)
        return _load_admin_neutral("questions_neutral_v2.json", "chunks_sub111.json")
    if name == "admin_hard2k":
        return _load_admin_hard2k()
    if name == "admin2_full":   # 행정문서 새 다중 도약 312문항(공유 문서 115절)
        return _load_admin2("questions_admin2_full.json")
    if name == "admin2_hard":   # 그 가운데 bge-m3 상위 5에 문단 B 가 없는 87문항, 코퍼스는 admin2_full 과 같다
        return _load_admin2("questions_admin2_hard.json")
    if name == "law_full":  # 법률 코퍼스의 이름(색인·그래프 캐시 linrag_*_law_full, hipporag2_*_law_full 의 키). 질문은 law_multi 와 같다
        return _load_law()
    if name == "law_single":  # 사람이 쓴 상황형 질문(Other.zip QA데이터), 정답 문서 1건(공유 문서 70·73절)
        return _load_law(single=True)
    if name == "law_multi":  # 다중 도약 422문항(원고 쪽 작성, 공유 문서 78·79절)
        return _load_law()
    if name == "law_multi_hard":  # [공개본] 원고의 판례 hard 260문항: 다중 도약 가운데 Vanilla RAG 상위 5에 판례 B(docs[1])가 없는 문항
        # (data/law_ko/questions_law_hard_ids.json, scripts/law/make_law_hard.py). 실험 때의 280문항(두 판례를 다 찾지 못함)과 정의가 다르다(README 9절)
        P, Q = _load_law()
        keep = set(json.load(open(DATA / "law_ko" / "questions_law_hard_ids.json", encoding="utf-8")))
        return P, [q for q in Q if q["id"] in keep]
    raise ValueError(f"unknown dataset: {name}")
