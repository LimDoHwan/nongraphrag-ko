"""법률 코퍼스 추가 실험 0단계: 코퍼스 후보와 질문 씨앗을 규칙으로 만든다 (2026-12-08, LLM·임베딩 없음, 어느 시스템의 추출 규칙도 쓰지 않음).

코퍼스에 드는 판례(결과를 보기 전에 고정):
  - AI 허브 71723 민사 판례(학습 + 검증) 가운데 판결요지가 있고, 본문(판시사항 + 판결요지, 머리표 【…】 제외)이 200~2,000자인 판례 전부.
문서 본문은 두 가지를 함께 저장한다(어느 쪽을 쓸지는 0단계 확인에서 정한다).
  - text_plain : 판시사항 + 판결요지만
  - text_cited : 사건 표시 한 줄(법원 선고일 사건번호 판결 [사건명]) + text_plain + 참조판례 줄(있으면)
질문 씨앗(인용 쌍 A→B):
  - A의 참조판례에 B의 사건번호가 있고 A, B 모두 코퍼스에 든다. B의 선고일이 A보다 앞서고, 서로 맞인용이 아니다.
  - 1순위: A가 이 묶음(민사 15,286건) 안의 판례를 정확히 하나만 인용한 쌍. 2순위: 그 밖의 쌍.
  - 각 순위 안에서 시드 42로 섞은 뒤, 판례 하나가 씨앗 전체에서 A로든 B로든 한 번만 쓰이게 앞에서부터 고른다.
산출: data/law_ko/cases_eligible.json(본문 포함, 비공개 대상), data/law_ko/seeds.json"""
import json, random, re, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/law_ko"; RAW = D / "raw"
CASE = re.compile(r"(\d{2,4})\s?([가-힣]{1,4})\s?(\d{1,7})")
strip_head = lambda s: re.sub(r"^【[^】]*】\s*", "", (s or "").strip())   # noqa: E731
case_ids = lambda s: [f"{a}{b}{c}" for a, b, c in CASE.findall(s or "")]     # noqa: E731
LO, HI = 200, 2000

docs = {}
for split, f in (("train", "TS_1_판례_01_민사.zip"), ("val", "VS_1_판례_01_민사.zip")):
    z = zipfile.ZipFile(RAW / f)
    for n in z.namelist():
        if n.endswith(".json"):
            d = json.loads(z.read(n).decode("utf-8-sig")); d["_split"] = split
            docs.setdefault(str(d["판례일련번호"]), d)
by_no = {}
for k, d in docs.items():
    for c in case_ids(d["사건번호"]):
        by_no.setdefault(c, []).append(k)
el = {}
for k, d in docs.items():
    a, b = strip_head(d["판시사항"]), strip_head(d["판결요지"])
    if b and LO <= len(a) + len(b) <= HI:
        plain = (f"[판시사항]\n{a}\n" if a else "") + f"[판결요지]\n{b}"
        y, m, dd = (d["선고일자"] or "0000-00-00").split("-")
        head = f"{d['법원명']} {int(y)}. {int(m)}. {int(dd)}. 선고 {d['사건번호']} 판결 [{d['사건명']}]"
        ref = strip_head(d["참조판례"])
        el[k] = {"id": k, "case_no": d["사건번호"], "court": d["법원명"], "date": d["선고일자"], "title": d["사건명"], "split": d["_split"],
                 "text_plain": plain, "text_cited": head + "\n" + plain + (f"\n[참조판례]\n{ref}" if ref else ""), "ref_raw": ref}
cite_all = {k: sorted({t for c in case_ids(strip_head(d["참조판례"])) if c not in case_ids(d["사건번호"]) for t in by_no.get(c, []) if t != k}) for k, d in docs.items()}
pairs = [(a, b) for a in sorted(el) for b in cite_all[a] if b in el]
S = set(pairs)
pairs = [(a, b) for a, b in pairs if (b, a) not in S and el[b]["date"] < el[a]["date"]]
tier1 = [p for p in pairs if len(cite_all[p[0]]) == 1]; tier2 = [p for p in pairs if len(cite_all[p[0]]) != 1]
rng = random.Random(42); rng.shuffle(tier1); rng.shuffle(tier2)
used, seeds = set(), []
for tier, lst in ((1, tier1), (2, tier2)):
    for a, b in lst:
        if a in used or b in used:
            continue
        used |= {a, b}; seeds.append({"seed_no": len(seeds), "tier": tier, "a": a, "b": b})
D.mkdir(parents=True, exist_ok=True)
json.dump(list(el.values()), open(D / "cases_eligible.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(seeds, open(D / "seeds.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
import statistics as st
print(f"코퍼스 후보 판례 {len(el):,}건(본문 {LO}~{HI:,}자, 판결요지 있음). 본문 글자 수 중앙값: 판시사항 + 판결요지 {int(st.median(len(x['text_plain']) for x in el.values()))}, 사건 표시·참조판례 포함 {int(st.median(len(x['text_cited']) for x in el.values()))}")
print(f"인용 쌍(양쪽 모두 후보, 맞인용·날짜 역전 제외) {len(pairs):,}개. 씨앗 {len(seeds):,}개(1순위 {sum(s['tier'] == 1 for s in seeds):,}, 2순위 {sum(s['tier'] == 2 for s in seeds):,}).")
print(f"참조판례 줄이 있는 후보 판례 {sum(bool(x['ref_raw']) for x in el.values()):,}건")
