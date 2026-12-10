"""원고 제4장 제6절 1항의 "문단 B를 찾았을 때/못 찾았을 때 정답률"(금융·법률 full), 2항과 본문의 여러 p값(정확 McNemar, 한쪽만 맞힌 문항 수로 계산)을 낸다(읽기만).
원고 쪽 tools/ms33/check_misc.py 를 저장소 경로로 옮긴 것이다(README 9절). 실행: cd analysis && python corpora_misc.py"""
import json
from math import comb
from corpora_common import ROOT as EXP, RES
p = lambda x, y: min(1, 2 * sum(comb(x + y, i) for i in range(min(x, y) + 1)) / 2 ** (x + y))
for lab, x, y in (("compsp+사건 multi", 14, 9), ("compsp 대 noun law", 58, 30), ("PMI 대 31B law hard", 44, 20), ("31B증류 대 4B law hard", 48, 23), ("조정 대 31B finlaw", 29, 54),
                  ("compsp 대 31B finlaw", 29, 48), ("4B그래프 single", 13, 4), ("31B single", 7, 1), ("4B증류 대 31B finlaw full", 30, 52), ("comp 대 31B law hard", 45, 24), ("31B증류 대 4B finlaw hard", 27, 14),
                  ("comp+사건 multi", 21, 12), ("31B hard", 5, 1), ("조정 대 V law multi", 53, 44), ("31B증류 대 V law multi", 52, 46), ("PMI 대 4B증류 law hard", 28, 16), ("PMI 대 4B그래프 law hard", 43, 25)):
    print(f"{lab}: {p(x, y):.5f}")
Q = {str(q["id"]): q for q in json.loads((EXP / "data/finlaw_ko/questions_multi151_full.json").read_text(encoding="utf-8"))}
for s in ("vanillarag", "graphrag-org-fix", "graphrag-4b-fix", "linearrag-new-comp", "linearrag-new-gazcomp", "linearrag-new-compsp", "linearrag-new-gazcomp-llm", "linearrag-new-gazcomp-llm4b", "linearrag-org-nnp", "linearrag-new-noun", "linearrag-new-comp-pnw0.5-prf0.6sent"):
    P = {str(r["id"]): r for r in json.loads((RES / f"{s}_finlaw_full" / "predictions.json").read_text(encoding="utf-8"))}
    easy = [i for i in Q if not Q[i]["hard"]]
    fb = [i for i in Q if str(Q[i]["docs"][1]) in set(map(str, P[i]["retrieved"][:5]))]; nb = [i for i in Q if i not in set(fb)]
    a = lambda L: sum(bool(P[i]["gpt4o"]) for i in L) / len(L)
    print(f"{s:40s} 나머지 {len(easy)} {a(easy):.3f} | B 찾음 {len(fb)} {a(fb):.3f} | 못 찾음 {len(nb)} {a(nb):.3f}")
