# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""원고 쪽(Claude)이 직접 쓴 2판 질문을 1판 규칙 + 2판 규칙으로 검사한다. 사용: check_mine.py 입력.json [--verbose]"""
import json, sys
sys.path.insert(0, 'scripts/question_construction/law_multi'); sys.path.insert(0, '.')
from q_v2 import check, check_v2, cases, seeds, nouns, GENERIC   # noqa: E402
from collections import Counter
S = {s['seed_no']: s for s in seeds}
rows = json.load(open(sys.argv[1], encoding='utf-8'))
why = Counter(); ok = []
for r in rows:
    s = S[r['seed_no']]; A, B = cases[s['a']], cases[s['b']]
    res = check(r, A['text_plain'], B['text_plain'], A['text_cited'], B['text_cited']) or check_v2(r, A, B)
    why[res or '통과'] += 1
    if res is None: ok.append(r)
    if '--verbose' in sys.argv and res:
        extra = ''
        if res == '2판: 판례 B에만 있는 낱말':
            extra = str(sorted((nouns(r['question']) & nouns(B['text_cited'])) - nouns(A['text_cited']) - GENERIC))
        print(f"seed {r['seed_no']}: {res} {extra}")
print(dict(why))
