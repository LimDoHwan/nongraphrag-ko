# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""파일럿 300짝: 다리 낱말이 형태소 규칙(nnp, noun, comp, compsp)으로 두 문단 모두에서 엔티티로 잡히는가(읽기만).
추출기는 실험 쪽 src/track_02/linearrag/engine.py 의 KiwiNER 그대로. compsp는 comp ∪ noun 으로 흉내.
사용(WSL, article 환경): python bridge_rules.py [ids.json]  (ids.json을 주면 그 문항만)"""
import sys, json, re
from collections import Counter
sys.path.insert(0, 'src/track_02/linearrag')
sys.path.insert(0, '.')
from engine import KiwiNER
H = 'scripts/question_construction/finlaw'
items = json.load(open(f'{H}/pilot_pairs.json', encoding='utf-8'))
if len(sys.argv) > 1:
    keep = set(json.load(open(sys.argv[1], encoding='utf-8')))
    items = [x for x in items if x['id'] in keep]
ner = {m: KiwiNER(extract=m) for m in ('nnp', 'noun', 'comp')}
ents = lambda m, t: {e for _, es in ner[m].passage(t) for e in es}
kind = lambda b: ('영문 포함' if re.search(r'[A-Za-z]', b) else '') + ('숫자 포함' if re.search(r'\d', b) else '') or '한글만'
rows = []
for it in items:
    b = it['bridge'].replace(' ', '')          # 엔티티는 공백 없이 붙여 만들어지므로 공백을 빼고 비교
    E = {m: (ents(m, it['p1']), ents(m, it['p2'])) for m in ner}
    E = {m: ({x.replace(' ', '') for x in e1}, {x.replace(' ', '') for x in e2}) for m, (e1, e2) in E.items()}
    E['compsp'] = (E['comp'][0] | E['noun'][0], E['comp'][1] | E['noun'][1])
    r = dict(id=it['id'], bridge=it['bridge'], kind=kind(b))
    for m, (e1, e2) in E.items():
        r[m] = b in e1 and b in e2                                   # 다리 그대로 두 문단의 엔티티
        r[m + '_contain'] = any(b in x for x in e1) and any(b in x for x in e2)   # 다리를 품은 엔티티(더 길게 묶인 것 포함)
        r[m + '_shared'] = bool(e1 & e2)                               # 아무 엔티티든 두 문단이 공유
    rows.append(r)
n = len(rows)
print(f'짝 {n}개 | 다리 종류 {Counter(r["kind"] for r in rows)}')
print('| 규칙 | 다리 그대로 두 문단에서 엔티티 | 다리를 품은 엔티티(더 길게 묶인 것 포함) | 아무 엔티티든 공유 |')
print('|:--|--:|--:|--:|')
for m in ('nnp', 'noun', 'comp', 'compsp'):
    print(f'| {m} | {sum(r[m] for r in rows)/n:.2f} | {sum(r[m+"_contain"] for r in rows)/n:.2f} | {sum(r[m+"_shared"] for r in rows)/n:.2f} |')
for k in ('영문 포함', '숫자 포함', '영문 포함숫자 포함', '한글만'):
    sub = [r for r in rows if r['kind'] == k]
    if sub:
        print(f'  [{k} {len(sub)}짝] 다리 그대로: ' + ', '.join(f'{m} {sum(r[m] for r in sub)/len(sub):.2f}' for m in ('nnp', 'noun', 'comp', 'compsp')))
none = [r for r in rows if not any(r[m] or r[m + '_contain'] for m in ('nnp', 'noun', 'comp', 'compsp'))]
print(f'어느 규칙으로도 다리가 엔티티로 잡히지 않는 짝 {len(none)}: ' + ', '.join(r['bridge'] for r in none[:40]))
json.dump(rows, open(f'{H}/chk/bridge_rules.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
