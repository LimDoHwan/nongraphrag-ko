"""부록 E <표 65>(판례 질문의 두 부분집합). 원고 쪽 tools/law_v2/natural_check.py 를 저장소 경로로 옮긴 것이다(README 9절).
(읽기만 함) 실험 쪽 '자연/억지' 구분(data/law_ko/natural_multi_ids.json, 실험 때 logs/l8_natural_multi_ids.json)에서
판례 B를 상위 5에 찾지 못했는데도 맞힌 비율을 시스템별로 센다. 자연 문항이 B 없이 풀리는지 보기 위함."""
import json, os
from corpora_common import ROOT
os.chdir(ROOT)
raw = json.load(open('data/law_ko/natural_multi_ids.json', encoding='utf-8'))
if isinstance(raw, dict):
    print('ids 파일 키:', list(raw)[:5])
    nat = set(map(str, raw.get('natural') or raw.get('자연') or next(iter(raw.values()))))
else:
    nat = set(map(str, raw))
Q = {str(q['id']): [str(d) for d in q['docs']] for q in json.load(open('data/law_ko/questions_law_multi.json', encoding='utf-8'))}
print(f'자연 {len(nat & set(Q))}, 억지 {len(set(Q) - nat)}')
SYS = [('Vanilla RAG', 'vanillarag'), ('31B 관계 그래프', 'graphrag-org-fix'), ('4B 관계 그래프', 'graphrag-4b-fix'),
       ('LinearRAG comp', 'linearrag-new-comp'), ('통계 사전', 'linearrag-new-gazcomp'), ('31B 증류 사전', 'linearrag-new-gazcomp-llm')]
print('\n| 시스템 | 구분 | 문항 | B를 찾음 | B를 찾았을 때 정답률 | B를 못 찾음 | B를 못 찾았을 때 정답률 |')
print('|:--|:--|--:|--:|--:|--:|--:|')
for name, s in SYS:
    rows = {str(x['id']): x for x in json.load(open(f'results/track_02/{s}_law_multi/predictions.json', encoding='utf-8'))}
    for lab, ids in (('자연', [i for i in Q if i in nat]), ('억지', [i for i in Q if i not in nat])):
        fb = [i for i in ids if Q[i][1] in [str(d) for d in rows[i]['retrieved'][:5]]]
        nb = [i for i in ids if i not in set(fb)]
        acc = lambda L: sum(bool(rows[i]['gpt4o']) for i in L) / len(L) if L else float('nan')
        print(f'| {name} | {lab} | {len(ids)} | {len(fb)} | {acc(fb):.3f} | {len(nb)} | {acc(nb):.3f} |')
# 판례 A만 찾고 B는 못 찾은 문항에서 Vanilla RAG가 맞힌 예(자연) 몇 개
rows = {str(x['id']): x for x in json.load(open('results/track_02/vanillarag_law_multi/predictions.json', encoding='utf-8'))}
ex = [i for i in Q if i in nat and Q[i][0] in [str(d) for d in rows[i]['retrieved'][:5]]
      and Q[i][1] not in [str(d) for d in rows[i]['retrieved'][:5]] and rows[i]['gpt4o']]
print(f'\n자연 문항 중 Vanilla RAG가 A만 찾고 B는 못 찾았는데 맞힌 문항: {len(ex)}')
for i in ex[:6]:
    r = rows[i]
    print(f"- {i} | 질문: {r['question']} | 정답: {r['answer']} | 답: {str(r['prediction'])[:90]}")
