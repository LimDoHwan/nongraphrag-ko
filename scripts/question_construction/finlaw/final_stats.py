# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""최종 집합 통계(읽기만): 다리의 형태소 규칙 포착률, 단일 도약의 bge-m3 상위 5, 질문·답 길이, 출처 분포.
사용(WSL, article 환경): python final_stats.py"""
import sys, json, re, statistics as st
from collections import Counter
sys.path.insert(0, 'src/track_02/linearrag'); sys.path.insert(0, '.')
from engine import KiwiNER
F = 'scripts/question_construction/finlaw/full'
full = json.load(open(f'{F}/questions_multi151_full.json', encoding='utf-8'))
single = json.load(open(f'{F}/questions_single151.json', encoding='utf-8'))
cm = {c['chunk_id']: c for c in json.load(open(f'{F}/corpus_multi151.json', encoding='utf-8'))}
cs = json.load(open(f'{F}/corpus_single151.json', encoding='utf-8'))
print(f'다중 도약 full {len(full)}, hard {sum(q["hard"] for q in full)}, 다리 필요 {sum(q["bridge_required"] for q in full)}, 단일 도약 {len(single)}')
print(f'질문 글자 수 중앙값: 다중 {st.median(len(q["question"]) for q in full)}, 단일 {st.median(len(q["question"]) for q in single)} | 답 글자 수 중앙값: 다중 {st.median(len(q["answer"]) for q in full)}, 단일 {st.median(len(q["answer"]) for q in single)}')
print('다리 종류:', Counter('영문·숫자 포함' if re.search(r'[A-Za-z0-9]', q['bridge']) else '한글만' for q in full))
print('문서 겹침: 다중 도약 문항이 쓰는 서로 다른 문단', len({d for q in full for d in q['docs']}), '| 서로 다른 문서', len({q['hop1']['doc_id'] for q in full} | {q['hop2']['doc_id'] for q in full}))
ner = {m: KiwiNER(extract=m) for m in ('nnp', 'noun', 'comp')}
ents = lambda m, t: {e.replace(' ', '') for _, es in ner[m].passage(t) for e in es}
rows = []
for q in full:
    b = q['bridge'].replace(' ', ''); p1, p2 = cm[q['docs'][0]]['text'], cm[q['docs'][1]]['text']
    E = {m: (ents(m, p1), ents(m, p2)) for m in ner}
    E['compsp'] = (E['comp'][0] | E['noun'][0], E['comp'][1] | E['noun'][1])
    r = dict(hard=q['hard'])
    for m, (e1, e2) in E.items():
        r[m] = b in e1 and b in e2
        r[m + '_c'] = any(b in x for x in e1) and any(b in x for x in e2)
        r[m + '_s'] = bool(e1 & e2)
    rows.append(r)
for lab, sub in (('full', rows), ('hard', [r for r in rows if r['hard']])):
    n = len(sub)
    print(f'[{lab} {n}] 다리 그대로 두 문단에서 엔티티: ' + ', '.join(f'{m} {sum(r[m] for r in sub)/n:.2f}' for m in ('nnp', 'noun', 'comp', 'compsp'))
          + ' | 다리를 품은 엔티티까지: ' + ', '.join(f'{m} {sum(r[m+"_c"] for r in sub)/n:.2f}' for m in ('nnp', 'noun', 'comp', 'compsp'))
          + f' | 어느 규칙으로도 안 잡힘 {sum(not any(r[m+"_c"] for m in ("nnp","noun","comp","compsp")) for r in sub)}')
import numpy as np, torch
from sentence_transformers import SentenceTransformer
m = SentenceTransformer('BAAI/bge-m3', device='cuda' if torch.cuda.is_available() else 'cpu'); m.max_seq_length = 1024
E = m.encode([c['text'] for c in cs], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
V = m.encode([q['question'] for q in single], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
ids = [c['chunk_id'] for c in cs]
hit = sum(q['docs'][0] in {ids[j] for j in np.argsort(-E @ v)[:5]} for q, v in zip(single, V))
print(f'단일 도약 bge-m3 상위 5: {hit/len(single):.3f}')
