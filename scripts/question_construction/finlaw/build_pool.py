# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""151 금융·법률 문서 기계독해로 MuSiQue식 2단계 질문 시험(파일럿): 후보 짝 만들기와 300짝 표본, 작업자 묶음.
원본은 읽기만 한다. 사용(WSL): python -I build_pool.py
산출: tools/multi151/pilot_pairs.json, tools/multi151/batches/bNN.txt (50짝씩)"""
import os, zipfile, json, re, random
from collections import defaultdict
random.seed(20261209)
ROOT = 'data/finlaw_ko/raw/01-1.정식개방데이터'
OUT = 'scripts/question_construction/finlaw'
Q, P = [], {}
for dp, dn, fn in os.walk(ROOT):
    for f in sorted(fn):
        if not f.endswith('.zip') or '라벨링' not in dp:
            continue
        z = zipfile.ZipFile(os.path.join(dp, f))
        for i in z.infolist():
            if i.is_dir():
                continue
            o = json.loads(z.read(i).decode('utf-8-sig'))
            for d in o['data']:
                for p in d['paragraphs']:
                    P[str(p['context_id'])] = dict(doc=d['doc_id'], title=d.get('doc_title'), src=d.get('doc_source'), ctx=p['context'])
                    for q in p.get('qas') or []:
                        Q.append(dict(qid=str(q['question_id']), t=q['qa_type'], q=q['question'].strip(),
                                      a=str((q.get('answer') or {}).get('text', '')).strip(), cid=str(p['context_id']), doc=d['doc_id']))
bad = re.compile(r'^[\d\s.,%~\-()년월일억만천원조개명배]+$')
ok_bridge = lambda a: 3 <= len(a) <= 15 and not bad.match(a) and re.search(r'[가-힣A-Za-z]', a) and a.lower() not in ('yes', 'no')
ok_ans = lambda a: 2 <= len(a) <= 30 and a.lower() not in ('yes', 'no')
ans = defaultdict(list)
for k, q in enumerate(Q):
    if q['t'] in (1, 4) and ok_bridge(q['a']) and q['a'] in P[q['cid']]['ctx']:
        ans[q['a']].append(k)
hits = defaultdict(list)
for k, q in enumerate(Q):
    if q['t'] not in (1, 4) or not ok_ans(q['a']):
        continue
    s = q['q']; seen = set()
    for i in [0] + [m.end() for m in re.finditer(r'\s+', s)]:
        for L in range(3, 16):
            sub = s[i:i + L]
            if len(sub) < L:
                break
            if sub in ans and sub not in seen:
                seen.add(sub); hits[sub].append(k)
leak = lambda a, q: any(t in q for t in re.findall(r'[가-힣A-Za-z]{2,}', a))
pool = defaultdict(list)
for a1, q2s in hits.items():
    if len({Q[k]['doc'] for k in q2s}) > 5 or len(ans[a1]) > 5:
        continue
    for k1 in ans[a1]:
        q1 = Q[k1]
        if leak(a1, q1['q']):
            continue
        for k2 in q2s:
            q2 = Q[k2]
            if q1['doc'] == q2['doc'] or q2['a'] == a1 or q2['a'] in P[q1['cid']]['ctx'] or a1 not in P[q2['cid']]['ctx']:
                continue
            if q2['a'] not in P[q2['cid']]['ctx'] or q2['a'] in q1['q'] or a1 in q2['a']:
                continue
            pool[a1].append((k1, k2))
print(f'질문 {len(Q)}, 다리 {len(pool)}개, 짝 {sum(len(v) for v in pool.values())}개')
bridges = random.sample(sorted(pool), 300)
items = []
for n, b in enumerate(bridges, 1):
    k1, k2 = random.choice(pool[b])
    q1, q2 = Q[k1], Q[k2]
    items.append(dict(id=f'm151_{n:03d}', bridge=b,
                      q1=dict(qid=q1['qid'], type=q1['t'], question=q1['q'], answer=q1['a'], cid=q1['cid'], doc=q1['doc'], title=P[q1['cid']]['title']),
                      q2=dict(qid=q2['qid'], type=q2['t'], question=q2['q'], answer=q2['a'], cid=q2['cid'], doc=q2['doc'], title=P[q2['cid']]['title']),
                      p1=P[q1['cid']]['ctx'], p2=P[q2['cid']]['ctx']))
os.makedirs(f'{OUT}/batches', exist_ok=True); os.makedirs(f'{OUT}/out', exist_ok=True)
json.dump(items, open(f'{OUT}/pilot_pairs.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for b in range(6):
    with open(f'{OUT}/batches/b{b+1:02d}.txt', 'w', encoding='utf-8') as f:
        for it in items[b * 50:(b + 1) * 50]:
            f.write(f"### {it['id']}\n다리: {it['bridge']}\n"
                    f"[질문1] {it['q1']['question']}\n[답1] {it['q1']['answer']}\n[문단1] ({it['q1']['title']}) {it['p1']}\n"
                    f"[질문2] {it['q2']['question']}\n[답2] {it['q2']['answer']}\n[문단2] ({it['q2']['title']}) {it['p2']}\n\n")
print('저장:', f'{OUT}/pilot_pairs.json', '묶음 6개')
