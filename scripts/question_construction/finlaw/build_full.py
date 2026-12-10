# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""151 다중 도약 질문 본 작업: 후보 짝 전체 + BM25 지름길 점검 + 판정 묶음 만들기. 원본은 읽기만 한다.
지름길 = 질문2에서 다리 낱말을 뺀 문장으로 BM25(글자 2-gram, k1 1.5, b 0.75) 검색 시 문단2가 상위 5 안(코퍼스: 151 전체 문단).
BM25를 쓰는 까닭: 기준선 Vanilla RAG(bge-m3)와도, LinearRAG의 형태소 규칙과도 무관한 검색기로 거르기 위함.
사용(WSL): python -I build_full.py pool          -> full/pool.json (모든 짝 + 지름길 여부), 파일럿 valid 63문항의 BM25 재점검
           python -I build_full.py batch N S    -> 지름길 없는 짝에서 묶음 N개(50짝씩)를 번호 S부터 만듦(다리당 한 짝, 이미 쓴 다리 제외)
"""
import sys, os, zipfile, json, re, random
from collections import defaultdict, Counter
import numpy as np
from scipy import sparse
H = 'scripts/question_construction/finlaw'
ROOT = 'data/finlaw_ko/raw/01-1.정식개방데이터'
F = f'{H}/full'
os.makedirs(f'{F}/batches', exist_ok=True); os.makedirs(f'{F}/out', exist_ok=True)


def load151():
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
                        P[str(p['context_id'])] = dict(doc=d['doc_id'], title=d.get('doc_title'), ctx=p['context'])
                        for q in p.get('qas') or []:
                            Q.append(dict(qid=str(q['question_id']), t=q['qa_type'], q=q['question'].strip(),
                                          a=str((q.get('answer') or {}).get('text', '')).strip(), cid=str(p['context_id']), doc=d['doc_id']))
    return Q, P


def bigrams(s):
    out = []
    for w in re.findall(r'[가-힣A-Za-z0-9]+', s.lower()):
        out += [w] if len(w) == 1 else [w[i:i + 2] for i in range(len(w) - 1)]
    return out


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.cv = CountVectorizer(analyzer=bigrams, dtype=np.float32)
        tf = self.cv.fit_transform(texts).tocsr()
        dl = np.asarray(tf.sum(1)).ravel(); avg = dl.mean()
        df = np.asarray((tf > 0).sum(0)).ravel(); N = tf.shape[0]
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avg)
        self.W = sparse.csr_matrix(((tf.data * (k1 + 1) / denom).astype(np.float32), (tf.row, tf.col)), shape=tf.shape).T.tocsr()

    def top(self, queries, k=5, chunk=400):
        res = []
        for s in range(0, len(queries), chunk):
            q = self.cv.transform(queries[s:s + chunk]); q.data[:] = 1
            S = (q.multiply(self.idf).tocsr() @ self.W).toarray()
            idx = np.argpartition(-S, k, axis=1)[:, :k]
            res += [list(r[np.argsort(-S[i, r])]) for i, r in enumerate(idx)]
        return res


bad = re.compile(r'^[\d\s.,%~\-()년월일억만천원조개명배]+$')
ok_bridge = lambda a: 3 <= len(a) <= 15 and not bad.match(a) and re.search(r'[가-힣A-Za-z]', a) and a.lower() not in ('yes', 'no')
ok_ans = lambda a: 2 <= len(a) <= 30 and a.lower() not in ('yes', 'no')
leak = lambda a, q: any(t in q for t in re.findall(r'[가-힣A-Za-z]{2,}', a))

if sys.argv[1] == 'pool':
    Q, P = load151()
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
    pilot = json.load(open(f'{H}/pilot_pairs.json', encoding='utf-8'))
    used = {(x['q1']['qid'], x['q2']['qid']) for x in pilot}
    pool = []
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
                pool.append(dict(bridge=a1, q1=dict(qid=q1['qid'], type=q1['t'], question=q1['q'], answer=q1['a'], cid=q1['cid'], doc=q1['doc']),
                                 q2=dict(qid=q2['qid'], type=q2['t'], question=q2['q'], answer=q2['a'], cid=q2['cid'], doc=q2['doc']),
                                 pilot=(q1['qid'], q2['qid']) in used))
    cids = sorted(P)
    bm = BM25([P[c]['ctx'] for c in cids])
    nb = lambda x: re.sub(r'\s+', ' ', x['q2']['question'].replace(x['bridge'], ' ')).strip()
    T = bm.top([nb(x) for x in pool])
    for x, t in zip(pool, T):
        x['shortcut_bm25'] = x['q2']['cid'] in {cids[j] for j in t}
    json.dump(pool, open(f'{F}/pool.json', 'w', encoding='utf-8'), ensure_ascii=False)
    free = [x for x in pool if not x['shortcut_bm25'] and not x['pilot']]
    print(f'문단 {len(P)}, 짝 {len(pool)} (다리 {len({x["bridge"] for x in pool})}), 지름길(BM25) {sum(x["shortcut_bm25"] for x in pool)/len(pool):.3f}')
    print(f'지름길 없는 짝(파일럿 제외) {len(free)}, 다리 {len({x["bridge"] for x in free})}')
    # 파일럿 valid 63문항 BM25 재점검
    pv = json.load(open(f'{H}/chk/valid_ids.json'))
    pmap = {x['id']: x for x in pilot}
    Tp = bm.top([nb(pmap[i]) for i in pv])
    dense = json.load(open(f'{H}/chk/dense.json'))
    pb = {i: pmap[i]['q2']['cid'] in {cids[j] for j in t} for i, t in zip(pv, Tp)}
    json.dump(pb, open(f'{H}/chk/pilot_bm25.json', 'w'))
    print(f'파일럿 valid {len(pv)}: BM25 지름길 {sum(pb.values())}, bge-m3 지름길 {sum(dense[i]["q2nb_p2"] for i in pv)}, 둘 다 {sum(pb[i] and dense[i]["q2nb_p2"] for i in pv)}')

if sys.argv[1] == 'batch':
    n, start = int(sys.argv[2]), int(sys.argv[3])
    use_all = len(sys.argv) > 4 and sys.argv[4] == 'all'   # 12-09 짜임 변경: 지름길 짝도 포함(지름길은 표시로만 씀)
    Q, P = load151()
    pool = json.load(open(f'{F}/pool.json', encoding='utf-8'))
    usedb = {x['bridge'] for x in json.load(open(f'{H}/pilot_pairs.json', encoding='utf-8'))}   # 파일럿에서 쓴 다리는 다시 쓰지 않음
    mp = f'{F}/batch_map.json'
    bmap = json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else {}
    usedb |= {x['bridge'] for v in bmap.values() for x in v}
    nzb = lambda s: re.sub(r'[\s\W_]', '', s).lower()
    usedn = {nzb(b) for b in usedb}
    random.seed(20261209 + start)
    byb = defaultdict(list)
    for x in pool:
        if (use_all or not x['shortcut_bm25']) and not x['pilot'] and x['bridge'] not in usedb and nzb(x['bridge']) not in usedn:
            byb[x['bridge']].append(x)
    br = sorted(byb); random.shuffle(br)
    need = n * 50
    print(f'남은 다리 {len(br)}, 이번에 {min(need, len(br))}')
    pick = [random.choice(byb[b]) for b in br[:need]]
    for bi in range(n):
        chunk = pick[bi * 50:(bi + 1) * 50]
        if not chunk:
            break
        name = f'w{start + bi:02d}'
        items = []
        with open(f'{F}/batches/{name}.txt', 'w', encoding='utf-8') as f:
            for j, x in enumerate(chunk, 1):
                x = dict(x, id=f'f151_{start + bi:02d}{j:02d}')
                items.append(x)
                f.write(f"### {x['id']}\n다리: {x['bridge']}\n"
                        f"[질문1] {x['q1']['question']}\n[답1] {x['q1']['answer']}\n[문단1] ({P[x['q1']['cid']]['title']}) {P[x['q1']['cid']]['ctx']}\n"
                        f"[질문2] {x['q2']['question']}\n[답2] {x['q2']['answer']}\n[문단2] ({P[x['q2']['cid']]['title']}) {P[x['q2']['cid']]['ctx']}\n\n")
        bmap[name] = items
    json.dump(bmap, open(mp, 'w', encoding='utf-8'), ensure_ascii=False)
    print('묶음:', sorted(bmap)[-n:])
