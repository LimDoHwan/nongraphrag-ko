# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""151 파일럿 검사. 원본은 읽기만 한다. 사용(WSL, article 환경):
  python -I check_pilot.py check   -> 코드 규칙, 밀집 검색 점검(bge-m3, 코퍼스 1만 문단), chk/nodoc.txt
  python -I check_pilot.py final   -> chk/ans_nodoc.json(문서 없이 답한 것)을 읽어 최종 집계와 표본
"""
import sys, os, json, re, random, zipfile
from collections import Counter
H = 'scripts/question_construction/finlaw'
ROOT = 'data/finlaw_ko/raw/01-1.정식개방데이터'
mode = sys.argv[1]
items = {x['id']: x for x in json.load(open(f'{H}/pilot_pairs.json', encoding='utf-8'))}
outs = {}
for n in range(1, 7):
    p = f'{H}/out/o{n:02d}.json'
    if os.path.exists(p):
        for r in json.load(open(p, encoding='utf-8')):
            outs[r['id']] = r
miss = sorted(set(items) - set(outs))
print(f'판정 {len(outs)}/{len(items)}', f'(빠짐 {len(miss)}: {miss[:5]})' if miss else '')
toks = lambda s, n=2: re.findall(r'[가-힣A-Za-z0-9]{%d,}' % n, s)
nz = lambda s: re.sub(r'[\s\W_]', '', s).lower()


def rules(it, r):
    q, b, a = r.get('question', ''), it['bridge'], it['q2']['answer']
    bad = []
    if not q.strip().endswith('?'): bad.append('물음표 없음')
    if len(q) > 120: bad.append('120자 초과')
    if b in q or any(t in q for t in toks(b)): bad.append('다리 노출')
    if r.get('answer', '').strip() != a: bad.append('답이 답2와 다름')
    if nz(a) and nz(a) in nz(q): bad.append('답 노출')
    if any(t in q for t in toks(a, 3)): bad.append('답 일부 노출')
    return bad


valid = [i for i in items if outs.get(i, {}).get('valid')]
print(f"valid {len(valid)} / 판정 {len(outs)} | same false {sum(1 for r in outs.values() if not r.get('same'))}, natural false {sum(1 for r in outs.values() if r.get('same') and not r.get('natural'))}")
viol = {i: rules(items[i], outs[i]) for i in valid}
ok = [i for i in valid if not viol[i]]
print(f'코드 규칙 통과 {len(ok)} / {len(valid)} | 위반 종류 {Counter(v for vs in viol.values() for v in vs)}')
for i in [i for i in valid if viol[i]][:8]:
    print(f'  위반 {i} {viol[i]} | 다리 {items[i]["bridge"]} | {outs[i]["question"]}')

if mode == 'check':
    import numpy as np, torch
    from sentence_transformers import SentenceTransformer
    random.seed(20261209)
    P = {}
    for dp, dn, fn in os.walk(ROOT):
        for f in sorted(fn):
            if f.endswith('.zip') and '라벨링' in dp:
                z = zipfile.ZipFile(os.path.join(dp, f))
                for i in z.infolist():
                    if not i.is_dir():
                        for d in json.loads(z.read(i).decode('utf-8-sig'))['data']:
                            for p in d['paragraphs']:
                                P[str(p['context_id'])] = (d['doc_id'], p['context'])
    docs = {it['q1']['doc'] for it in items.values()} | {it['q2']['doc'] for it in items.values()}
    core = [c for c, (d, _) in P.items() if d in docs]
    rest = sorted(c for c, (d, _) in P.items() if d not in docs)
    corpus = core + random.sample(rest, max(0, 10000 - len(core)))
    for it in items.values():
        assert it['q1']['cid'] in corpus and it['q2']['cid'] in corpus
    os.makedirs(f'{H}/chk', exist_ok=True)
    json.dump(corpus, open(f'{H}/chk/corpus_ids.json', 'w'), ensure_ascii=False)
    print(f'코퍼스 {len(corpus)}문단 (파일럿 문서의 문단 {len(core)} + 무작위 {len(corpus) - len(core)})')
    m = SentenceTransformer('BAAI/bge-m3', device='cuda' if torch.cuda.is_available() else 'cpu')
    m.max_seq_length = 1024
    E = m.encode([P[c][1] for c in corpus], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.save(f'{H}/chk/emb_corpus.npy', E)
    idx = {c: k for k, c in enumerate(corpus)}
    def top5(qs):
        V = m.encode(qs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return [[corpus[j] for j in np.argsort(-E @ v)[:5]] for v in V]
    res = {}
    T_comp = top5([outs[i]['question'] for i in ok])
    T_q2nb = top5([re.sub(r'\s+', ' ', items[i]['q2']['question'].replace(items[i]['bridge'], ' ')).strip() for i in ok])
    T_q2 = top5([items[i]['q2']['question'] for i in ok])
    T_q1 = top5([items[i]['q1']['question'] for i in ok])
    for k, i in enumerate(ok):
        it = items[i]; c1, c2 = it['q1']['cid'], it['q2']['cid']
        res[i] = dict(comp_p1=c1 in T_comp[k], comp_p2=c2 in T_comp[k], q2nb_p2=c2 in T_q2nb[k], q2_p2=c2 in T_q2[k], q1_p1=c1 in T_q1[k])
    json.dump(res, open(f'{H}/chk/dense.json', 'w'), ensure_ascii=False, indent=1)
    n = len(ok)
    f = lambda k: sum(r[k] for r in res.values()) / n
    print(f'밀집 검색 상위 5 (n={n}):')
    print(f'  합친 질문으로 문단1 {f("comp_p1"):.3f}, 문단2 {f("comp_p2"):.3f}, 둘 다 {sum(r["comp_p1"] and r["comp_p2"] for r in res.values())/n:.3f}')
    print(f'  [지름길] 다리를 뺀 질문2로 문단2 {f("q2nb_p2"):.3f} | 참고: 원래 질문2로 문단2 {f("q2_p2"):.3f}, 원래 질문1로 문단1 {f("q1_p1"):.3f}')
    with open(f'{H}/chk/nodoc.txt', 'w', encoding='utf-8') as fo:
        for i in ok:
            fo.write(f'### {i}\n질문: {outs[i]["question"]}\n\n')
    print('문서 없이 답하기 묶음:', f'{H}/chk/nodoc.txt', len(ok), '문항')

if mode == 'final':
    res = json.load(open(f'{H}/chk/dense.json', encoding='utf-8'))
    nd = {r['id']: r.get('prediction', '') for r in json.load(open(f'{H}/chk/ans_nodoc.json', encoding='utf-8'))}
    corr = lambda pred, a: bool(nz(a)) and nz(a) in nz(pred)
    nodoc_ok = {i: corr(nd.get(i, ''), items[i]['q2']['answer']) for i in ok}
    final = [i for i in ok if not nodoc_ok[i]]
    clean = [i for i in final if not res[i]['q2nb_p2']]
    n = len(final)
    print(f'문서 없이 맞힘 {sum(nodoc_ok.values())} / {len(ok)} → 남은 {n}')
    print(f'남은 문항 중 다리를 뺀 질문2로 문단2가 상위 5에 드는 문항(지름길) {sum(res[i]["q2nb_p2"] for i in final)} → 지름길 없는 문항 {len(clean)}')
    print(f'남은 문항에서 밀집 검색이 두 문단을 다 찾는 비율 {sum(res[i]["comp_p1"] and res[i]["comp_p2"] for i in final)/max(1,n):.3f}')
    print(f'수율: 300짝 → valid {len(valid)} → 규칙 {len(ok)} → 문서 없이 못 맞힘 {n} → 지름길 없음 {len(clean)}')
    json.dump(dict(final=final, clean=clean), open(f'{H}/chk/final_ids.json', 'w'), ensure_ascii=False)
    random.seed(1)
    for i in random.sample(clean, min(8, len(clean))):
        it = items[i]
        print(f"\n- {i} 다리 [{it['bridge']}]\n  Q1: {it['q1']['question']} → {it['q1']['answer']}\n  Q2: {it['q2']['question']} → {it['q2']['answer']}\n  합친 질문: {outs[i]['question']}\n  밀집 검색: 문단1 {res[i]['comp_p1']}, 문단2 {res[i]['comp_p2']}")
