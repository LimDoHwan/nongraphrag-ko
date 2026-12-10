# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""151 다중 도약 본 작업 검사. 원본은 읽기만 한다. 사용(WSL, article 환경):
  python -I check_full.py collect  -> 판정 집계, 코드 규칙, 아직 점검 안 한 문항의 '문서 없이 답하기' 묶음(full/chk/nodoc_NN.txt)
  python -I check_full.py final    -> 문서 없이 답한 것(full/chk/ans_nodoc_*.json, 파일럿 chk/ans_nodoc.json) 반영,
                                      최종 코퍼스(최종 문항의 문서에 든 모든 문단)에서 BM25 지름길 재점검(반복),
                                      bge-m3 밀집 검색 참고값, full/questions_multi151.json · full/corpus_multi151.json 저장
"""
import sys, os, json, re, glob, random, importlib.util
from collections import Counter
H = 'scripts/question_construction/finlaw'
F = f'{H}/full'; C = f'{F}/chk'
os.makedirs(C, exist_ok=True)
spec = importlib.util.spec_from_file_location('bf', f'{H}/build_full.py')
toks = lambda s, n=2: re.findall(r'[가-힣A-Za-z0-9]{%d,}' % n, s)
nz = lambda s: re.sub(r'[\s\W_]', '', s).lower()


def rules(b, a, r):
    q = r.get('question', ''); bad = []
    if not q.strip().endswith('?'): bad.append('물음표 없음')
    if len(q) > 120: bad.append('120자 초과')
    if b in q or any(t in q for t in toks(b)): bad.append('다리 노출')
    if r.get('answer', '').strip() != a: bad.append('답이 답2와 다름')
    if nz(a) and nz(a) in nz(q): bad.append('답 노출')
    if any(t in q for t in toks(a, 3)): bad.append('답 일부 노출')
    return bad


def gather():
    bmap = json.load(open(f'{F}/batch_map.json', encoding='utf-8'))
    items = {x['id']: x for v in bmap.values() for x in v}
    outs = {}
    for p in sorted(glob.glob(f'{F}/out/o*.json')):
        for r in json.load(open(p, encoding='utf-8')):
            outs[r['id']] = r
    # 파일럿: valid이고 BM25(126k) 지름길이 아닌 문항을 같은 꼴로 합침
    pilot = {x['id']: x for x in json.load(open(f'{H}/pilot_pairs.json', encoding='utf-8'))}
    pouts = {}
    for n in range(1, 7):
        for r in json.load(open(f'{H}/out/o{n:02d}.json', encoding='utf-8')):
            pouts[r['id']] = r
    pb = json.load(open(f'{H}/chk/pilot_bm25.json'))
    for i, sc in pb.items():
        if True:   # 12-09 짜임 변경: 지름길은 표시로만 쓰므로 파일럿 valid 63문항을 모두 넘김
            x = pilot[i]
            items[i] = dict(id=i, bridge=x['bridge'], q1={k: x['q1'][k] for k in ('qid', 'type', 'question', 'answer', 'cid', 'doc')},
                            q2={k: x['q2'][k] for k in ('qid', 'type', 'question', 'answer', 'cid', 'doc')}, pilot=True, shortcut_bm25=sc)
            outs[i] = pouts[i]
    return bmap, items, outs


mode = sys.argv[1]
bmap, items, outs = gather()
judged = [i for i in items if i in outs]
valid = [i for i in judged if outs[i].get('valid')]
viol = {i: rules(items[i]['bridge'], items[i]['q2']['answer'], outs[i]) for i in valid}
ok = [i for i in valid if not viol[i]]
newb = [i for i in judged if i.startswith('f151')]
print(f'묶음 {len(bmap)}개, 판정 {len(newb)}짝(본 작업) + 파일럿 이월 {len(judged) - len(newb)}')
print(f'valid {len(valid)} (본 작업 {sum(i.startswith("f151") for i in valid)}, 비율 {sum(i.startswith("f151") for i in valid)/max(1,len(newb)):.2f}) → 코드 규칙 통과 {len(ok)}')
print('위반:', Counter(v for vs in viol.values() for v in vs))
for i in [i for i in valid if viol[i]][:10]:
    print(f'  {i} {viol[i]} | 다리 {items[i]["bridge"]} | {outs[i]["question"]}')
# 겹침: 띄어쓰기를 뺀 다리가 같거나, 같은 원 질문(질문1·질문2)을 다시 쓴 문항 → 먼저 나온 것만 남김
seen, dup = {}, []
for i in sorted(ok, key=lambda i: (not i.startswith('m151'), i)):
    keys = [('b', nz(items[i]['bridge'])), ('q1', items[i]['q1']['qid']), ('q2', items[i]['q2']['qid'])]
    hit = [seen[k] for k in keys if k in seen]
    if hit:
        dup.append((i, hit[0]))
    else:
        for k in keys:
            seen[k] = i
if dup:
    print(f'겹침으로 뺀 문항 {len(dup)}:', [(a, b, items[a]['bridge']) for a, b in dup])
ok = [i for i in ok if i not in {a for a, _ in dup}]
print(f'겹침을 뺀 문항 {len(ok)}')

# 문서 없이 답한 것 모으기
nd = {}
for p in glob.glob(f'{C}/ans_nodoc_*.json'):
    for r in json.load(open(p, encoding='utf-8')):
        nd[r['id']] = r.get('prediction', '')
for r in json.load(open(f'{H}/chk/ans_nodoc.json', encoding='utf-8')):
    nd.setdefault(r['id'], r.get('prediction', ''))

if mode == 'collect':
    todo = [i for i in ok if i not in nd]
    done = len(glob.glob(f'{C}/nodoc_*.txt'))
    for k in range(0, len(todo), 150):
        with open(f'{C}/nodoc_{done + k // 150 + 1:02d}.txt', 'w', encoding='utf-8') as f:
            for i in todo[k:k + 150]:
                f.write(f'### {i}\n질문: {outs[i]["question"]}\n\n')
    print(f'문서 없이 답하기 새 묶음: {len(todo)}문항 → nodoc_{done + 1:02d}부터')

if mode in ('leakprep', 'final'):
    corr = lambda pred, a: bool(nz(a)) and nz(a) in nz(pred)
    miss = [i for i in ok if i not in nd]
    if miss:
        sys.exit(f'[멈춤] 문서 없이 답하기가 안 된 문항 {len(miss)}개 — collect 후 점검 먼저')
    nodoc_hit = [i for i in ok if corr(nd[i], items[i]['q2']['answer'])]
    keep = sorted(i for i in ok if i not in set(nodoc_hit))
    print(f'문서 없이 맞힘 {len(nodoc_hit)} → {len(keep)}')

if mode == 'leakprep':   # 다리를 동의어·번역어·약어·뜻풀이로 드러냈는지 검토자에게 넘길 묶음
    with open(f'{C}/leak_review.txt', 'w', encoding='utf-8') as f:
        for i in keep:
            f.write(f'### {i}\n다리: {items[i]["bridge"]}\n질문: {outs[i]["question"]}\n\n')
    print('검토 묶음:', f'{C}/leak_review.txt', len(keep), '문항')

if mode == 'final':
    bf = importlib.util.module_from_spec(spec); sys.argv = ['x', 'none']; spec.loader.exec_module(bf)   # load151, BM25 재사용
    lk = f'{C}/leak_result.json'
    if os.path.exists(lk):
        leak = {r['id'] for r in json.load(open(lk, encoding='utf-8')) if r.get('leak')}
        print(f'다리 드러냄(검토자 판정)으로 뺀 문항 {len(leak & set(keep))}')
        keep = [i for i in keep if i not in leak]
    else:
        print('[주의] 다리 드러냄 검토 결과가 없음 — 검토 전 값')
    print(f'다중 도약 full {len(keep)}')
    Q, P = bf.load151()
    # 단일 도약 300: 검증 분할의 정답 구간 추출형에서 문서당 1문항(행정문서 single과 같은 방식), 다중 도약 문서는 제외, 시드 42
    import zipfile
    vz = zipfile.ZipFile(f'{bf.ROOT}/Validation/02.라벨링데이터/VL_1.정답경계 추출형.zip')
    vd = json.loads(vz.read([n for n in vz.namelist() if n.endswith('.json')][0]).decode('utf-8-sig'))['data']
    mdocs = {items[i]['q1']['doc'] for i in keep} | {items[i]['q2']['doc'] for i in keep}
    bydoc = {}
    for d in vd:
        if d['doc_id'] in mdocs:
            continue
        for p in d['paragraphs']:
            for q in p.get('qas') or []:
                a = str((q.get('answer') or {}).get('text', '')).strip()
                if 2 <= len(a) <= 30 and a in p['context']:
                    bydoc.setdefault(d['doc_id'], []).append(dict(qid=str(q['question_id']), question=q['question'].strip(), answer=a,
                                                                cid=str(p['context_id']), doc=d['doc_id']))
    random.seed(42)
    sdocs = random.sample(sorted(bydoc), 300)
    single = [random.choice(bydoc[d]) for d in sdocs]
    # 코퍼스: 정답 문단 + 방해 문단 1만 개(정답 문단을 뺀 151 전체에서 무작위, 시드 42) — 행정문서와 같은 방식, 두 코퍼스가 방해 문단을 공유
    gm = sorted({items[i]['q1']['cid'] for i in keep} | {items[i]['q2']['cid'] for i in keep})
    gs = sorted({s['cid'] for s in single})
    random.seed(42)
    distract = random.sample(sorted(set(P) - set(gm) - set(gs)), 10000)
    cm, cs = gm + distract, gs + distract
    # 표시 1: hard = bge-m3 상위 5에 답 문단(문단2)이 없음(행정문서 hard와 같은 정의). 표시 2: 다리 필요 = BM25(질문2 − 다리)로 문단2가 상위 5에 없음
    import numpy as np, torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer('BAAI/bge-m3', device='cuda' if torch.cuda.is_available() else 'cpu'); m.max_seq_length = 1024
    E = m.encode([P[c]['ctx'] for c in cm], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    V = m.encode([outs[i]['question'] for i in keep], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    top = {i: {cm[j] for j in np.argsort(-E @ v)[:5]} for i, v in zip(keep, V)}
    bm = bf.BM25([P[c]['ctx'] for c in cm])
    nb = lambda x: re.sub(r'\s+', ' ', x['q2']['question'].replace(x['bridge'], ' ')).strip()
    tb = {i: {cm[j] for j in t} for i, t in zip(keep, bm.top([nb(items[i]) for i in keep]))}
    out = []
    for k, i in enumerate(keep, 1):
        x = items[i]
        out.append(dict(id=f'mh151_{k:03d}', src_id=i, question=outs[i]['question'], answer=x['q2']['answer'],
                        docs=[x['q1']['cid'], x['q2']['cid']], bridge=x['bridge'],
                        hard=x['q2']['cid'] not in top[i], bridge_required=x['q2']['cid'] not in tb[i],
                        dense_both_top5=x['q1']['cid'] in top[i] and x['q2']['cid'] in top[i],
                        hop1=dict(qid=x['q1']['qid'], question=x['q1']['question'], answer=x['q1']['answer'], doc_id=x['q1']['doc']),
                        hop2=dict(qid=x['q2']['qid'], question=x['q2']['question'], answer=x['q2']['answer'], doc_id=x['q2']['doc']),
                        sampled_from=('파일럿(전체 후보)' if i.startswith('m151') else '1차(지름길 없는 짝만)' if int(i[5:7]) <= 10 else '2차부터(전체 후보)'),
                        question_type='multi-hop (bridge composition)', source='AI Hub 151 금융·법률 문서 기계독해, MuSiQue식 단일 도약 질문 합성',
                        writer='claude-opus-5-5 (원고 쪽 Claude Code 하위 작업자가 판정·합성)'))
    n = len(out)
    hard = [o for o in out if o['hard']]
    print(f'다중 도약 full {n} | hard {len(hard)} | 다리 필요 {sum(o["bridge_required"] for o in out)} | hard이면서 다리 필요 {sum(o["hard"] and o["bridge_required"] for o in out)}')
    print(f'  bge-m3 두 문단 모두 상위 5(full) {sum(o["dense_both_top5"] for o in out)/n:.3f}')
    print('  뽑은 곳별:', Counter((o['sampled_from'], o['hard'], o['bridge_required']) for o in out))
    sq = [dict(id=f'sh151_{k:03d}', question=s['question'], answer=s['answer'], docs=[s['cid']], qid=s['qid'], doc_id=s['doc'],
               question_type='single-hop', source='AI Hub 151 검증 분할 정답경계 추출형 원 질문(문서당 1문항, 시드 42)') for k, s in enumerate(single, 1)]
    dump = lambda obj, name: json.dump(obj, open(f'{F}/{name}', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    dump(out, 'questions_multi151_full.json'); dump(hard, 'questions_multi151_hard.json'); dump(sq, 'questions_single151.json')
    cj = lambda cids: [dict(chunk_id=c, doc_id=P[c]['doc'], title=P[c]['title'], text=P[c]['ctx']) for c in cids]
    json.dump(cj(cm), open(f'{F}/corpus_multi151.json', 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump(cj(cs), open(f'{F}/corpus_single151.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'코퍼스: 다중 도약 {len(gm)} + {len(distract)} = {len(cm)}, 단일 도약 {len(gs)} + {len(distract)} = {len(cs)}')
    print('저장: questions_multi151_full.json, questions_multi151_hard.json, questions_single151.json, corpus_multi151.json, corpus_single151.json')
