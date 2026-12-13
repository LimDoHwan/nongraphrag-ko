# 데이터 딕셔너리: 문항별 결과 CSV

작성 2026-11-02. 제출 자료의 "데이터 파일(CSV)"과 "변수 코드북(Data Dictionary)"에 해당한다. CSV는 공개 저장소 `nongraphRAG-ko`의 `analysis/item_level_csv.py`로 만들며, 원천은 같은 저장소의 문항별 결과 파일이다(새 실행 없음).

- 2026-12-07: 관계 그래프 두 시스템(HippoRAG2 31B·4B 그래프)의 행을 원본 방식 질의 단계로 다시 낸 결과로 바꿨다(README 8절).
- 2026-12-10: 금융·법률 문서(finlaw)와 판례(law)의 문항별 결과를 같은 형식으로 더했다(공유 문서 110절). wiki_ko·admin의 행은 그대로이고 두 코퍼스의 행은 그 뒤에 붙는다.
- 2026-12-12: **admin_full·admin_hard를 행정문서 다중 도약의 새 집합(312·87문항, 원고 39단계)으로 바꿨다**(공유 문서 132절). 새 집합에서 실행한 시스템만 행이 있고(4.1절), 스윕과 스윕 확인용은 한 스레드 계수 시험의 값이다(5절). 옛 집합(279·103문항)의 행은 뺐다(2026-12-10 이전에 낸 파일과 git 이력에 있음). `문항별결과_시스템.csv`의 wiki_ko·admin single·금융·법률 문서·판례 행과 `문항별결과_스윕.csv`의 금융·법률 문서·판례 행은 2026-12-10에 낸 파일과 바이트 단위로 같다. admin single의 스윕 행과 `문항별결과_스윕확인용.csv`는 한 스레드 계수 시험의 값으로 모두 바뀌었다. 원고 대응 표기는 원고 39단계의 번호이다(이 파일이 가리키는 표 번호는 34단계와 같다).

## 1. 파일

| 파일 | 행 수 | 한 행의 단위 | 원고 대응 |
|:--|--:|:--|:--|
| `문항별결과_시스템.csv` | 93,626 | 집합 × 시스템 × 문항. wiki_ko·admin single 66,300행(51개 시스템 × 1,300문항), admin full·hard 6,783행(17개 시스템 × 399문항: 응답이 있는 12개 + 검색만 있는 comp 검색 조정 5개 구성), 금융·법률 문서 7,777행(11개 시스템 × 707문항), 판례 12,766행(13개 시스템 × 982문항) | 제4장 <표 19>(wiki_ko·admin), <표 27>(금융·법률 문서), <표 28>(판례), 공개 저장소의 통합 결과표(`RESULTS.md`). 같은 집합 안의 시스템 사이 짝지은 검정(정확 McNemar, <표 20>~<표 24>, <표 29>~<표 32>. <표 31>의 사건번호 규칙 두 조건은 검색만 하여 이 파일에 없다)도 이 파일로 다시 계산할 수 있다 |
| `문항별결과_스윕.csv` | 210,144 | 집합 × 계열 × 문단 가중 계수 × 문항 (8개 계열 × 11단계). admin 61,512행(699문항), 금융·법률 문서 62,216행(707문항), 판례 86,416행(982문항) | 제4장 <표 26>·<그림 4>와 제5절 1항의 부트스트랩 문단(admin), <표 33>과 부록 D 제2절(세 코퍼스), 계수별 R@5 원자료(원고에는 싣지 않음) |
| `문항별결과_스윕확인용.csv` | 2,796 | 집합 × 계열 × 계수 × 문항 (4개 점 × admin 699문항) | 제4장 제5절 본문의 확인용 GPT-Acc(admin만) |

- 인코딩은 UTF-8(BOM 포함), 구분자는 쉼표이다. 첫 줄은 열 이름이다.
- 평가 집합의 문항 수: wiki_ko 1,000 / admin_single 300 / admin_full 312 / admin_hard 87 / finlaw_single 300 / finlaw_full 303 / finlaw_hard 104 / law_single 300 / law_multi 422 / law_hard 260.
- **질의·정답 문장과 모델 출력은 넣지 않았다.** admin single, finlaw single, law single의 질의·정답은 AI 허브 원본 질의응답이라 재배포할 수 없으므로, 모든 파일에서 문항은 ID로만 식별한다. 문장이 필요하면 아래 3절의 파일로 연결한다.
- 시스템별 정답률은 각 파일을 `dataset`·`system`(또는 `series`·`passage_node_weight`)으로 묶어 지표 열을 평균하면 된다. Contain과 R@5는 빈칸을 뺀 평균이다.

## 2. 열 정의

### 2.1 `문항별결과_시스템.csv`

| 열 | 자료형 | 정의 | 코딩·단위 | 빈칸 |
|:--|:--|:--|:--|:--|
| `dataset` | 문자 | 평가 집합 | `wiki_ko`, `admin_single`, `admin_full`, `admin_hard`, `finlaw_single`, `finlaw_full`, `finlaw_hard`, `law_single`, `law_multi`, `law_hard` (원고의 wiki_ko와 각 코퍼스의 단일 도약 집합, 다중 도약 혼합 집합, 탐색 필수 집합. 원고 표기로는 admin·finlaw의 single·full·hard, law의 single·multi·hard) | 없음 |
| `system_no` | 문자 | 시스템 번호 | `1`~`41` = `analysis/systems.csv`의 `no`(통합 결과표 `RESULTS.md`의 행 순서), `E1`~`E10` = `analysis/systems_explore.csv`의 행 순서(☆ 탐색 조건), `L1`·`L2` = 판례의 대조 그래프 두 개(4.2절). 같은 시스템은 모든 집합에서 같은 번호이다 | 없음 |
| `system` | 문자 | 시스템 이름 | 통합 결과표(`RESULTS.md`)의 행 이름에서 ◆·☆ 표시를 뺀 것. 원고 이름과의 대응은 4절 | 없음 |
| `system_group` | 문자 | 시스템 구분 | `비교 시스템(◆)` = 원고의 10개 비교 시스템 / `기타 시스템` = 통합 결과표의 나머지 31개 / `탐색 조건(☆)` = wiki_ko·admin의 탐색 조건 / `추가 시스템` = 금융·법률 문서와 판례에서 10개 비교 시스템에 더한 compsp(원고 제3장 제3절 4항. 같은 시스템이 wiki_ko·admin에서는 탐색 조건 E1) / `대조 조건(판례)` = 사건번호 엔티티를 지운 관계 그래프 두 개 | 없음 |
| `answer_max_tokens` | 정수 | 응답 생성의 출력 한도(토큰) | `2000` = ◆와 같은 응답 조건 / `256` = 일부 답이 잘린 조건이라 GPT-Acc·Contain은 참고값(통합 결과표의 설명). 금융·법률 문서와 판례의 행은 모두 2000 | 없음 |
| `question_id` | 문자 | 문항 ID | 3절 | 없음 |
| `gpt_acc` | 정수(0/1) | GPT-Acc: gpt-4o가 응답이 정답과 의미상 일치한다고 판정했는지(온도 0, 같은 질의·정답·응답은 한 번만 판정하고 재사용). wiki_ko·admin single은 2026년 6월부터 12월 사이에 판정하였다. admin full·hard(새 집합)는 2026-12-11~12에 `gpt-4o-2024-08-06`을 지정해 판정하였다. 6~10월 판정은 모델 별칭으로 호출하였고 세부 버전은 2026-09-14~15 판정분만 `gpt-4o-2024-08-06`으로 확인하였다. 관계 그래프 두 시스템의 응답 156건은 12월에 판정하였다. 판례는 2026-12-09, 금융·법률 문서는 2026-12-10에 판정하였다. 12월 판정은 모두 `gpt-4o-2024-08-06`을 지정해 호출하였고 응답의 모델 값도 같았다 | 1 = 정답, 0 = 오답 | **admin full·hard의 comp 검색 조정 다섯 구성(24·25·26·27·29번)은 빈칸**(응답을 생성하지 않고 검색만 함) |
| `contain` | 정수(0/1) | Contain: 조사를 떼고 정규화한 정답 문자열이 응답 안에 들어 있는지 | 1 = 포함, 0 = 미포함 | **law_single은 모든 행이 빈칸.** 정답이 문장형 설명이어서 원고가 Contain을 산출하지 않는다(<표 28>의 주). admin full·hard의 검색만 있는 다섯 구성도 빈칸 |
| `r5` | 정수(0/1) | R@5: 문항의 정답 근거 문서가 **모두** 검색 상위 5개 안에 있는지(단일 도약 집합은 정답 문서 1개) | 1 = 모두 포함, 0 = 아님 | **wiki_ko는 모든 행이 빈칸.** 번역 코퍼스에서 정답 근거 문서 대응을 산출할 수 없다(제3장 제2절). admin_hard, finlaw_hard, law_hard의 Vanilla RAG는 hard의 정의(밀집 검색 상위 5개에 문서 B 없음)상 모두 0이며 빈칸이 아니다 |

### 2.2 `문항별결과_스윕.csv` (검색만 실행, LLM 응답 없음)

| 열 | 자료형 | 정의 | 코딩·단위 | 빈칸 |
|:--|:--|:--|:--|:--|
| `dataset` | 문자 | 평가 집합 | `admin_single`, `admin_full`, `admin_hard`, `finlaw_single`, `finlaw_full`, `finlaw_hard`, `law_single`, `law_multi`, `law_hard` | 없음 |
| `series` | 문자 | 계열 | 5절의 계열 이름(원고 28단계까지 부록 F에 실었던 계수별 R@5 표의 열 이름). 세 코퍼스에서 같은 이름을 쓴다 | 없음 |
| `base_system` | 문자 | 계열이 쓰는 추출 방식의 시스템 이름 | 2.1의 `system` 값. 계수 0.05가 이 시스템의 기본 설정이다 | 없음 |
| `prf_sentence` | 정수(0/1) | PRF(문장) 사용 여부 | 1 = 사용, 0 = 사용하지 않음 | 없음 |
| `passage_node_weight` | 실수 | 문단 가중 계수 | 0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 5.0 (참조 구현 기본값 0.05) | 없음 |
| `question_id` | 문자 | 문항 ID | 3절 | 없음 |
| `r5` | 정수(0/1) | R@5 (2.1과 같은 정의) | 1 = 모두 포함, 0 = 아님 | 없음 |

계수 0.05의 행은 스윕 실행에서 함께 낸 값이다. 그래서 `문항별결과_시스템.csv`의 기본 행과 최대 1문항 다를 수 있다(원고 28단계까지 부록 F의 주에 적었던 점이다. 29단계부터 그 표는 원고에 싣지 않는다). 금융·법률 문서와 판례에서는 PRF를 켜지 않은 여섯 계열 × 집합 36곳 가운데 finlaw_single의 31B 증류 사전 1문항만 달랐다.

### 2.3 `문항별결과_스윕확인용.csv`

열은 `dataset`, `series`, `passage_node_weight`, `question_id`, `gpt_acc`, `contain`, `r5`이며 정의는 2.1·2.2와 같다. 응답 조건은 ◆와 같다(출력 한도 2,000). 빈칸은 없다.

## 3. 문항 ID

| 집합 | ID 형식 | 문항 정보가 있는 파일(공개 저장소) |
|:--|:--|:--|
| wiki_ko | 2WikiMultiHopQA의 문항 ID(32자리 16진수) | `data/2wiki_ko/questions.json`의 `id` (한국어 번역 질의·정답 포함) |
| admin_single | `sgl_0`~`sgl_299` | `data/admin_ko/questions_admin_single_ids.json`: (문항 ID, AI 허브 문서 ID, 원본 질의응답 순번). 질의·정답 문장은 AI 허브 원천 데이터에서 복원한다(README) |
| admin_full | `adm2_001`~`adm2_312` | `data/admin_ko/questions_admin2_full.json`의 `id` (합성 질의. `hop1`·`hop2`는 AI 허브 원 질문 ID와 문단 ID만, 원 질문 문장은 `scripts/build_corpus_from_ids.py`로 복원) |
| admin_hard | admin_full 가운데 87개 | `data/admin_ko/questions_admin2_hard.json`의 `id` (admin_full의 `hard`가 참인 문항). 결과는 admin_full의 결과와 같은 응답을 자른 것이다 |
| finlaw_single | `sh151_001`~`sh151_300` | `data/finlaw_ko/questions_single151_ids.json`: (문항 ID, AI 허브 질문 ID `qid`, 문서 ID, 정답 문단 `docs`). 질의·정답 문장은 AI 허브 원천 데이터(일련번호 71610)에서 `scripts/build_corpora_from_ids.py`로 복원한다 |
| finlaw_full | `mh151_001`~`mh151_303` | `data/finlaw_ko/questions_multi151_full.json`의 `id` (합성 질의. 작성 모델은 각 문항의 `writer`) |
| finlaw_hard | finlaw_full 가운데 104개 | `data/finlaw_ko/questions_multi151_hard.json`의 `id` |
| law_single | `lsg_QA_` + AI 허브 질의응답 번호 | `data/law_ko/questions_law_single_ids.json`: (문항 ID, 정답 판례 `supporting_facts` 등). 질의·정답 문장은 AI 허브 원천 데이터(일련번호 71723)의 질의응답 파일에서 복원한다 |
| law_multi | `law2_0`~`law2_711` 사이의 비연속 422개 | `data/law_ko/questions_law_multi.json`의 `id` (작성한 질의. 작성 모델은 각 문항의 `writer`) |
| law_hard | law_multi 가운데 260개 | `data/law_ko/questions_law_hard_ids.json`(Vanilla RAG 상위 5개에 판례 B가 없는 문항. 공개본 `load_dataset("law_multi_hard")`와 같다). 결과는 law_multi의 결과 파일에서 자른다 |

## 4. 시스템 이름과 원고 조건 이름의 대응, 원천 파일

원천 파일은 공개 저장소의 `results/track_02/{폴더}/predictions.json`이다. 열의 대응: `gpt4o` → `gpt_acc`, `contain` → `contain`, `supporting`·`retrieved` → `r5`. 

### 4.1 wiki_ko와 admin

`{집합}`은 `admin_single`이다. 2번·3번의 폴더는 2026-12-07에 원본 방식 질의 단계로 다시 낸 결과이다(이전 폴더 `graphrag-org_*`, `graphrag-4b_admin_single`, `graphrag-4bv2_wiki_ko`도 저장소에 남아 있으나 이 CSV에는 쓰지 않는다).

**admin_full·admin_hard(새 집합)의 원천 파일**은 `results/track_02/admin2_seq1/{admin 폴더}_admin2_full.json`·`_admin2_hard.json`이다(폴더 이름은 아래 표의 admin 폴더에서 `_{집합}`을 뺀 것). 응답이 있는 시스템은 1·2·3·4·5·6·9·13·15·28번과 E1·E9의 12개이다. 검색만 있는 comp 검색 조정 다섯 구성의 상위 5는 `results/track_02/p1_retrieval_seq1/admin2_linearrag-new-comp-pnw{0.5,1}-prf0.6_admin2_{full|hard}.json`(26·27번)과 한 스레드 계수 시험 `results/track_02/pnw_sweep_admin2_seq1/`(24·25번 = `comp_*`의 계수 0.5·1.0, 29번 = `comp_prf_*`의 계수 1.0)이다. 나머지 시스템은 새 집합에서 실행하지 않아 행이 없다.

| system_no | system | system_group | answer_max_tokens | 통합 결과표(`RESULTS.md`) 행 이름 | 제4장 <표 19> 행 이름 | wiki_ko 폴더 | admin 폴더 |
|:--|:--|:--|--:|:--|:--|:--|:--|
| 1 | Vanilla RAG | 비교 시스템(◆) | 2000 | Vanilla RAG ◆ | Vanilla RAG | `vanillarag_wiki_ko` | `vanillarag_{집합}` |
| 2 | HippoRAG2 (31B 그래프) | 비교 시스템(◆) | 2000 | HippoRAG2 (31B 그래프) ◆ | HippoRAG2 (31B 그래프) | `graphrag-org-fix_wiki_ko` | `graphrag-org-fix_{집합}` |
| 3 | HippoRAG2 (4B 그래프) | 비교 시스템(◆) | 2000 | HippoRAG2 (4B 그래프) ◆ | HippoRAG2 (4B 그래프) | `graphrag-4bv2-fix_wiki_ko` | `graphrag-4b-fix_{집합}` |
| 4 | nnp (원논문 대응) | 비교 시스템(◆) | 2000 | nnp (원논문 대응) ◆ | nnp (원논문 대응) | `linearrag-org-nnp_wiki_ko_v2` | `linearrag-org-nnp_{집합}` |
| 5 | noun | 비교 시스템(◆) | 2000 | noun ◆ | noun | `linearrag-new-noun_wiki_ko_v2` | `linearrag-new-noun_{집합}` |
| 6 | comp | 비교 시스템(◆) | 2000 | comp ◆ | comp | `linearrag-new-comp_wiki_ko_v2` | `linearrag-new-comp_{집합}` |
| 7 | dict | 기타 시스템 | 256 | dict | — | `linearrag-new-dict_wiki_ko_v2` | `linearrag-new-dict_{집합}` |
| 8 | compdict | 기타 시스템 | 256 | compdict | — | `linearrag-new-compdict_wiki_ko_v2` | `linearrag-new-compdict_{집합}` |
| 9 | gazcomp(PMI) | 비교 시스템(◆) | 2000 | gazcomp(PMI) ◆ | gazcomp (PMI) | `linearrag-new-gazcomp_wiki_ko_v2` | `linearrag-new-gazcomp_{집합}` |
| 10 | gazcomp-sparse(PMI) | 기타 시스템 | 256 | gazcomp-sparse(PMI) | — | `linearrag-new-gazcomp-sparse_wiki_ko_v2` | `linearrag-new-gazcomp-sparse_{집합}` |
| 11 | gazet(PMI) | 기타 시스템 | 256 | gazet(PMI) | — | `linearrag-new-gazet_wiki_ko_v2` | `linearrag-new-gazet_{집합}` |
| 12 | gazcomp(31B 증류 NER) | 기타 시스템 | 256 | gazcomp(31B 증류 NER) | — | `linearrag-new-gazcomp-llmner_wiki_ko_v2` | `linearrag-new-gazcomp-llmner_{집합}` |
| 13 | gazcomp(31B 증류 NER+RE) | 비교 시스템(◆) | 2000 | gazcomp(31B 증류 NER+RE) ◆ | gazcomp (31B 증류) | `linearrag-new-gazcomp-llm_wiki_ko_v2` | `linearrag-new-gazcomp-llm_{집합}` |
| 14 | gazcomp(4B 증류 NER) | 기타 시스템 | 256 | gazcomp(4B 증류 NER) | — | `linearrag-new-gazcomp-llm4bner_wiki_ko_v2` | `linearrag-new-gazcomp-llm4bner_{집합}` |
| 15 | gazcomp(4B 증류 NER+RE) | 비교 시스템(◆) | 2000 | gazcomp(4B 증류 NER+RE) ◆ | gazcomp (4B 증류) | `linearrag-new-gazcomp-llm4bv2_wiki_ko_v2` | `linearrag-new-gazcomp-llm4b_{집합}` |
| 16 | kw(TF-IDF×TextRank k5) | 기타 시스템 | 256 | kw(TF-IDF×TextRank k5) | — | `linearrag-new-kw-k5_wiki_ko_v2` | `linearrag-new-kw-k5_{집합}` |
| 17 | kw(TF-IDF×TextRank k10) | 기타 시스템 | 256 | kw(TF-IDF×TextRank k10) | — | `linearrag-new-kw-k10_wiki_ko_v2` | `linearrag-new-kw-k10_{집합}` |
| 18 | kw(TF-IDF×TextRank k20) | 기타 시스템 | 256 | kw(TF-IDF×TextRank k20) | — | `linearrag-new-kw-k20_wiki_ko_v2` | `linearrag-new-kw-k20_{집합}` |
| 19 | kw(TF-IDF×TextRank k30) | 기타 시스템 | 256 | kw(TF-IDF×TextRank k30) | — | `linearrag-new-kw-k30_wiki_ko_v2` | `linearrag-new-kw-k30_{집합}` |
| 20 | gazcomp(병합 PMI∪31B) | 기타 시스템 | 256 | gazcomp(병합 PMI∪31B) | — | `linearrag-new-gazcomp-m31_wiki_ko_v2` | `linearrag-new-gazcomp-m31_{집합}` |
| 21 | gazcomp(병합 PMI∪4B) | 기타 시스템 | 256 | gazcomp(병합 PMI∪4B) | — | `linearrag-new-gazcomp-m4_wiki_ko_v2` | `linearrag-new-gazcomp-m4_{집합}` |
| 22 | gazcomp(PMI) +dense0.5 | 기타 시스템 | 256 | gazcomp(PMI) +dense0.5 | — | `linearrag-new-gazcomp-pnw0.5_wiki_ko_v2` | `linearrag-new-gazcomp-pnw0.5_{집합}` |
| 23 | gazcomp(PMI) +dense1.0 | 기타 시스템 | 256 | gazcomp(PMI) +dense1.0 | — | `linearrag-new-gazcomp-pnw1_wiki_ko_v2` | `linearrag-new-gazcomp-pnw1_{집합}` |
| 24 | comp +dense0.5 | 기타 시스템 | 256 | comp +dense0.5 | — | `linearrag-new-comp-pnw0.5_wiki_ko_v2` | `linearrag-new-comp-pnw0.5_{집합}` |
| 25 | comp +dense1.0 | 기타 시스템 | 256 | comp +dense1.0 | — | `linearrag-new-comp-pnw1_wiki_ko_v2` | `linearrag-new-comp-pnw1_{집합}` |
| 26 | comp +dense0.5 +PRF(문서) | 기타 시스템 | 256 | comp +dense0.5 +PRF(문서) | — | `linearrag-new-comp-pnw0.5-prf0.6_wiki_ko_v2` | `linearrag-new-comp-pnw0.5-prf0.6_{집합}` |
| 27 | comp +dense1.0 +PRF(문서) | 기타 시스템 | 256 | comp +dense1.0 +PRF(문서) | — | `linearrag-new-comp-pnw1-prf0.6_wiki_ko_v2` | `linearrag-new-comp-pnw1-prf0.6_{집합}` |
| 28 | comp +dense0.5 +PRF(문장) | 비교 시스템(◆) | 2000 | comp +dense0.5 +PRF(문장) ◆ | comp + dense0.5 + PRF(문장) | `linearrag-new-comp-pnw0.5-prf0.6sent_wiki_ko_v2` | `linearrag-new-comp-pnw0.5-prf0.6sent_{집합}` |
| 29 | comp +dense1.0 +PRF(문장) | 기타 시스템 | 256 | comp +dense1.0 +PRF(문장) | — | `linearrag-new-comp-pnw1-prf0.6sent_wiki_ko_v2` | `linearrag-new-comp-pnw1-prf0.6sent_{집합}` |
| 30 | gazcomp(PMI) +dense0.5 +PRF(문장) | 기타 시스템 | 256 | gazcomp(PMI) +dense0.5 +PRF(문장) | — | `linearrag-new-gazcomp-pnw0.5-prf0.6sent_wiki_ko_v2` | `linearrag-new-gazcomp-pnw0.5-prf0.6sent_{집합}` |
| 31 | gazcomp(PMI) +dense1.0 +PRF(문장) | 기타 시스템 | 256 | gazcomp(PMI) +dense1.0 +PRF(문장) | — | `linearrag-new-gazcomp-pnw1-prf0.6sent_wiki_ko_v2` | `linearrag-new-gazcomp-pnw1-prf0.6sent_{집합}` |
| 32 | gazcomp(4B 증류 NER+RE) +dense0.5 +PRF(문장) | 기타 시스템 | 256 | gazcomp(4B 증류 NER+RE) +dense0.5 +PRF(문장) | — | `linearrag-new-gazcomp-llm4bv2-pnw0.5-prf0.6sent_wiki_ko_v2` | `linearrag-new-gazcomp-llm4b-pnw0.5-prf0.6sent_{집합}` |
| 33 | gazcomp(31B 증류 NER+RE) +dense0.5 +PRF(문장) | 기타 시스템 | 256 | gazcomp(31B 증류 NER+RE) +dense0.5 +PRF(문장) | — | `linearrag-new-gazcomp-llm-pnw0.5-prf0.6sent_wiki_ko_v2` | `linearrag-new-gazcomp-llm-pnw0.5-prf0.6sent_{집합}` |
| 34 | gazcomp(PMI) +dense0.5 +PRF(문서) | 기타 시스템 | 256 | gazcomp(PMI) +dense0.5 +PRF(문서) | — | `linearrag-new-gazcomp-pnw0.5-prf0.6_wiki_ko_v2` | `linearrag-new-gazcomp-pnw0.5-prf0.6_{집합}` |
| 35 | gazcomp(PMI) +dense1.0 +PRF(문서) | 기타 시스템 | 256 | gazcomp(PMI) +dense1.0 +PRF(문서) | — | `linearrag-new-gazcomp-pnw1-prf0.6_wiki_ko_v2` | `linearrag-new-gazcomp-pnw1-prf0.6_{집합}` |
| 36 | gazcomp(4B 증류 NER+RE) +dense0.5 +PRF(문서) | 기타 시스템 | 256 | gazcomp(4B 증류 NER+RE) +dense0.5 +PRF(문서) | — | `linearrag-new-gazcomp-llm4bv2-pnw0.5-prf0.6_wiki_ko_v2` | `linearrag-new-gazcomp-llm4b-pnw0.5-prf0.6_{집합}` |
| 37 | gazcomp(31B 증류 NER+RE) +dense0.5 +PRF(문서) | 기타 시스템 | 256 | gazcomp(31B 증류 NER+RE) +dense0.5 +PRF(문서) | — | `linearrag-new-gazcomp-llm-pnw0.5-prf0.6_wiki_ko_v2` | `linearrag-new-gazcomp-llm-pnw0.5-prf0.6_{집합}` |
| 38 | gazcomp(4B 증류 NER+RE) +dense0.5 | 기타 시스템 | 256 | gazcomp(4B 증류 NER+RE) +dense0.5 | — | `linearrag-new-gazcomp-llm4bv2-pnw0.5_wiki_ko_v2` | `linearrag-new-gazcomp-llm4b-pnw0.5_{집합}` |
| 39 | gazcomp(4B 증류 NER+RE) +dense1.0 | 기타 시스템 | 256 | gazcomp(4B 증류 NER+RE) +dense1.0 | — | `linearrag-new-gazcomp-llm4bv2-pnw1_wiki_ko_v2` | `linearrag-new-gazcomp-llm4b-pnw1_{집합}` |
| 40 | gazcomp(31B 증류 NER+RE) +dense0.5 | 기타 시스템 | 256 | gazcomp(31B 증류 NER+RE) +dense0.5 | — | `linearrag-new-gazcomp-llm-pnw0.5_wiki_ko_v2` | `linearrag-new-gazcomp-llm-pnw0.5_{집합}` |
| 41 | gazcomp(31B 증류 NER+RE) +dense1.0 | 기타 시스템 | 256 | gazcomp(31B 증류 NER+RE) +dense1.0 | — | `linearrag-new-gazcomp-llm-pnw1_wiki_ko_v2` | `linearrag-new-gazcomp-llm-pnw1_{집합}` |
| E1 | compsp | 탐색 조건(☆) | 2000 | ☆ compsp | (탐색 조건) compsp | `linearrag-new-compsp_wiki_ko_v2` | `linearrag-new-compsp_{집합}` |
| E2 | gazcompsp(PMI) | 탐색 조건(☆) | 2000 | ☆ gazcompsp(PMI) | — | `linearrag-new-gazcompsp_wiki_ko_v2` | `linearrag-new-gazcompsp_{집합}` |
| E3 | gazcompsp(4B 증류 NER+RE) | 탐색 조건(☆) | 2000 | ☆ gazcompsp(4B 증류 NER+RE) | — | `linearrag-new-gazcompsp_llm4b_wiki_ko_v2` | `linearrag-new-gazcompsp_llm4b_{집합}` |
| E4 | gazcompsp(31B 증류 NER+RE) | 탐색 조건(☆) | 2000 | ☆ gazcompsp(31B 증류 NER+RE) | — | `linearrag-new-gazcompsp_llm_wiki_ko_v2` | `linearrag-new-gazcompsp_llm_{집합}` |
| E5 | compsp +dense0.5 | 탐색 조건(☆) | 256 | ☆ compsp +dense0.5 | — | `linearrag-new-compsp-pnw0.5_wiki_ko_v2` | `linearrag-new-compsp-pnw0.5_{집합}` |
| E6 | compsp +dense1.0 | 탐색 조건(☆) | 256 | ☆ compsp +dense1.0 | — | `linearrag-new-compsp-pnw1_wiki_ko_v2` | `linearrag-new-compsp-pnw1_{집합}` |
| E7 | compsp +dense0.5 +PRF(문서) | 탐색 조건(☆) | 256 | ☆ compsp +dense0.5 +PRF(문서) | — | `linearrag-new-compsp-pnw0.5-prf0.6_wiki_ko_v2` | `linearrag-new-compsp-pnw0.5-prf0.6_{집합}` |
| E8 | compsp +dense1.0 +PRF(문서) | 탐색 조건(☆) | 256 | ☆ compsp +dense1.0 +PRF(문서) | — | `linearrag-new-compsp-pnw1-prf0.6_wiki_ko_v2` | `linearrag-new-compsp-pnw1-prf0.6_{집합}` |
| E9 | compsp +dense0.5 +PRF(문장) | 탐색 조건(☆) | 2000 | ☆ compsp +dense0.5 +PRF(문장) | (탐색 조건) compsp + dense0.5 + PRF(문장) | `linearrag-new-compsp-pnw0.5-prf0.6sent_wiki_ko_v2` | `linearrag-new-compsp-pnw0.5-prf0.6sent_{집합}` |
| E10 | compsp +dense1.0 +PRF(문장) | 탐색 조건(☆) | 256 | ☆ compsp +dense1.0 +PRF(문장) | — | `linearrag-new-compsp-pnw1-prf0.6sent_wiki_ko_v2` | `linearrag-new-compsp-pnw1-prf0.6sent_{집합}` |

원고 본문의 약칭: "4B 증류 사전" = gazcomp(4B 증류 NER+RE), "31B 증류 사전" = gazcomp(31B 증류 NER+RE), "대표 구성" = comp +dense0.5 +PRF(문장). 시스템 이름의 `+dense0.5`·`+dense1.0`은 문단 가중 계수 0.5·1.0을 뜻한다.

### 4.2 금융·법률 문서와 판례

시스템 목록과 폴더는 `analysis/systems_corpora.csv`이다. 결과 폴더는 `{폴더}_finlaw_single`, `{폴더}_finlaw_full`, `{폴더}_finlaw_hard`, `{폴더}_law_single`, `{폴더}_law_multi`이고, law_hard는 `{폴더}_law_multi`에서 260문항을 자른다. 응답 조건은 ◆와 같다(gemma-4-31B-it, 출력 한도 2,000).

| system_no | system | system_group | <표 27>·<표 28> 행 이름 | 폴더 | 코퍼스 |
|:--|:--|:--|:--|:--|:--|
| 1 | Vanilla RAG | 비교 시스템(◆) | Vanilla RAG | `vanillarag` | 둘 다 |
| 2 | HippoRAG2 (31B 그래프) | 비교 시스템(◆) | HippoRAG2 (31B 그래프) | `graphrag-org-fix` | 둘 다 |
| 3 | HippoRAG2 (4B 그래프) | 비교 시스템(◆) | HippoRAG2 (4B 그래프) | `graphrag-4b-fix` | 둘 다 |
| 4 | nnp (원논문 대응) | 비교 시스템(◆) | nnp (원논문 대응) | `linearrag-org-nnp` | 둘 다 |
| 5 | noun | 비교 시스템(◆) | noun | `linearrag-new-noun` | 둘 다 |
| 6 | comp | 비교 시스템(◆) | comp | `linearrag-new-comp` | 둘 다 |
| E1 | compsp | 추가 시스템 | compsp | `linearrag-new-compsp` | 둘 다 |
| 28 | comp +dense0.5 +PRF(문장) | 비교 시스템(◆) | comp + dense0.5 + PRF(문장) | `linearrag-new-comp-pnw0.5-prf0.6sent` | 둘 다 |
| 9 | gazcomp(PMI) | 비교 시스템(◆) | gazcomp (PMI) | `linearrag-new-gazcomp` | 둘 다 |
| 15 | gazcomp(4B 증류 NER+RE) | 비교 시스템(◆) | gazcomp (4B 증류) | `linearrag-new-gazcomp-llm4b` | 둘 다 |
| 13 | gazcomp(31B 증류 NER+RE) | 비교 시스템(◆) | gazcomp (31B 증류) | `linearrag-new-gazcomp-llm` | 둘 다 |
| L1 | HippoRAG2 (31B 그래프, 사건번호 지움) | 대조 조건(판례) | (대조) 사건번호를 지운 31B 그래프 | `graphrag-31bnocase-fix` | 판례 |
| L2 | HippoRAG2 (4B 그래프, 사건번호 지움) | 대조 조건(판례) | (대조) 사건번호를 지운 4B 그래프 | `graphrag-4bnocase-fix` | 판례 |

판례의 사건번호 규칙 두 탐색 조건(comp·compsp + 사건번호 규칙, 원고 <표 31>)은 검색까지만 수행하여 응답이 없으므로 이 CSV에 넣지 않았다(검색 결과는 `results/track_02/p1_retrieval/law_linearrag-explore-*`).

## 5. 스윕 계열과 원천 파일

| series (계열 이름) | prf_sentence | base_system | 원천 파일 접두 |
|:--|--:|:--|:--|
| comp | 0 | comp | `comp` |
| noun | 0 | noun | `noun` |
| gazcomp(PMI) | 0 | gazcomp(PMI) | `gazcomp` |
| 4B 증류 사전 | 0 | gazcomp(4B 증류 NER+RE) | `gazcomp_llm4b` |
| 31B 증류 사전 | 0 | gazcomp(31B 증류 NER+RE) | `gazcomp_llm` |
| compsp (탐색 조건) | 0 | compsp | `compsp` |
| comp + PRF(문장) | 1 | comp | `comp_prf` |
| 4B 증류 사전 + PRF(문장) | 1 | gazcomp(4B 증류 NER+RE) | `gazcomp_llm4b_prf` |

admin의 원천 파일은 한 스레드 계수 시험(2026-12-12)이다: admin_single은 `results/track_02/pnw_sweep_seq1/{접두}_admin_single.json`, admin_full·admin_hard는 `results/track_02/pnw_sweep_admin2_seq1/{접두}_admin2_full.json`·`_admin2_hard.json`. R@5의 정답 근거 문서는 admin_single은 Vanilla RAG 결과(`results/track_02/vanillarag_admin_single/predictions.json`)의 `supporting`, admin_full·hard는 질의 파일(`questions_admin2_full.json`)의 `supporting_facts`이다(`analysis/pnw_sweep.py`와 같음). 옛 4스레드 계수 시험(`results/track_02/pnw_sweep/`)은 옛 집합과 함께 뺐다.

금융·법률 문서와 판례의 원천 파일은 같은 이름 규칙으로 `results/track_02/pnw_sweep_finlaw/{접두}_{집합}.json`(finlaw_single·full·hard), `results/track_02/pnw_sweep_law/{접두}_{집합}.json`(law_single·law_multi)이다. law_hard는 law_multi 파일에서 260문항을 자른다. 정답 근거 문서는 질문 파일(3절)의 정답 문서이며 결과 파일의 `supporting`과 같다(`analysis/corpora_h4.py`와 같음).

스윕 확인용 GPT-Acc의 원천 파일(한 스레드 계수 시험의 full 최고 계수와 기본값 0.05, `results/track_02/admin2_seq1/h4_peaks.json`):

| series | passage_node_weight | 원천 파일 |
|:--|--:|:--|
| comp | 0.05 | `results/track_02/admin2_seq1/linearrag-new-comp-sweepseq1-pnw0.05_{admin_single|admin2_full|admin2_hard}.json` |
| comp | 1.0 | `results/track_02/admin2_seq1/linearrag-new-comp-sweepseq1-pnw1.0_{…}.json` |
| 4B 증류 사전 | 0.05 | `results/track_02/admin2_seq1/linearrag-new-gazcomp-llm4b-sweepseq1-pnw0.05_{…}.json` |
| 4B 증류 사전 | 0.7 | `results/track_02/admin2_seq1/linearrag-new-gazcomp-llm4b-sweepseq1-pnw0.7_{…}.json` |

0.05의 행은 계수 시험의 상위 5로 응답을 다시 생성한 것이라 `문항별결과_시스템.csv`의 기본 행과 다를 수 있다(원고 제4장 제5절의 4B 증류 사전 single 칸, 공유 문서 130.3-3).

## 6. 검증 (2026-11-02, 두 코퍼스는 2026-12-10, admin full·hard 새 집합은 2026-12-12)

2026-12-12: admin full·hard를 새 집합으로 바꾼 뒤, 시스템 CSV를 다시 읽어 집계한 값이 `analysis/reference/appendix_b.csv`(admin full·hard 열은 원고 39단계 <표 19>와 공유 문서 128.4의 10개 비교 시스템 값) 265칸과 모두 같음을 확인하였다(스크립트가 실행할 때마다 다시 확인한다). 아래 표들은 그 이전의 대조 기록이며, 그 가운데 admin full·hard 부분은 옛 집합에 대한 것이다.

CSV를 다시 읽어 집계한 값을 원고 표와 대조하였다. wiki_ko·admin의 대조는 2026-11-02에 하였고(관계 그래프 두 행은 2026-12-07에 다시 대조), 아래 표의 번호는 원고 34단계의 번호로 적었다(2026-12-10에 30단계 번호에서 33단계 번호로, 같은 날 다시 34단계 번호로 바꿈. 7절 끝의 "원고 판과 표 번호"는 README에 있다).

| 대조 대상 | 칸 수 | 불일치 |
|:--|--:|--:|
| 제4장 <표 19> (12행 × 7열) | 84 | 0 |
| 통합 결과표 (51행 × 11열. 대조 당시 원고의 부록 B, 지금은 `RESULTS.md`) | 561 | 0 |
| 계수별 R@5 표 3개 (11단계 × 8계열 × 3표. 대조 당시 원고의 부록 F, 지금은 원고에 싣지 않음) | 264 | 0 |
| 공개 저장소 `analysis/reference/appendix_b.csv` (41행 × 11열) | 451 | 0 |

처음 대조할 때는 통합 결과표의 ☆ 행 admin full Contain 4칸이 원고의 반올림 차이로 달랐다(172/279 = 0.6165 → 0.616, 160/279 = 0.5735 → 0.573). 원고를 고친 뒤 다시 대조하여 0칸이 되었다.

2026-12-10에 더한 두 코퍼스의 행은 다음과 같이 대조하였다. 스크립트가 실행할 때마다 앞의 두 줄과 스윕 첫 줄을 다시 확인한다.

| 대조 대상 | 칸 수 | 불일치 |
|:--|--:|--:|
| 제4장 <표 27> 금융·법률 문서 (11행 × GPT-Acc·R@5 × 3개 집합, `analysis/reference/corpora_tables.csv`) | 66 | 0 |
| 제4장 <표 28> 판례 (13행 × GPT-Acc·R@5 × 3개 집합, 같은 파일) | 78 | 0 |
| <표 33> 첫 줄 "혼합 집합의 최고 계수"(금융·법률 문서 0.2~1.0, 판례 0.2~1.0) | 2 | 0 |
| `analysis/corpora_h4.py`의 계열별 최고 계수와 단일 도약 R@5(0.05 → 최고점), 두 코퍼스 × 8개 계열 | 16줄 | 0 |
| wiki_ko·admin 부분: 2026-12-07에 낸 세 파일과 바이트 단위 비교 | 3개 파일 | 0 |

## 7. 다시 만들기

```
cd nongraphRAG-ko/analysis
python item_level_csv.py --out <출력 폴더>
```

필요한 것은 공개 저장소의 `results/track_02/`와 `data/finlaw_ko/`·`data/law_ko/`의 문항 ID 파일뿐이다. 스크립트는 쓴 CSV를 다시 읽어 `analysis/reference/appendix_b.csv`, `analysis/reference/corpora_tables.csv`와 대조한 결과를 출력한다.
