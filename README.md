# CH4 개인 과제 · 주거 RAG와 상품 검색 평가

CH4의 공통 API, 문서 챗봇, 상품 추천, RAG 평가를 하나의 개인 작업본에서 검증한다. FastAPI의 기본 실행은 가상 주거 자료를 쓰는 오프라인 모드다. 명시적으로 실연동을 선택하면 CH4 전용 DB와 로컬 모델을 초기화한다. 공식 상품 1,000건의 골든 QA 9문항은 두 검색 방식으로 비교했다. [공식 CH4 안내](https://app.notion.com/p/466578ecea3183a9a4ed01401f4b237d) · [상세 발제](https://app.notion.com/p/819578ecea31828889ba016e95d7b7e2)

주제 재사용만 확인됐고 세부 요건을 주거 자료로 대체할 수 있는지는 미확인이다. 상품 평가는 튜터의 카탈로그와 이 개인 과제에서 만든 골든 QA를 사용했다.

## 발제 체크리스트

| 과제 | 구현·검증 범위 | 실측·실행 증빙 | 미완료 |
| --- | --- | --- | --- |
| 1. FastAPI 공통 인프라 | `lifespan`, `APIResponse`, 표준 400·422·500 응답, `BaseChatModel`·`Embeddings`·`VectorStore`·DB Protocol | 별도 실연동으로 PGVector·채팅·임베딩 시작 확인, Swagger·표준 422 실제 HTTP 확인 | 제출용 화면 캡처 |
| 2. 문서 챗봇 | 청킹 비교, 전용 PGVector의 해시 기반 증분 적재, 부서·유사도 필터, 구조화 인용 | 가상 규정으로 실제 HTTP 적재·스킵·이전 청크 제거·부서 격리·인용 확인 | 제출용 화면 캡처 |
| 3. 활동로그 상품 추천 | 공식 카탈로그 배치·증분 적재, 모델코드·RRF 검색, 활동로그 이원 질의와 구조화 재정렬 | 실제 HTTP로 1,000건 적재·재호출 1,000건 스킵, 정확 모델 1위, 활동로그 추천 조건 확인 | 제출용 화면 캡처 또는 영상 |
| 4. RAGAS 평가·회귀 | 공식 골든 QA 조회, 저장 실측 검증·회귀, 선택 새 평가의 검색·답변·RAGAS 실행 | 기존 9문항 72개 점수와 회귀 결과를 HTTP로 검증, 새 HTTP 평가에서 모드별 1문항·4지표 확인 | 제출용 화면 캡처와 새 경로에서의 전체 9문항 반복 측정 |

위 표는 현재 상태다. 기존 문서는 오프라인 준비 시점의 결정과 검증 기록을 보존한다. 제출용 README 캡처·시연 영상, 재현 환경 점검, 이해도 검토는 남아 있다.

## 사전 요구사항

- 공통 실행에는 Python 3.13 이상과 `uv`를 사용한다. 명령은 프로젝트 루트에서 실행한다. Windows 예시는 PowerShell 7 기준이다.
- 오프라인 FastAPI에는 DB와 API 키가 필요 없다. 문서와 상품은 메모리 저장소와 128차원 해시 벡터를 사용하며 서버를 다시 시작하면 색인이 초기화된다.
- 실측 CLI에는 `catalog-eval` 추가 의존성, `vector` 확장이 설치된 전용 로컬 PostgreSQL `ch4_personal`, 모델 인증 환경이 필요하다. 확인한 포트는 `127.0.0.1:5544`이고, 접속 URL은 `postgresql://<user>:<password>@127.0.0.1:5544/ch4_personal` 형식이다. CLI가 사용하는 상품 테이블은 `ch4_personal_catalog_v1`이다.

## FastAPI 실행 및 Swagger 확인

```powershell
uv sync
uv run --no-sync python -B -m uvicorn src.main:app --host 127.0.0.1 --port 8520
```

[Swagger UI](http://127.0.0.1:8520/docs)에서 챗봇·추천·평가의 9개 API 경로를 확인한다. 서버가 실행 중인 상태에서 다른 터미널로 다음 요청을 보낸다.

```powershell
$base = 'http://127.0.0.1:8520'
Invoke-RestMethod "$base/health"
Invoke-RestMethod -Method Post "$base/v1/chatbot/documents/index" -ContentType 'application/json' -Body '{}'
Invoke-RestMethod -Method Post "$base/v1/chatbot/documents/index" -ContentType 'application/json' -Body '{}'
Invoke-RestMethod -Method Post "$base/v1/recommend/catalog/sync" -ContentType 'application/json' -Body '{}'
Invoke-RestMethod "$base/v1/evaluations/dataset"
```

두 번째 문서 적재의 `indexed_chunks`는 0이고 기존 청크 수가 `skipped_chunks`에 표시된다. 표준 422 응답은 Swagger의 `POST /v1/chatbot/ask`에 `{"question":"","department":"상담팀"}`을 보내 확인한다.

오프라인 모드에서 `GET /v1/evaluations/dataset`은 가상 QA 4문항을 반환한다. `POST /v1/evaluations/run`의 오프라인 수집 지표는 `null`이고, `collect_only=false` 요청은 `503 RAGAS_NOT_CONFIGURED`로 응답한다. 오프라인 회귀 API는 `synthetic_local_test` 입력의 계산 규칙을 확인한다.

### 실연동 모드

CH4 전용 DB를 실행하고 `vector` 확장을 준비한다. `uv sync --extra catalog-eval`로 DB 및 평가 의존성을 설치한 뒤, 사용하는 채팅·임베딩 드라이버도 로컬 환경에 설치한다. 앱은 `model=`을 받는 LangChain `BaseChatModel`, `Embeddings` 구현체를 로컬 환경변수로 선택한다. 드라이버의 인증 값은 해당 실행 환경에만 둔다. 임베딩 모델은 1,536차원 출력을 지원해야 한다.

| 실행 환경변수 | 값 |
| --- | --- |
| `CH4_EXECUTION` | `live` |
| `CH4_DATABASE_URL` | CH4 전용 `127.0.0.1:5544/ch4_personal` 접속 URL |
| `CH4_CHAT_CLASS`, `CH4_EMBEDDING_CLASS` | 설치한 드라이버의 `package.module:Class` |
| `CH4_CHAT_MODEL`, `CH4_EMBEDDING_MODEL` | 해당 드라이버에서 사용할 모델 이름 |

위 값을 같은 터미널에 설정하고 오프라인 실행과 같은 `uvicorn` 명령으로 시작한다. 시작 시 DB와 `vector` 확장을 확인한 뒤, 학습용 짧은 문구로 채팅·임베딩을 각각 1회 확인한다. 검증한 HTTP 결과는 `/health` 200 (`backend=pgvector`, `embedding_dimensions=1536`), `/docs` 200, OpenAPI의 과제 경로 9개, 빈 질문의 표준 422다.

#### 문서 챗봇 확인

```powershell
$base = 'http://127.0.0.1:8520'
$doc = @{doc_id='CH4-README-POLICY'; title='가상 상담 규정'; department='실습상담팀'; text='상담 예약은 희망 시간을 상담 예약표에 적어 신청합니다.'}
$body = @{documents=@($doc)} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post "$base/v1/chatbot/chunks/preview" -ContentType 'application/json; charset=utf-8' -Body (@{text=($doc.text * 8); small_chunk_size=40; large_chunk_size=90; chunk_overlap=5} | ConvertTo-Json)
Invoke-RestMethod -Method Post "$base/v1/chatbot/documents/index" -ContentType 'application/json; charset=utf-8' -Body $body
Invoke-RestMethod -Method Post "$base/v1/chatbot/documents/index" -ContentType 'application/json; charset=utf-8' -Body $body
Invoke-RestMethod -Method Post "$base/v1/chatbot/ask" -ContentType 'application/json; charset=utf-8' -Body (@{question='상담 예약은 어디에 희망 시간을 적나요?'; department=$doc.department; score_threshold=0.1} | ConvertTo-Json)
```

빈 검증 문서 ID에서 첫 적재 1개, 두 번째 스킵 1개, 실제 답변의 청크 인용 1개를 확인했다. 임계치 1.0에서는 출처가 비었다. 문서의 내용과 부서를 바꾸면 이전 청크 1개가 제거되고 이전 부서에는 출처가 반환되지 않는다. 애플리케이션 재시작 후 변경된 문서를 다시 보내도 스킵되는 것을 확인했다.

#### 공식 상품 검색과 추천 확인

```powershell
$base = 'http://127.0.0.1:8520'
$sync = "$base/v1/recommend/catalog/sync"
Invoke-RestMethod -Method Post $sync -ContentType 'application/json' -Body '{}'
Invoke-RestMethod -Method Post $sync -ContentType 'application/json' -Body '{}'
Invoke-RestMethod -Method Post "$base/v1/recommend/search/hybrid" -ContentType 'application/json' -Body '{"query":"17Z90S-KR0001","top_k":3}'
$product = Get-Content data/korean_products.json -Raw | ConvertFrom-Json | Where-Object model_code -eq '17Z90S-KR0009'
$activity = @{question='램 32GB인 17Z90S-KR0009가 우선입니다. 조건에 맞는 모델을 골라 주세요.'; recent_searches=@('17Z90S 노트북 32GB'); clicked_product_ids=@($product.product_id); budget=1800000; category=$product.category}
Invoke-RestMethod -Method Post "$base/v1/recommend/personalized" -ContentType 'application/json; charset=utf-8' -Body ($activity | ConvertTo-Json -Depth 4)
```

빈 검증 스키마에서 공식 1,000건을 100개씩 10배치로 적재했고, 두 번째 호출은 1,000건을 스킵했다. 기존 색인이 있는 환경에서는 첫 호출부터 스킵될 수 있다. 정확 모델코드 검색에서 `17Z90S-KR0001`이 1위였고, 합성 활동로그 추천에서 `17Z90S-KR0009`가 1위였다. 추천 응답의 두 검색 질의, 32GB 사양, 클릭 근거와 예산 필터를 확인했다.

#### 평가와 회귀 API 확인

실연동 서버에서 `/dataset`은 공식 상품에 근거한 골든 QA를 반환한다. `/run`의 `saved`는 로컬 전체 실측 파일의 카탈로그·골든 ID·검색 근거·지표를 대조해 재사용한다. `/regression`도 이 파일에서 두 모드의 차이를 다시 계산한다. 기본 파일은 `evidence/catalog_eval_live.json`이다. 다른 전체 결과를 쓰려면 서버의 `CH4_EVAL_RESULT_PATH`에 로컬 경로를 지정한다. 파일이 없거나 예비 파일만 있으면 409로 안내한다.

```powershell
$base = 'http://127.0.0.1:8520/v1/evaluations'
(Invoke-RestMethod "$base/dataset").data.dataset.Count
$run = Invoke-RestMethod -Method Post "$base/run" -ContentType 'application/json' -Body '{"mode":"vector_only","source":"saved","collect_only":false}'
$run.data | Select-Object source, evaluation_status, cases, metrics, diagnostics
(Invoke-RestMethod -Method Post "$base/regression" -ContentType 'application/json' -Body '{}').data | Select-Object provenance, paired_cases, improvement_delta, regression_passed
```

새 모델 측정은 `source="fresh"`, `collect_only=false`로 요청한다. 먼저 공식 카탈로그 동기화를 마친다. 예를 들어 `{"mode":"hybrid_rerank","source":"fresh","collect_only":false,"question_ids":["CAT-01"]}`을 `/run`에 보내면 지정한 한 문항을 검색·생성·채점한다. `question_ids`를 생략하면 9문항을 처리한다. 새 API 결과는 저장된 전체 실측을 덮어쓰지 않는다.

검증에서 `/dataset`은 9문항, 두 `saved` 실행은 전체 지표 72개를 반환했다. 벡터 단독은 `RETRIEVAL_FAILURE` 5문항, `/regression`은 9쌍과 `regression_passed=true`였다. 1문항 예비 파일은 409로 거절했다. `fresh`는 같은 한 문항을 두 모드에서 실행해 모드별 4지표를 새로 측정했다.

## 공식 상품 골든 QA 재현

[튜터 상품 카탈로그](https://github.com/yonggyo1125/rag_practice/blob/f050442e4a804dddbebdfd47fcc66a75c5343a72/rag-enterprise-api/data/korean_products.json)의 상품 1,000건을 사용한다. 카탈로그 Git blob SHA는 `539b5b58697c9ea7634a0291017bd65243e18599`다. 골든 QA는 모델코드 정확 매칭, 단일 상품 질의, 상품 간 비교 각 3문항이다. 사전 확인은 상품 ID·모델명·정답의 수치나 사양을 원본과 대조한다. [카탈로그](data/korean_products.json) · [골든 QA](data/catalog_golden_qa.json)

```powershell
uv sync --extra catalog-eval
uv run --no-sync python -B -X utf8 -m src.catalog_eval
```

두 번째 명령은 DB·모델 호출 없이 1,000건과 QA 9문항을 확인한다. 실측 명령의 드라이버·모델 환경변수는 FastAPI 실연동과 같다. 과거 점수는 아래에 보존했고, 현재 CLI는 제공자 중립 구조화 출력으로 실행한다. 새 점수는 새로운 실행으로 기록한다.

실측은 DB·모델을 사용한다. 드라이버의 인증 환경을 설정한 전용 PowerShell 터미널에서 접속 URL을 주입한다. 저장된 결과를 보존하기 위해 재현 명령은 별도 파일에 출력한다.

```powershell
$env:CH4_DATABASE_URL = Read-Host -MaskInput 'CH4 전용 PostgreSQL 접속 URL'
try {
    # 전체 평가에 앞서 별도 스모크가 필요한 경우에만 실행
    # uv run --no-sync python -B -X utf8 -m src.catalog_eval --execute --limit 1 --output evidence/catalog_eval_smoke_repro.json
    uv run --no-sync python -B -X utf8 -m src.catalog_eval --execute --output evidence/catalog_eval_repro.json
} finally {
    Remove-Item Env:CH4_DATABASE_URL -ErrorAction SilentlyContinue
}
```

CLI는 처음 적재할 때 상품을 최대 100건씩 처리하고, 동일한 모델·데이터 지문의 상품은 건너뛴다. 이번 실측의 두 동기화 모두 기존 1,000건을 재사용했다. `vector_only`는 PGVector 코사인 검색 상위 5개를, `hybrid_rerank`는 BM25·PGVector 순위를 가중 RRF로 결합하고 LLM이 재정렬한 상위 5개를 답변에 사용한다. RAGAS에는 실제 답변과 동일한 순서로 문맥을 전달한다. 골든 답변은 생성 입력에서 제외하고 RAGAS의 기준 답변에만 사용한다.

## 실측 결과

2026-11-28 전체 실행의 실측값이다. **9문항 × 2모드 × 4지표 = 72개**, 결측 0건이다. 두 모드에서 네 지표를 모두 측정한 동일 문항의 평균을 비교한다. 결측은 JSON에서 `null`, 표에서 빈 칸으로 표시하며 전체 문항이 완결되지 않으면 최종 차이와 회귀 판정을 비운다.

| RAGAS 0.4.4 지표 · 9문항 평균 | `vector_only` | `hybrid_rerank` | 차이 |
| --- | ---: | ---: | ---: |
| 맥락 정밀도 (`context_precision`) | 0.4875 | 0.9690 | +0.4815 |
| 맥락 재현율 (`context_recall`) | 0.6111 | 1.0000 | +0.3889 |
| 답변 충실도 (`faithfulness`) | 0.9778 | 0.9778 | 0.0000 |
| 답변 관련성 (`answer_relevancy`) | 0.3120 | 0.7034 | +0.3914 |

- **검색 순위** · 정답 상품을 모두 상위 5개에서 찾은 질문은 **4/9 → 9/9**였다. 정답 상품 단위로는 **7/12 → 12/12**다. 벡터 단독은 `CAT-05/06`의 유일한 정답 상품과 `CAT-07/08/09`의 비교 대상 한 개씩을 놓쳤다.
- **회귀 및 한계** · 모든 평균 지표가 유지되거나 개선돼 CLI의 `regression_passed`는 `true`다. 문항별로 `CAT-02`의 답변 관련성과 `CAT-08`의 충실도는 하락했다. `CAT-08`의 답변 수치는 주입 문맥과 일치했으며 세부 감점 사유는 확인되지 않았다. 골든 QA 9문항에 대한 단일 실행 결과다.
- **증빙** · 전체 실측 JSON에 질문별 상위 5개 ID와 순위, 실제 답변과 문맥, 지표, 차이, 실패 진단을 보존했다. 한 문항 예비 검증은 전체 점수에서 제외했다.

## 기존 검증 재현

```powershell
uv run --no-sync python -B -X utf8 -m tests.test_offline
uv run --no-sync python -B -X utf8 -m unittest tests.test_catalog_eval -v
```

- 오프라인 ASGI **20/20**, 실제 localhost HTTP **14/14**, 카탈로그 평가 단위 테스트 **4/4**를 확인했다. HTTP 검증에는 정상 응답, 표준 422, 증분 재호출, 출처, 추천과 오프라인 평가·회귀가 포함된다. 합성 상품 1,000개 배치·재호출 스킵은 오프라인 알고리즘 검증 기록이다.
- 개인 리라이트 사본 가드 **3/3**은 `local_reference/personal_rewrite`에서 기존 Python으로 `python -B -m unittest test_query_experiments -v`를 실행해 확인했다.

## 디렉터리 구조

```text
src/main.py                  FastAPI 진입점, 오프라인·실연동 lifespan
src/catalog_eval.py          공식 상품 PGVector·RAGAS 평가 CLI
shared/core/                 공통 설정, API 응답, 예외, DB·모델·벡터 팩토리
shared/models.py             문서·상품·활동로그·평가 데이터 계약
shared/services/             청킹·증분·검색·인용·추천·회귀 로직
data/                        공식 상품 1,000건과 골든 QA 9문항, 오프라인 가상 자료
tests/                       오프라인 API와 카탈로그 평가 검증
docs/                        공식 요건 대조와 기존 실행·증빙 계획
evidence/                    실측·스모크·실행 로그 · 로컬 보존
local_reference/             개인 백업 참고 사본 · 로컬 보존
```

`evidence/`, `local_reference/`, `.env`는 `.gitignore`에 등록돼 있다. 로컬의 원본 실행 기록은 저장소에 포함하지 않는다. 제출용 증빙은 검토 후 별도로 준비한다.
