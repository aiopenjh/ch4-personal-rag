# CH4 개인 과제 · 주거 RAG와 상품 검색 평가

CH4의 공통 API, 문서 챗봇, 상품 추천, RAG 평가를 하나의 개인 작업본에서 검증한다. FastAPI의 기본 실행은 가상 주거 자료를 쓰는 오프라인 모드다. 명시적으로 실연동을 선택하면 CH4 전용 DB와 로컬 모델을 초기화한다. 공식 상품 1,000건의 골든 QA 9문항은 두 검색 방식으로 비교했다. [공식 CH4 안내](https://app.notion.com/p/466578ecea3183a9a4ed01401f4b237d) · [상세 채점표](https://app.notion.com/p/b42578ecea318372bd8c81b86e14b1d9)

주제 재사용만 확인됐고 세부 요건을 주거 자료로 대체할 수 있는지는 미확인이다. 상품 평가는 튜터의 카탈로그와 이 개인 과제에서 만든 골든 QA를 사용했다.

## 발제 체크리스트

| 과제 | 기본 발제 구현 | 실제 localhost HTTP | 심화·남은 확인 |
| --- | --- | --- | --- |
| 1. FastAPI 공통 | 수업 `chapter02/shared/core`와 `src/main.py` 흐름을 따라 `uv` 잠금, 공통 팩토리, 로거, `lifespan`으로 샘플과 두 컬렉션을 준비한다. 실연동 저장소는 LangChain `PGVector`의 JSONB·코사인이다. | `/health`, Swagger 200. 업무 오류 400, 필드별 422, 제어된 서비스 예외 500을 공통 응답으로 확인했다. | 모델을 환경에서 교체할 수 있다. 발제 지정 채팅 모델·추론 설정은 접근 권한으로 실연동 미확인이다. |
| 2. 문서 챗봇 | 계층 구분자로 두 크기를 비교한다. `PolicyMetadata`, SHA-256과 기존 해시를 대조해 증분 적재한다. 부서 JSONB 사전 필터와 코사인 유사도 임계치 적용 후 답변의 인용 번호를 검색 청크에 연결한다. | 프리뷰 small 12 / large 6. 신규 1 → 동일 스킵 1 → 변경 신규 1·삭제 1 → 재시작 후 스킵 1. 원문 청크 인용, 다른 부서·높은 임계치의 빈 출처를 확인했다. | 트랜잭션으로 변경·삭제를 함께 반영한다. 인용 범위는 검증하며, 모든 답변 주장의 의미상 일치까지 보장하는 별도 판정은 없다. |
| 3. 활동로그 상품 추천 | 공식 `korean_products` 1,000건을 100건씩 동기화한다. 모델코드 원형·부분 토큰, BM25·PGVector 가중 RRF, 예산·카테고리 사전 필터, 활동별 키워드·시맨틱 질의와 재정렬을 구현했다. | 1,000건 적재 → 1,000건 스킵. 정확 코드와 부분 코드+필터에서 `17Z90S-KR0001` 1위. 같은 질문에 다른 활동로그를 넣어 16GB·32GB의 서로 다른 1위, 한 줄 사양과 사유를 확인했다. | 두 합성 활동 사례를 확인했다. 파생 모델 전반의 순위 안정성은 미검증이다. |
| 4. RAGAS·회귀 | 골든 QA 3유형, 실제 검색·생성 2모드, Dataset 및 LangChain 평가 래퍼, 4지표, 실패 진단과 짝지은 회귀를 구현했다. | 현재 LangChain 경로에서 9문항·2모드·4지표 총 72개를 측정했다. 동일 파일로 `dataset`, 두 `run`, `regression`의 실제 HTTP 200을 확인했다. | 재정렬의 평균 충실도 하락으로 회귀 판정은 `false`였다. |

실연동에는 발제의 API 경로를 그대로 사용한다. 오프라인 모드는 키 없이 API를 확인하는 용도로 제공한다. 과제별 실행 화면과 시연 자료는 [HTTP 증빙](#실제-http-증빙)에 있다.

## 사전 요구사항

- 공통 실행에는 Python 3.13 이상과 `uv`를 사용한다. 명령은 프로젝트 루트에서 실행한다. Windows 예시는 PowerShell 7 기준이다.
- 오프라인 FastAPI에는 DB와 API 키가 필요 없다. 문서와 상품은 메모리 저장소와 128차원 해시 벡터를 사용하며 서버를 다시 시작하면 색인이 초기화된다.
- 실측 CLI에는 `catalog-eval` 추가 의존성, `vector` 확장이 설치된 전용 로컬 PostgreSQL `ch4_personal`, 모델 인증 환경이 필요하다. 확인한 포트는 `127.0.0.1:5544`이고, 접속 URL은 `postgresql://<user>:<password>@127.0.0.1:5544/ch4_personal` 형식이다. 실연동의 LangChain 컬렉션은 `ch4_personal_policy_v1`, `korean_products`다.

## FastAPI 실행 및 Swagger 확인

```powershell
uv sync --locked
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

CH4 전용 DB를 실행하고 `vector` 확장을 준비한다. `uv sync --locked --extra catalog-eval`로 DB 및 평가 의존성을 설치한 뒤, 설정할 채팅·임베딩 드라이버가 환경에 없다면 해당 환경에 따로 설치한다. 잠금 파일은 앱 및 평가 의존성을 고정한다. 앱은 `model=`을 받는 LangChain `BaseChatModel`, `Embeddings` 구현체를 로컬 환경변수로 선택한다. 드라이버의 인증 값은 해당 실행 환경에만 둔다. 임베딩 모델은 1,536차원 출력을 지원해야 한다.

| 실행 환경변수 | 값 |
| --- | --- |
| `CH4_EXECUTION` | `live` |
| `CH4_DATABASE_URL` | CH4 전용 `127.0.0.1:5544/ch4_personal` 접속 URL |
| `CH4_CHAT_CLASS`, `CH4_EMBEDDING_CLASS` | 설치한 드라이버의 `package.module:Class` |
| `CH4_CHAT_MODEL`, `CH4_EMBEDDING_MODEL` | 해당 드라이버에서 사용할 모델 이름 |
| `CH4_REASONING_EFFORT` | 선택 사항. 발제 추론 설정을 재현할 때 `low`. 드라이버 지원 필요 |

위 값을 같은 터미널에 설정하고 오프라인 실행과 같은 `uvicorn` 명령으로 시작한다. 시작 시 DB와 `vector` 확장을 확인한 뒤, 학습용 짧은 문구로 채팅·임베딩을 각각 1회 확인한다. 검증한 HTTP 결과는 `/health` 200 (`backend=langchain_pgvector`, `embedding_dimensions=1536`), `/docs` 200, OpenAPI의 과제 경로 9개, 빈 질문의 표준 422다.


수업 기본 구조와의 차이는 모델 선택과 저장 쓰기 방식이다. 발제 지정 `gpt-5-mini`와 `reasoning_effort=low`는 기존 검증에서 HTTP 403을 반환했다. 전체 재측정은 지정 모델 재시도 없이 기존 대체 모델 `gpt-6-luna`로 진행했다. 벡터 검색은 LangChain PGVector를 사용하고, 문서의 기존 해시 조회와 새 청크 반영·삭제만 동일 컬렉션에 한 트랜잭션으로 처리한다. 상품은 공식 카탈로그에서 `KoreanProductMetadata`를 구성해 JSONB에 저장한다. 표준 키의 실제 저장은 공식 상품 1건으로 확인했다.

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

빈 검증 스키마에 공식 상품 1,000건을 100개씩 10배치로 적재했고, 두 번째 호출은 1,000건을 스킵했다. 기존 색인이 있는 환경에서는 첫 호출부터 스킵될 수 있다. 정확 코드와 `KR0001` 부분 코드(노트북, 170만원 상한)는 모두 `17Z90S-KR0001`이 1위였다. 같은 자연어 질문에 16GB와 32GB 검색·클릭·예산을 각각 기록하니 `17Z90S-KR0001`과 `17Z90S-KR0009`가 각각 1위였다. 두 답변에서 키워드·시맨틱 질의, 한 줄 사양, 클릭·예산 근거를 확인했다.

#### 평가와 회귀 API 확인

실연동 서버에서 `/dataset`은 공식 상품에 근거한 골든 QA를 반환한다. `/run`의 `saved`는 로컬 전체 실측 파일의 카탈로그·골든 ID·검색 근거·지표를 대조해 재사용한다. `/regression`도 같은 파일에서 두 모드의 차이를 다시 계산한다. 새 LangChain 평가를 재현한 뒤 **서버 시작 전에** 아래와 같이 실측 파일을 지정한다. 기본 파일 `evidence/catalog_eval_live.json`은 과거 자체 SQL 실행에 사용했다. 파일이 없거나 예비 파일만 있으면 409로 안내한다.

```powershell
$env:CH4_EVAL_RESULT_PATH = (Resolve-Path 'evidence/catalog_eval_langchain_repro.json').Path
uv run --no-sync python -B -m uvicorn src.main:app --host 127.0.0.1 --port 8520
```

```powershell
$base = 'http://127.0.0.1:8520/v1/evaluations'
(Invoke-RestMethod "$base/dataset").data.dataset.Count
foreach ($mode in 'vector_only', 'hybrid_rerank') {
    $body = @{ mode = $mode; source = 'saved'; collect_only = $false } | ConvertTo-Json
    (Invoke-RestMethod -Method Post "$base/run" -ContentType 'application/json' -Body $body).data | Select-Object mode, source, cases, measured_counts, metrics, diagnostics
}
(Invoke-RestMethod -Method Post "$base/regression" -ContentType 'application/json' -Body '{}').data | Select-Object provenance, paired_cases, improvement_delta, regression_passed
```

새 모델 측정은 `source="fresh"`, `collect_only=false`로 요청한다. 먼저 공식 카탈로그 동기화를 마친다. 예를 들어 `{"mode":"hybrid_rerank","source":"fresh","collect_only":false,"question_ids":["CAT-01"]}`을 `/run`에 보내면 지정한 한 문항을 검색·생성·채점한다. `question_ids`를 생략하면 9문항을 처리한다. 새 API 결과는 저장된 전체 실측을 덮어쓰지 않는다.

`/dataset`은 3유형 9문항을 반환했다. 두 `saved` 응답의 72개 지표와 `/regression`의 9쌍·차이·회귀 판정은 새 LangChain 전체 실측 파일과 일치했다. 이전의 `CAT-01` 한 문항 `fresh` 실행은 예비 검증으로 보존했다.

### 실제 HTTP 증빙

Uvicorn에서 받은 localhost HTTP 응답과 시작 이벤트 중 검증에 필요한 필드만 화면에 옮겼다. 문서·추천 화면은 앞서 확인한 LangChain 실행을, 평가 화면은 아래 새 전체 측정을 사용한다.

<details>
<summary>1. 서버 시작·Swagger·필드별 422</summary>

![서버 초기화, Swagger 200, APIResponse 422](docs/ch4-proof/01-api.png)

</details>

<details>
<summary>2. 청킹 미리보기·증분 적재·답변과 출처</summary>

![청킹, 적재 및 스킵, 실제 청크 인용과 근거 부족](docs/ch4-proof/02-chatbot.png)

</details>

<details>
<summary>3. 상품 1,000건 적재·정확 모델 1위·활동로그 추천</summary>

![동기화, 모델코드 검색 및 활동로그별 추천](docs/ch4-proof/03-recommendation.png)

</details>

<details>
<summary>4. 골든 QA·RAGAS 4지표·회귀 판정</summary>

![현재 전체 LangChain 평가와 회귀 API 응답](docs/ch4-proof/04-evaluation.png)

</details>

[32초 시연 자료](docs/ch4-proof/api-demo.mp4)는 위의 실제 HTTP 결과 화면을 과제 순서로 보여 주는 재생본이다.


## 공식 상품 골든 QA 재현

[튜터 상품 카탈로그](https://github.com/yonggyo1125/rag_practice/blob/f050442e4a804dddbebdfd47fcc66a75c5343a72/rag-enterprise-api/data/korean_products.json)의 상품 1,000건을 사용한다. 카탈로그 Git blob SHA는 `539b5b58697c9ea7634a0291017bd65243e18599`다. 골든 QA는 모델코드 정확 매칭, 단일 상품 질의, 상품 간 비교 각 3문항이다. 사전 확인은 상품 ID·모델명·정답의 수치나 사양을 원본과 대조한다. [카탈로그](data/korean_products.json) · [골든 QA](data/catalog_golden_qa.json)

```powershell
uv sync --locked --extra catalog-eval
uv run --no-sync python -B -X utf8 -m src.catalog_eval
```

두 번째 명령은 DB·모델 호출 없이 1,000건과 QA 9문항을 확인한다. 실측 명령의 드라이버·모델 환경변수는 FastAPI 실연동과 같다. 과거 점수는 아래에 보존했고, 현재 CLI는 제공자 중립 구조화 출력으로 실행한다. 새 점수는 새로운 실행으로 기록한다.

실측은 DB·모델을 사용한다. 드라이버의 인증 환경을 설정한 전용 PowerShell 터미널에서 접속 URL을 주입한다. 저장된 결과를 보존하기 위해 재현 명령은 별도 파일에 출력한다.

```powershell
$env:CH4_DATABASE_URL = Read-Host -MaskInput 'CH4 전용 PostgreSQL 접속 URL'
try {
    # 전체 평가에 앞서 별도 스모크가 필요한 경우에만 실행
    # uv run --no-sync python -B -X utf8 -m src.catalog_eval --execute --limit 1 --output evidence/catalog_eval_smoke_repro.json
    uv run --no-sync python -B -X utf8 -m src.catalog_eval --execute --output evidence/catalog_eval_langchain_repro.json
} finally {
    Remove-Item Env:CH4_DATABASE_URL -ErrorAction SilentlyContinue
}
```

CLI는 처음 적재할 때 상품을 최대 100건씩 처리하고, 동일한 모델·데이터 지문의 상품은 건너뛴다. 아래의 과거 실측 실행은 두 동기화에서 모두 기존 자체 SQL 색인 1,000건을 재사용했다. 현재 CLI는 LangChain PGVector 컬렉션에서 색인을 준비한다. `vector_only`는 PGVector 코사인 검색 상위 5개를, `hybrid_rerank`는 BM25·PGVector 순위를 가중 RRF로 결합하고 LLM이 재정렬한 상위 5개를 답변에 사용한다. RAGAS에는 실제 답변과 동일한 순서로 문맥을 전달한다. 골든 답변은 생성 입력에서 제외하고 RAGAS의 기준 답변에만 사용한다.

## 실측 결과

### 현재 LangChain PGVector · 골든 9문항

2026-11-28에 공식 상품 색인 1,000건을 재사용해 같은 골든 9문항을 두 모드로 새로 검색·생성·채점했다. RAGAS 0.4.4 결과는 **9문항 × 2모드 × 4지표 = 72개**이며 결측과 실행 오류는 각각 0건이다. 차이는 하이브리드 재정렬 평균에서 벡터 단독 평균을 뺀 값이다.

| 지표 | `vector_only` | `hybrid_rerank` | API 차이 |
| --- | ---: | ---: | ---: |
| 맥락 정밀도 | 0.4759 | 0.8863 | +0.41033951 |
| 맥락 재현율 | 0.6111 | 0.9444 | +0.33333333 |
| 답변 충실도 | 1.0000 | 0.8944 | -0.10555556 |
| 답변 관련성 | 0.3229 | 0.6575 | +0.33458181 |

- **검색** · 상위 5개에서 필수 상품을 모두 찾은 문항은 **4/9 → 8/9**, 상품 단위는 **7/12 → 11/12**였다. RAGAS 맥락 재현율이 0.7 미만인 `RETRIEVAL_FAILURE`는 **5/9 → 1/9**였다. 재정렬 후에도 `CAT-08`의 두 번째 모델이 상위 5개에 없어 가격·램 비교가 미완성으로 남았다.
- **회귀** · `regression_passed=false`였다(허용 하락 0). 충실도가 내려간 문항은 `CAT-06/07/08`이다. `CAT-06`은 대상 사양에 98W와 60Hz가 있지만 답변의 ‘최대’ 한정과 문맥에 섞인 100W 설명이 확인됐다. `CAT-07/08`의 답변에 적힌 주요 수치는 주입 문맥과 일치했고, 해당 충실도 감점의 세부 근거는 저장 점수에서 확인되지 않았다. `CAT-02`는 맥락 정밀도, `CAT-04`는 답변 관련성도 개별 하락했다.
- **파일** · 새 측정은 로컬 `evidence/catalog_eval_langchain_live.json`에 보존했다. 실제 localhost의 `dataset`, 두 `run`, `regression`이 이 결과와 일치했다. [평가 응답 화면](docs/ch4-proof/04-evaluation.png)

### 이전 자체 SQL PGVector · 골든 9문항 보존

같은 날 자체 SQL PGVector 경로에서 실행한 별도 결과다. **9문항 × 2모드 × 4지표 = 72개**, 결측 0건이다. 두 모드에서 네 지표를 모두 측정한 동일 문항의 평균을 비교한다. 결측은 JSON에서 `null`, 표에서 빈 칸으로 표시하며 전체 문항이 완결되지 않으면 최종 차이와 회귀 판정을 비운다.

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
evidence/                    실측·스모크·실행 로그 · 로컬 보존
local_reference/             개인 백업 참고 사본 · 로컬 보존
```

`evidence/`, `local_reference/`, `.env`는 `.gitignore`에 등록돼 있다. 로컬의 원본 실행 기록은 저장소에 포함하지 않는다. 제출용 증빙은 검토 후 별도로 준비한다.
