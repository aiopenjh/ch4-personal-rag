# 주거 법령 RAG 실행과 HTTP 검증

[README 빠른 실행](../README.md#빠른-실행) · [상세 실측과 한계](law-evaluation.md)

## 개인 DB 및 모델 연동

```powershell
uv sync --locked --extra law-eval
$env:CH4_EXECUTION = 'live'
$env:CH4_DATABASE_URL = Read-Host -MaskInput 'CH4 전용 PostgreSQL 접속 URL'
$env:CH4_CHAT_CLASS = 'langchain_openai:ChatOpenAI'
$env:CH4_CHAT_MODEL = 'gpt-6-luna'
$env:CH4_EMBEDDING_CLASS = 'langchain_openai:OpenAIEmbeddings'
$env:CH4_EMBEDDING_MODEL = 'text-embedding-3-small'
$env:OPENAI_API_KEY = Read-Host -MaskInput '본인 실행 환경의 모델 API 키'
uv run --no-sync python -B -m uvicorn src.main:app --host 127.0.0.1 --port 8520
```

CH4 전용 로컬 PostgreSQL `127.0.0.1:5544/ch4_personal`에 `vector` 확장이 필요하다. 접속 URL에는 본인 로컬 DB의 사용자와 비밀번호를 지정한다. 이 명령은 실측에 사용한 `gpt-6-luna`와 1,536차원 임베딩 설정이다. `CH4_EXECUTION=live`는 로컬 `.env`도 읽고 기존 환경변수를 우선한다. 인증값과 접속 URL은 본인 실행 환경에 둔다.

새 개인 DB에서는 사용할 스키마를 준비한 뒤 `POST /v1/laws/sync`를 한 번 실행한다. 별도 스키마에 만들어 둔 색인을 재사용하려면 서버 실행 전에 본인 스키마가 포함된 `PGOPTIONS`를 설정한다. 법령 스냅샷·청킹·임베딩 지문별로 컬렉션이 구분된다. 저장 평가 API를 확인하려면 본인 실측 파일을 `CH4_EVAL_RESULT_PATH`로 지정한다.

## 실제 요청 예시

PowerShell 두 번째 터미널에서 실행한다.

```powershell
$base = 'http://127.0.0.1:8520'
function Invoke-CH4Post($path, $body) {
    Invoke-RestMethod "$base$path" -Method Post -ContentType 'application/json; charset=utf-8' -Body ($body | ConvertTo-Json -Depth 8 -Compress)
}
Invoke-RestMethod "$base/health"
Invoke-CH4Post '/v1/chatbot/chunks/preview' @{ text = ('주거용 건물의 임대차에 관한 법령을 확인합니다. ' * 70) }
Invoke-CH4Post '/v1/laws/sync' @{}
Invoke-CH4Post '/v1/chatbot/documents/index' @{}
Invoke-CH4Post '/v1/laws/search' @{ query = '주택임대차보호법 제6조의2'; mode = 'hybrid' }
Invoke-CH4Post '/v1/chatbot/ask' @{ question = '묵시적 갱신 뒤 세입자가 계약을 해지하면 언제부터 효력이 있나요?' }
```

`/v1/laws/sync`와 `/v1/chatbot/documents/index`는 같은 공식 코퍼스 증분 동기화다. `/v1/laws/search`에서 `hybrid`는 가중 RRF, `hybrid_rerank`는 후보를 구조화 모델로 재정렬한다. 정확한 법령명과 조번호가 같이 주어지면 하이브리드 검색에서 해당 조문의 근거를 먼저 보여준다.

서버는 시작할 때 공식 조문을 청킹한다. 두 동기화 경로는 준비된 청크 중 누락된 것만 적재한다. 미리보기는 요청 본문만 분할한다.

### 판본 간 증분 동기화

판본·청킹·모델로 계산한 기존 컬렉션 이름을 유지한다. 새 판본으로 처음 동기화하면 같은 개인 DB 스키마의 다른 컬렉션에서 임베딩 클래스·모델·차원, 청크 입력의 SHA-256과 본문이 모두 일치하는 벡터를 복사한다. 복사할 때는 새 판본의 조항 ID·시행일·공식 URL을 기록한다. 변경·신규 본문은 임베딩을 호출하고, 새 판본에서 빠진 조문은 그 판본에 적재하지 않는다. 기존 판본은 계속 조회할 수 있다.

응답의 `indexed_chunks`는 이번에 저장한 수, `embedded_chunks`는 이번에 임베딩한 수, `reused_chunks`는 다른 판본에서 복사한 수다. `skipped_chunks`는 이번 판본에 저장되어 있던 수다. `batch_sizes`는 저장 묶음 크기, `embedding_batch_sizes`는 새 임베딩 요청에 포함된 청크 수다. 오프라인에서는 로컬 해시 임베딩만 사용한다.

이 변경 전에 색인돼 임베딩 정보가 없는 컬렉션은 그대로 읽을 수 있다. 벡터 재사용은 출처가 확인되는 컬렉션부터 가능하다. 임베딩 정보가 없는 부분 적재본의 남은 청크를 같은 컬렉션에 채우거나 등록된 모델 설정과 다른 동기화를 요청하면 HTTP 409를 반환한다. 쓰기는 묶음별로 완료하므로 실패 후 같은 요청을 재실행하면 이미 저장한 묶음을 건너뛴다.

격리 fixture용 DB 스키마에는 해당 스키마의 LangChain PGVector 테이블이 준비되어 있어야 한다. `search_path`만 바꾸면 뒤의 `public`에 있는 테이블이 사용될 수 있다.

챗봇의 `hybrid_rerank`는 질문의 필수 요구를 최대 네 항목으로 나눈다. 기존 검색 후보에 항목별 BM25 근거와 공식 조문이 위임·인용한 연결 조문을 추가한다. 재정렬에서 필수 항목별 근거를 먼저 배치해 상위 5개로 답한다. 일부만 확인되면 `partial_evidence`와 `missing_requirements`를 반환하고, 확인된 답에만 출처를 붙인다. 전부 확인되지 않으면 `insufficient_evidence`와 빈 `sources`를 반환한다. 색인 준비 부족과 모델 오류는 HTTP 오류로 구분한다. `vector_only`는 비교 대조군으로 기존 경로를 따른다.

## 법령 검색과 최근 질문 추천 재현

개인 실연동 서버에서 색인을 준비한 뒤 [앞의 요청 함수](#실제-요청-예시)가 있는 터미널에서 실행한다.

```powershell
foreach ($q in '주택임대차보호법 제6조의2', '주택임대차보호법 시행령 제7조') {
    (Invoke-CH4Post '/v1/laws/search' @{query=$q; mode='hybrid'; top_k=1}).data.items |
        Select-Object rank, law_name, article, source_url
}

$query = '임대차 계약 신고를 할 때 기준 금액과 계약서 제출 시 확정일자 인정 요건을 알려주세요.'
foreach ($mode in 'hybrid', 'hybrid_rerank') {
    $data = (Invoke-CH4Post '/v1/laws/search' @{query=$query; mode=$mode; top_k=5}).data
    $data | Select-Object mode, model_reranked
    $data.items | Select-Object rank, law_name, article, source_url
}

$question = '조금 전에 물어본 주거 법령의 절차에 해당하는 조문을 찾아주세요.'
$sessions = @(
    @{name='갱신·해지'; history=@('묵시적으로 갱신된 전세 계약을 중간에 해지하면 언제 효력이 생기나요?')}
    @{name='계약 신고'; history=@('새 임대차 계약의 신고 금액과 기한을 확인 중입니다.')}
    @{name='이력 없음'; history=@()}
)
foreach ($session in $sessions) {
    $session.name
    $data = (Invoke-CH4Post '/v1/laws/activity' @{question=$question; recent_questions=$session.history}).data
    $data.queries
    $data.items | Select-Object law_name, article, related_question, reason, evidence_line, source_url | Format-List
}
```

`/v1/laws/search`는 검색 순위와 조문 출처를 반환한다. `/v1/laws/activity`는 요청마다 제공한 `recent_questions`로 키워드·시맨틱 검색어를 만들고, 후보를 재정렬해 추천 이유와 검증된 원문 한 줄을 반환한다. 세션 간 이력은 저장하지 않는다. 이력이 빠진 모호한 질문에도 일반 추천이 나올 수 있다. [실제 순위·이력별 추천·한계](law-activity-proof.md)

### 법령 범위와 최소 유사도

`/v1/laws/search`, `/v1/chatbot/ask`, `/v1/chatbot/ask/tools`에 `law_name`, `snapshot`(예 `2026-11-28`), `min_similarity`(0~1)를 선택해서 전달할 수 있다. PGVector는 JSONB의 판본 지문과 지정 법령명으로 벡터 정렬 전에 범위를 제한한다. 최소 유사도를 명시하면 해당 범위의 벡터 후보 20개에서 코사인 유사도(`1 - distance`)가 기준 이상인 청크만 이후 BM25·정확 조문·연결 조문·재정렬 후보로 남긴다. 이 조건은 도구 모드가 검색어를 다시 만들 때도 적용된다. 모르는 법령명과 보유하지 않은 스냅샷은 422로 반환한다. 골든 평가는 이 옵션을 요청하지 않는 기존 경로로 유지한다.

Swagger의 `POST /v1/laws/search`에서 다음 요청을 실행해 보류를 확인할 수 있다.

```json
{
  "query": "광학 망원경 초점을 맞추는 방법은 무엇인가요?",
  "law_name": "주택임대차보호법",
  "snapshot": "2026-11-28",
  "min_similarity": 0.6
}
```

실연동 Swagger의 위 요청은 HTTP 200, `status=insufficient_evidence`, `items=[]`를 반환했다. `/v1/laws/activity`는 각 추천 조문에 `related_question`, `reason`, 검증된 공식 청크에서 가져온 `evidence_line`과 출처를 붙인다. 실측에서는 이전 임대차 신고 기한 질문과 [부동산 거래신고 등에 관한 법률 제6조의2](https://www.law.go.kr/LSW/lsInfoR.do?lsiSeq=259641&ancYnChk=0&efYd=20240517#J6:2)를 연결했고, 응답의 한 줄이 실제 청크 본문에 있는지 확인했다.

## 법령 검색 도구 실습 API

`POST /v1/chatbot/ask/tools`는 튜터 실습의 도구 호출 흐름을 개인 법령 RAG에 적용한 API다.

- **튜터 예제의 구조** · `@tool(..., args_schema=...)`로 스키마를 명시하고 `bind_tools`로 등록한다. 제한된 반복 안에서 `AIMessage`를 대화에 추가하고 `AIMessage.tool_calls`를 순회한다. 이름으로 등록된 도구를 찾아 인자로 실행한 뒤, 원래 `tool_call_id`를 넣은 `ToolMessage`를 다음 모델 요청에 전달한다. [LangChain 도구 연동 실습 4~5절](https://app.notion.com/p/421578ecea31802cab60ff1fc15ef899)
- **개인 CH4 적용** · 실습의 예시 도구 자리에는 기존 PGVector 색인을 읽는 `search_housing_law` 하나를 연결한다. 기존 동기 FastAPI 서비스에 맞춰 `invoke`를 사용하며, 검색은 최대 2회, 도구 연동 모델 요청은 최대 3회다. 공식 청크 인용 검증, 빈 결과 보류, 호출 이력과 오류 상태는 개인 과제에서 추가했다.

```powershell
Invoke-CH4Post '/v1/chatbot/ask/tools' @{ question = '법령 검색 도구로 주택임대차보호법 제6조의2를 조회해 묵시적 갱신 후 해지 통지의 효력 시점을 알려주세요.' }
```

`tool_calls`에는 모델이 요청해 실제 실행한 호출의 ID·이름·검색 결과 수만 담는다. 호출이 없으면 `no_tool_call`과 빈 목록으로 종료한다. 검색 후 근거가 확보되지 않으면 `insufficient_evidence`와 빈 출처를 반환한다. 입력 오류는 422, 색인 미준비는 409, 모델·도구 요청·인용 오류와 한도 초과는 502, 오프라인과 검색 장애는 503으로 구분한다.

2026-11-28에 `gpt-6-luna`와 같은 개인 PGVector 색인으로 실제 localhost HTTP를 확인했다.

| 요청 | HTTP / 응답 | 검색 실행 / 반환 | 다음 모델 요청 |
| --- | --- | --- | --- |
| 묵시적 갱신 후 해지 효력 | 200 / `answered`, 3개월과 공식 조문 인용 | 1회 / 1건 | 같은 호출 ID의 `ToolMessage` 포함 |
| 수집판에 없는 조문 정확 조회 | 200 / `insufficient_evidence`, 출처 0건 | 1회 / 0건 | 같은 ID의 빈 결과 `ToolMessage` 포함 |
| 법령 조회가 필요 없는 인사 | 200 / `no_tool_call`, 출처 0건 | 0회 / 0건 | 첫 모델 응답에서 종료 |

빈 질문의 422도 확인했다. 검색 전후 색인 행은 1,241개였고, 기존 골든 결과 파일을 사용한 회귀 API는 200과 9쌍을 반환했다. 실제 호출 증빙은 로컬 `evidence/law_tool_http_live.json`에 보존했다. [인용한 공식 시행판본](https://www.law.go.kr/LSW/lsInfoR.do?lsiSeq=276291&ancYnChk=0&efYd=20260102#J6:2)

## 골든 QA 평가 재현

새 체크아웃에서는 [개인 DB 및 모델 연동](#개인-db-및-모델-연동)의 잠금 설치·환경변수를 적용하고, 서버의 `POST /v1/laws/sync`로 색인을 준비한다. 처음에는 실측 파일이 없어 `source=saved`와 회귀 API가 `EVALUATION_EVIDENCE_REQUIRED`(409)를 반환한다. 색인 준비 뒤 CLI로 새 실측 파일을 만든다. 현재 문항은 정확한 조문 3개, 단일 근거 3개, 복수 근거 3개다. 답변 생성에는 각 검색 모드의 상위 5개 본문을 전달하고 골든 정답은 RAGAS 채점 입력에 사용한다. [개인 법령 골든 QA](../data/law_golden_qa.json)

```powershell
$resultPath = "evidence/law_eval_repro_$(Get-Date -Format yyyyMMdd-HHmmss).json"
uv run --no-sync python -B -X utf8 -m src.law_eval --execute --output $resultPath
if (-not (Test-Path -LiteralPath $resultPath)) { throw '실측 파일 생성 실패' }
$env:CH4_EVAL_RESULT_PATH = (Resolve-Path -LiteralPath $resultPath).Path
```

결과 경로를 지정한 터미널에서 [실연동 서버 명령](#개인-db-및-모델-연동)으로 서버를 실행한다. 이미 띄운 프로세스에는 다른 터미널의 환경변수가 반영되지 않는다. 아래 요청은 [두 번째 터미널의 요청 함수](#실제-요청-예시)로 보낸다.

```powershell
Invoke-RestMethod "$base/v1/evaluations/dataset"
foreach ($mode in 'vector_only', 'hybrid_rerank') {
    (Invoke-CH4Post '/v1/evaluations/run' @{mode=$mode; source='saved'; collect_only=$false}).data |
        Select-Object cases, measured_counts, metrics, retrieval, diagnostics
}
(Invoke-CH4Post '/v1/evaluations/regression' @{}).data |
    Select-Object paired_cases, improvement_delta, regression_passed
```

`source=saved`는 새 실측 파일을 읽으며 모델을 다시 호출하지 않는다. 법령·청킹·골든 QA 지문, 모델 또는 실제 검색 청크가 다르면 `EVALUATION_EVIDENCE_MISMATCH`(409)를 반환한다. `source=fresh`는 모델을 호출한다. CLI 종료 코드 2는 지표가 일부 빠진 상태로 파일이 남았다는 뜻이다. 결측값은 `null`이고, 9쌍 모두에 네 지표가 있어야 전체 차이와 기본 허용 하락 0의 회귀 판정을 확정한다.

## 공식 법령 스냅샷

2026-11-28 기준 국가법령정보센터의 주택임대차, 거래신고, 민간·공공임대, 전세사기 지원, 주거기본·급여, 주택 공급·주택법 관련 **법령 17종, 원본 조문 992건**이다. 각 법령의 훈령·별표·서식과 개별 모집공고는 수집 범위 밖이다. 삭제 조문 12건을 제외했고, 같은 조문이나 같은 본문을 반복해 수를 늘리지 않았다. 원본 약 1,000건과 색인 청크 **1,241개**는 별도 집계다. 청크는 조문 경계를 유지하고, 긴 조문만 최대 1,100자와 겹침 100자 기준으로 분할했다. 청크에 붙인 법령명·조번호·제목은 본문 분할 길이와 별도다. [법령별 출처·시행판본·건수](../data/law_sources.json) · [국가법령정보센터](https://www.law.go.kr/) · [저작권법 제7조](https://www.law.go.kr/lsLinkCommonInfo.do?chrClsCd=010202&lsJoLnkSeq=1029423769)

`source_url`은 수집 당시 시행판본의 공식 본문과 조문 앵커를 가리킨다. 응답의 `effective_on`은 **법령 판본 시행일**, `article_effective_on`은 원본에 해당 조문 시행일이 별도로 표시된 때의 값이다. 질의에 적용될 과거 경과조치 전체나 스냅샷 이후 개정은 이 색인의 범위 밖이다. 본문과 식별값이 스냅샷과 일치하는 검색 청크만 인용한다. [원본 스냅샷 재수집 방법](../data/README.md)

## 최신 챗봇 시연 · 2026-11-28

![실연동 일반 모드에서 묵시적 갱신 해지 답변과 제6조의2 출처](law-proof/law-chat-live.jpg)

[390px 모바일 실연동 화면](law-proof/law-chat-mobile.jpg) · [12초 화면 시연](law-proof/law-chat-walkthrough.mp4). 영상은 실제 브라우저의 데스크톱·모바일 캡처를 이어 붙인 재생본이다.

| 확인 항목 | 이번 확인 결과 |
| --- | --- |
| 일반 답변과 원문 | 해지 효력이 통지를 받은 날부터 3개월 후 발생한다고 답하고, 주택임대차보호법 제6조의2 공식 출처 1개 표시. 공식 사이트에서 해당 조문과 시행판본 확인 |
| 도구와 필터 | 주택임대차보호법·2026-11-28 판본 범위에서 실제 도구를 1회 실행하고 제6조의2 인용. 최소 유사도 0.35를 추가한 별도 질문에서는 도구 1회 실행 뒤 빈 출처로 보류 |
| 근거 부족 | 일반 모드의 무관 질문에 `근거 부족`과 빈 인용을 표시. 도구 호출 없이 끝난 별도 요청은 `도구 호출 없음`과 실행 0회를 표시 |
| 입력·오류·모바일 | 예시 입력·새로고침 후 초안·키보드 전송·대기 상태와 360/390px 한 열 확인. HTTP 503은 격리 응답으로 `서버 오류`와 입력 보존을 확인 |
| 키 없는 실행 | 별도 오프라인 FastAPI에서 메모리 색인 1,241청크와 브라우저 검색 미리보기·원문 링크 확인 |

동일 서버의 실제 HTTP에서 골든 `dataset`, 두 모드 저장 결과 `run`, `regression`을 다시 확인했다. 새 필터 비교와 별개로 기존 실측 72개를 반환한다.

## 기존 HTTP 증빙

2026-11-28 실연동 확인에서 `127.0.0.1:8520`의 일반 답변, 무관 질문 보류, 법령·스냅샷 범위, 도구 호출과 인용, 질문 기록 근거 및 평가 API를 검사했다. 브라우저 채팅에서 일반 모드의 보류와 도구 모드의 호출 1회·공식 출처를 확인했다. Swagger에서는 위 필터 요청의 빈 결과를 재현했다.

| 검사 | 실제 결과 |
| --- | --- |
| 법령 범위 및 임계치 | 지정 법령만 검색된 사례 2건, 미보유 스냅샷 422, 무관 답변 `insufficient_evidence`와 빈 출처 |
| 일반 답변 / 도구 답변 | 각각 공식 제6조의2 인용. 단일 호출 관측 6.62초 / 4.78초 |
| 질문 기록 | 연결 질문·적합 이유·공식 한 줄을 반환. 단일 호출 관측 10.82초 |
| 평가 | `dataset`, 두 `run`, `regression` 모두 200. 저장된 9문항 결과와 일치 |

이 표는 이전 동작 검증의 단일 요청 관측값이다. 로컬 `evidence/law_chat_live_check.json`에 보존했다.

기준선의 실제 localhost 응답에서 검증 필드만 발췌한 화면이다. [32초 시연 재생본](law-proof/law-demo.mp4)은 같은 응답을 과제 순서로 보여 준다. [필수 항목 기반 재평가](law-evaluation.md#고정-골든-9문항-재평가)

## 질문 대상 확인과 한 턴 이어가기

이전 버전은 전체 법령·최소 유사도 0에서 “똥이 묵시적으로 갱신됐는데 중간에 나가려면 어떻게 해?”를 임대차 질문으로 단정하고 제6조의2를 인용했다. 이제 실연동 일반·도구·HyDE는 검색 전에 원질문의 대상과 문맥을 같은 기준으로 판별한다. 대상이 불분명하면 확인 질문 한 번과 빈 출처를 반환한다. 범위 밖은 `근거 부족`, 모델이나 검색의 실패는 오류로 표시한다.

| 입력 | 기대 결과 | 실제 브라우저 결과 |
| --- | --- | --- |
| 전세가 묵시적으로 갱신됐는데 중간에 나가려면 어떻게 해? | 해지 통지와 효력 시점, 공식 출처 | 3/3 답변, 제6조의2 인용 |
| 전세가 묵시적으로 갱신됬는데 중간에 나가려면 어떻게 해? | 단순 오타를 포함한 정상 질문과 같은 처리 | 3/3 답변, 제6조의2 인용 |
| 똥이 묵시적으로 갱신됐는데 중간에 나가려면 어떻게 해? | 전세나 월세 계약인지 확인, 빈 출처 | 3/3 확인 필요, 빈 출처 |
| 필름 카메라의 셔터 속도는 어떻게 조절하나요? | 근거 부족, 빈 출처 | 3/3 근거 부족, 빈 출처 |

`127.0.0.1:8520`에서 전체 법령·최소 유사도 0으로 확인했다. 도구 모드에서 초기 검색 인자 오류와 응답 형식 오류가 각각 한 번 발생했다. 정확 조회 인자 안내를 보완하고, 도구가 실행된 뒤 형식만 어긋나면 같은 조문으로 기존 정형 답변을 생성하도록 했다. 재검증에서 도구 4/4가 기대 상태를 충족했다. 판별 오류의 HTTP 502와 격리 HTTP 503 화면을 따로 확인했다. 이 확인은 기존 필터·HyDE 점수와 별도이며, 새 판별 단계의 전체 품질과 지연은 재측정하지 않았다.

확인 직후 “전세요”나 “월세요”처럼 계약 유형만 답하면 원질문을 다음 한 턴에 이어서 처리한다. 새 질문을 보내면 확인 대기는 끝난다. 깨끗한 소스의 실연동 브라우저에서 두 짧은 답 모두 제6조의2를 인용했다. 확인 직후 새 질문을 보내자 제2조를 인용했고, 이후 “전세요”는 이전 해지 질문을 이어 가지 않았다. 주택임대차보호법·2026-11-28 스냅샷을 설정한 후속 답변에도 필터가 적용됐다. 최소 유사도 0에서는 제6조의2를 인용했고, 1에서는 빈 출처로 보류했다.

![실제 챗봇의 확인 질문과 빈 출처](law-proof/law-clarification.webp)

## 로컬 회귀 테스트

```powershell
uv run --no-sync python -B -m unittest discover -s tests -q
```

API 진입점은 `src/main.py`, 검색은 `shared/services/law.py`, 평가는 `src/law_eval.py`에 있다.
