# TripMoa AI 서버

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

TripMoa는 여행 일정을 만들고 지출을 관리하고 동행을 모집하는 서비스입니다. 이 디렉터리의 FastAPI 서버는 일정 계산, 영수증 OCR 후처리, 모집글 태그 추출, 비속어 검사를 담당합니다.

[기술 스택](#기술-스택) · [서비스 구조](#서비스-구조) · [로컬 실행](#로컬-실행) · [API 목록](#api-목록) · [API 예시](#api-예시)

기능별 흐름 · [일정 생성](#일정-생성) · [영수증 처리](#영수증-처리) · [모집글 태그 추출](#모집글-태그-추출) · [비속어 검사](#비속어-검사)

## 기술 스택

| 영역 | 기술 | 용도 |
| --- | --- | --- |
| API 서버 | Python 3.11, FastAPI, Uvicorn | HTTP API 정의 및 실행 |
| 데이터 검증 | Pydantic | 요청과 응답 형식 정의 및 검증 |
| 모델 연동 | CLOVA Studio, LangChain | 영수증 지출 항목 분류, 문구 검사, `ChatClovaX`의 `HCX-007`을 이용한 태그 추출 |
| 장소·교통 | 네이버 검색·지도 API, ODsay | 장소 검색과 구간별 대중교통 길찾기 |
| HTTP 통신 | Requests, HTTPX | 외부 API와 Spring Boot 호출 |
| 실행 환경 | Docker, Docker Compose | 로컬 서비스 빌드 및 실행 |

## 서비스 구조

```mermaid
flowchart LR
    UI["React 화면"] --> BE["Spring Boot"]
    BE --> AI["FastAPI · TripMoa AI"]
    AI --> S["일정 생성·재계산"]
    AI --> O["영수증 후처리"]
    AI --> T["모집글 태그 추출"]
    AI --> B["비속어 검사"]
    S --> N["네이버 검색·지도"]
    S --> D["ODsay"]
    O --> C["CLOVA Studio"]
    T --> C
    B --> C
    T -. "태그 후보 조회" .-> BE
    classDef core fill:#4338ca,color:#fff,stroke:#312e81
    classDef feature fill:#e0f2fe,color:#0c4a6e,stroke:#38bdf8
    class AI core
    class S,O,T,B feature
```

## 일정 생성

사용자가 고른 장소의 좌표와 여행 조건을 바탕으로 날짜별 장소 배정, 방문 순서, 도착·출발 시각을 계산합니다.

```mermaid
sequenceDiagram
    participant U as 여행 워크스페이스
    participant B as Spring Boot
    participant A as FastAPI
    U->>B: 방문 후보와 여행 조건으로 일정 생성 요청
    B->>A: POST /schedule/generate
    A->>A: 날짜별 장소 배정과 타임라인 계산
    A-->>B: 일정, 중복 경고, 적용 설정
    B-->>U: 일정 생성 결과
```

### 일정 계산 방식

```mermaid
flowchart TD
    A["방문 후보 · 여행 조건 검증"] --> B["체류 시간 추정 · 고정 방문 조건 정리"]
    B --> C{"날짜별 기준점이 있는가?"}
    C -->|있음| D["숙소·출발지·고정 장소를 고려해 날짜 배정"]
    C -->|없음| E["위·경도 기반 k-means로 가까운 장소 묶기"]
    D --> F["식사·카페 제한과 하루 시간 예산에 맞춰 재분배"]
    E --> F
    F -.-> P["생성 전 예상 · 포함 수와 제외 사유"]
    F -->|"일정 생성"| G["최근접 이웃으로 방문 순서 초안 구성"]
    G --> H["2-opt로 이동 비용 개선"]
    H --> I["식사 시간과 고정 방문을 반영해 타임라인 계산"]
    I --> J{"종료 시간 초과?"}
    J -->|아니요| M["날짜별 일정 · 제외 장소 · 경고 반환"]
    J -->|예| K{"제외할 일반 장소가 있는가?"}
    K -->|있음| L["고정 방문을 유지하고 일반 장소 제외"]
    L --> I
    K -->|없음| M
    classDef decision fill:#fef3c7,color:#78350f,stroke:#d97706
    classDef result fill:#0f766e,color:#fff,stroke:#115e59
    class C,J,K decision
    class P,M result
```

| 단계 | 적용 규칙 |
| --- | --- |
| 장소 배정 | 숙소, 출발지, 고정 방문 장소를 날짜별 기준점으로 고려합니다. 기준점이 없으면 위·경도를 기준으로 가까운 장소를 묶습니다. |
| 시간 예산 | 일일 활동 시간과 여행 페이스를 바탕으로 예상 이동·체류 시간을 감당할 수 있도록 장소를 재분배합니다. 식사 시간대와 페이스에 따라 맛집·카페 개수도 조정합니다. |
| 방문 순서 | 최근접 이웃으로 가까운 장소를 이어 초안을 만든 후, 2-opt로 경로 일부를 뒤집어 이동 비용이 줄어드는 순서를 찾습니다. 이후 카테고리 쏠림과 식사 배치를 조정합니다. |
| 종료 시간 | 종료 시간을 넘기면 고정 방문을 유지하며 일반 장소를 제외하고 시간표를 다시 계산할 수 있습니다. |

필수 입력은 장소 이름과 좌표가 담긴 `places`입니다. `hotels`와 `departure_points`로 날짜별 기준점을 지정하고, `pinned_places`로 방문 날짜·시각을 고정할 수 있습니다. `user_preferences`에서 여행 페이스와 식사 희망 시각을 설정합니다.

응답의 `itinerary`에는 날짜별 시간표와 `is_over_time`, `excluded_places`가 들어갑니다. `warnings`에는 중복 장소, `settings`에는 적용된 여행 조건이 담깁니다.

| 사용 시점 | API | 반환 내용 |
| --- | --- | --- |
| 생성 전 | `POST /schedule/estimate` | 날짜 배정 단계의 포함·제외 예상 수와 제외 사유. 타임라인 계산 후 종료 시간을 초과해 빠지는 장소는 예상에서 빠집니다. |
| 방문 순서나 체류 시간 수정 후 | `POST /schedule/recompute-day` | 지정된 순서를 기준으로 하루 방문 시각 재계산 |
| 이동 구간을 선택할 때 | `POST /schedule/transit` | ODsay의 구간별 대중교통 경로. 생성 단계에서는 기본적으로 직선거리 기반 소요 시간을 사용합니다. |

## 영수증 처리

```mermaid
sequenceDiagram
    participant U as 지출 입력 화면
    participant B as Spring Boot
    participant A as FastAPI
    participant C as CLOVA Studio
    U->>B: 영수증 업로드
    B->>B: OCR 결과에서 상호명·메뉴명·금액 추출
    B->>A: POST /ocr/analyze · 인식 결과 전달
    alt 분석할 정보가 충분함
        A->>C: 지출 메모와 카테고리 분류 요청
        C-->>A: 분류 결과
        A->>A: 응답 검증
    else 분석할 정보가 부족함
        A->>A: 기본 메모와 ETC 선택
    end
    A-->>B: itemMemo, category
    B-->>U: 자동 채움 결과
```

CLOVA 호출이나 응답 검증이 실패하면 FastAPI가 기본 메모와 `ETC`를 반환합니다. FastAPI 호출 자체가 실패하면 Spring Boot에서도 기본값을 적용합니다.

## 모집글 태그 추출

```mermaid
sequenceDiagram
    participant U as 동행 모집 화면
    participant B as Spring Boot
    participant A as FastAPI
    participant C as CLOVA Studio
    U->>B: 모집글 등록
    B->>B: 모집글 저장 및 커밋
    Note over B,A: 저장 후 비동기로 태그 추출
    B->>A: POST /mate/extract · 글 ID, 본문, 여행지
    A->>C: 캐시된 후보 태그와 본문·여행지 전달
    C-->>A: 스타일·분위기 태그
    A-->>B: post_id, style_tags, vibe_tags
    B->>B: 태그를 게시글에 연결
```

FastAPI는 시작할 때 Spring Boot의 `GET /api/mate/tags`에서 후보 태그를 가져와 캐시합니다. 이 조회가 실패하면 앱 초기화가 실패할 수 있습니다. 모집글 저장 후 모델 호출이 실패하면 추출 API에서 HTTP 500을 반환하고, 백엔드는 실패를 로그에 남깁니다.

## 비속어 검사

```mermaid
sequenceDiagram
    participant U as 여행기 또는 댓글 화면
    participant B as Spring Boot
    participant A as FastAPI
    participant C as CLOVA Studio
    U->>B: 등록 또는 수정 요청
    B->>A: POST /badword/check · 검사할 문구
    alt 일반 문구
        A->>C: 문구 검사 요청
        C-->>A: 분류 결과
    else 의미 없는 반복 패턴
        A->>A: 차단하지 않음으로 처리
    end
    A-->>B: isBlocked, reason
    alt 차단 대상
        B-->>U: 등록 또는 수정 거절
    else 차단 대상 아님
        B->>B: 등록 또는 수정 처리 계속
    end
```

여행기는 제목과 본문을, 댓글은 내용을 검사합니다. 모델 호출이나 응답 처리에 실패하면 FastAPI는 `isBlocked: false`를 반환합니다.

## 로컬 실행

아래 환경 변수는 AI 서버 설정에 사용합니다. 외부 API 설정은 사용하는 기능에 맞게 채웁니다.

| 환경 변수 | 용도 |
| --- | --- |
| `NAVER_CLIENT_ID`, `NAVER_CLIENT_SECRET` | 네이버 검색 API 인증 |
| `NAVER_MAP_CLIENT_ID`, `NAVER_MAP_CLIENT_SECRET` | 네이버 지도 API 인증 |
| `ODSAY_API_KEY`, `ODSAY_REFERER` | ODsay API 인증 및 요청 출처 |
| `ODSAY_ON_GENERATE` | 일정 생성 중 ODsay 호출 활성화. 기본값 `false` |
| `ODSAY_DAILY_LIMIT`, `ODSAY_MAX_CALLS_PER_REQUEST` | 일일 및 요청당 ODsay 호출 상한 |
| `CLOVA_API_KEY`, `CLOVA_API_URL` | 영수증 후처리 API 인증 및 주소 |
| `CLOVASTUDIO_API_KEY` | 모집글 태그 추출에 쓰는 `ChatClovaX` 인증. [NAVER Cloud 연동 가이드](https://guide.ncloud-docs.com/docs/en/clovastudio-dev-langchain) 참고 |
| `BADWORD_API_KEY`, `BADWORD_API_URL` | 비속어 검사 API 인증 및 주소 |
| `SPRING_BOOT_URL`, `CORS_ALLOWED_ORIGINS` | Spring Boot 주소 및 허용 브라우저 출처. 로컬 Compose에서 지정 |

### Python으로 실행

1. [백엔드 실행 안내](../Backend/README.md#로컬-실행)에 따라 Spring Boot를 먼저 시작합니다. FastAPI는 시작하면서 `GET /api/mate/tags`를 호출하므로 이 경로가 응답해야 합니다.
2. `Ai/app/.env`를 준비하거나 실행할 터미널에 환경 변수를 설정합니다. Spring Boot가 같은 PC의 8080번 포트에서 실행 중이라면 `SPRING_BOOT_URL=http://localhost:8080`으로 설정합니다. 실제 호출할 기능에 필요한 외부 API 설정도 위 표에 맞춰 준비합니다.
3. 저장소에서 `Ai` 폴더를 열고 Python 3.11로 가상 환경을 만든 뒤 실행합니다.

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir app --host 127.0.0.1 --port 8000
```

macOS·Linux

```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m uvicorn main:app --app-dir app --host 127.0.0.1 --port 8000
```

실행 후 [서버 상태](http://localhost:8000/health)와 [Swagger UI](http://localhost:8000/docs)에서 확인할 수 있습니다. 시작 중 태그 조회가 실패하면 `SPRING_BOOT_URL`과 Spring Boot의 `/api/mate/tags` 응답을 먼저 확인합니다.

### 로컬 Compose 파일이 있는 경우

아래 명령과 구동 흐름은 프로젝트 최상위 폴더에 `docker-compose.local.yml`을 별도로 갖고 있는 환경에 해당합니다. 내려받은 프로젝트에 이 파일이 없다면 이 절의 명령과 포트는 적용되지 않습니다.

Docker와 Docker Compose를 설치하고, 이 구성에서 읽는 `Backend/.env`와 `Ai/app/.env`를 준비합니다. `docker-compose.local.yml`이 있는 폴더에서 실행합니다.

```bash
docker compose -f docker-compose.local.yml up -d --build
```

### 로컬 구동 흐름

```mermaid
flowchart LR
    DB["MySQL · 상태 검사 통과"] --> BE["Spring Boot 시작"]
    R["Redis · 상태 검사 통과"] --> BE
    BE -->|"컨테이너 시작"| UI["프런트엔드 시작"]
    BE -->|"actuator/health 통과"| AI["FastAPI 시작"]
    AI --> H["GET /health"]
```

브라우저에서는 [TripMoa 화면](http://localhost:3000), [FastAPI Swagger](http://localhost:8000/docs), [FastAPI 상태 확인](http://localhost:8000/health)을 열 수 있습니다. Compose 네트워크 안에서 Spring Boot는 `http://python:8000`으로, FastAPI는 `http://backend:8080`으로 호출합니다. 브라우저에서 Spring Boot API를 호출하는 주소는 `http://localhost:8080`입니다.

```bash
docker compose -f docker-compose.local.yml ps -a
docker compose -f docker-compose.local.yml logs --tail=100 backend python
docker compose -f docker-compose.local.yml logs -f python
```

AI 컨테이너가 뜨지 않으면 백엔드 상태와 태그 목록 초기 조회 로그를 확인합니다. `/health`가 응답하는데 특정 기능만 실패하면 해당 외부 API 설정과 AI 로그를 확인합니다.

## API 목록

| 메서드 | 경로 | 동작 |
| --- | --- | --- |
| GET | `/health` | 서버 상태와 버전 확인 |
| GET | `/schedule/search` | `query`로 장소 검색 |
| POST | `/schedule/estimate` | 일정에 포함될 장소 수 예상 |
| POST | `/schedule/generate` | 날짜별 일정 생성 |
| POST | `/schedule/recompute-day` | 하루 타임라인 재계산 |
| POST | `/schedule/transit` | 두 지점 사이 대중교통 경로 조회 |
| POST | `/schedule/calculate_distance` | 두 지점 사이 거리와 이동 시간 계산 |
| POST | `/ocr/analyze` | 영수증 지출 메모와 카테고리 반환 |
| POST | `/mate/extract` | 모집글의 스타일·분위기 태그 반환 |
| POST | `/badword/check` | 문구의 차단 여부와 사유 반환 |

## API 예시

### 여행 일정 생성

`POST /schedule/generate`에 서울에서 두 장소를 도보로 방문하는 당일 일정 조건을 전달합니다.

방문 후보는 여행 일수 이상이어야 합니다. 일일 시작·종료 시각은 `HH:mm` 형식으로 보내고 종료 시각을 시작 시각보다 늦게 지정합니다. `start_date`와 `end_date`를 모두 보내면 서버가 날짜 범위를 기준으로 `n_days`를 보정합니다. 장소가 부족하거나 일일 활동 시간이 올바르지 않으면 HTTP 400을 반환합니다.

```json
{
  "places": [
    { "name": "경복궁", "lat": 37.5796, "lng": 126.9770 },
    { "name": "국립현대미술관 서울", "lat": 37.5788, "lng": 126.9801 }
  ],
  "n_days": 1,
  "transportation_mode": "도보",
  "daily_start_time": "10:00",
  "daily_end_time": "17:00"
}
```

### 영수증 후처리

`POST /ocr/analyze`에 OCR에서 인식한 내용을 전달합니다.

```json
{
  "storeName": "트립모아 식당",
  "menuName": "비빔밥",
  "totalAmount": 12000
}
```

음식 지출로 분류한 경우의 응답 예시입니다.

```json
{
  "itemMemo": "비빔밥",
  "category": "FOOD"
}
```

## 코드 위치

| 경로 | 역할 |
| --- | --- |
| [app/main.py](app/main.py) | FastAPI 앱과 라우터 등록 |
| [app/config.py](app/config.py) | 환경 변수와 외부 API 설정 |
| [app/features/schedule/](app/features/schedule/) | 장소 검색, 일정 배정, 타임라인 재계산 |
| [app/features/ocr/](app/features/ocr/) | 영수증 OCR 결과를 바탕으로 지출 항목 분석 |
| [app/features/matetag/](app/features/matetag/) | 태그 후보 조회와 구조화된 태그 추출 |
| [app/features/badword/](app/features/badword/) | 문구 검사와 응답 변환 |
