# Agentic RAG - 학습용 프로젝트

> 스스로 판단하고 재검색하는 지능형 RAG 시스템

## 🎯 프로젝트 목표

이 프로젝트는 **Agentic RAG**의 핵심 개념을 이해하기 위한 학습용 프로젝트입니다.

### 일반 RAG vs Agentic RAG

```
[일반 RAG]
질문 → 검색(1회) → 결과를 그대로 사용 → 답변

[Agentic RAG]
질문 → 검색 → 평가 → 부족하면? → 재검색 → 평가 → ... → 답변
                ↑___________________________________|

핵심: AI가 "검색 결과가 충분한가?"를 스스로 판단합니다.
```

## 🏗️ 아키텍처

```
┌─────────────────────────────────────────────────────────────┐
│                     AgenticRAG (Agent)                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌───────────┐    ┌───────────────┐    ┌───────────────┐   │
│  │  Planner  │───▶│  Retrievers   │───▶│  Evaluator    │   │
│  │           │    │               │    │               │   │
│  │ 검색 전략 │    │ Vector / SQL  │    │ 충분성 판단   │   │
│  └───────────┘    └───────────────┘    └───────┬───────┘   │
│                                                 │           │
│                         ┌───────────────────────┘           │
│                         ▼                                   │
│                  ┌─────────────┐                           │
│                  │ 충분하면    │ → 답변 생성               │
│                  │ 부족하면    │ → 재검색 (루프)           │
│                  └─────────────┘                           │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 📁 프로젝트 구조

```
agentic-rag/
├── main.py                    # 실행 진입점
├── pyproject.toml             # 의존성 정의 (uv 호환)
├── requirements.txt           # pip용 의존성
├── README.md                  # 이 파일
│
├── src/agentic_rag/
│   ├── __init__.py            # 패키지 초기화
│   ├── agent.py               # 🎯 메인 에이전트 (핵심!)
│   ├── claude_client.py       # Claude Agent SDK 래퍼
│   ├── planner.py             # 검색 전략 수립
│   ├── evaluator.py           # 결과 충분성 판단 (핵심!)
│   ├── vector_store.py        # 벡터 저장소
│   └── retrievers/
│       ├── vector_retriever.py  # 문서 검색
│       └── sql_retriever.py     # DB 검색
│
└── data/
    ├── setup_database.py      # DB 초기화 스크립트
    ├── store.db               # SQLite 데이터베이스
    └── docs/                  # 샘플 문서들
        ├── 회사정책_반품.md
        ├── 회사정책_배송.md
        └── 회사정책_멤버십.md
```

## 🚀 실행 방법

### 방법 1: uv 사용 (권장)

```bash
cd agentic-rag

# 가상환경 생성 + 의존성 설치 (한 번에)
uv sync

# 데이터베이스 설정
uv run python data/setup_database.py

# 실행
uv run python main.py

# 데모 모드
uv run python main.py --mode demo

# 상세 로그
uv run python main.py --verbose
```

### 방법 2: pip 사용

```bash
cd agentic-rag

# 가상환경 생성
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt

# 데이터베이스 설정
python data/setup_database.py

# 실행
python main.py
```

## 📦 의존성

| 패키지 | 용도 |
|--------|------|
| `claude-agent-sdk` | 로컬 Claude CLI를 Python에서 사용 (구 claude-code-sdk) |
| `chromadb` | 벡터 저장소 (문서 임베딩 + 유사도 검색) |
| `anyio` | 비동기 처리 (asyncio/trio 호환) |

> 💡 `chromadb`는 내부적으로 `sentence-transformers`, `numpy` 등을 포함합니다.

## 📖 핵심 컴포넌트 설명

### 1. ClaudeClient (`claude_client.py`)

Claude Agent SDK를 래핑하여 로컬 Claude CLI를 사용합니다.

```python
client = ClaudeClient(cwd="/path/to/project")
response = await client.ask("질문")
json_response = await client.ask_for_json("JSON으로 응답해줘")
```

**왜 Claude Agent SDK인가?**
- 기존 Claude 구독 활용 (추가 API 비용 없음)
- 로컬에서 실행 가능
- Claude CLI가 자동으로 번들됨

### 2. QueryPlanner (`planner.py`)

질문을 분석하고 검색 전략을 수립합니다.

```python
# "VIP 고객의 반품 기간은?" 질문 분석 결과:
{
    "searches": [
        {"type": "sql", "query": "SELECT * FROM customers WHERE membership='vip'"},
        {"type": "vector", "query": "반품 기간 정책"}
    ]
}
```

### 3. Retrievers (`retrievers/`)

실제 검색을 수행합니다.

- **VectorRetriever**: ChromaDB를 사용한 의미 기반 문서 검색
- **SQLRetriever**: SQLite 데이터베이스 쿼리

### 4. Evaluator (`evaluator.py`) ⭐

**Agentic RAG의 핵심!**

검색 결과가 질문에 답하기에 충분한지 평가합니다.

```python
evaluation = await evaluator.evaluate(question, results)

if evaluation.status == "sufficient":
    # 답변 생성
elif evaluation.status == "insufficient":
    # 재검색 (suggested_queries 사용)
```

### 5. AgenticRAG (`agent.py`)

모든 컴포넌트를 조율하는 오케스트레이터입니다.

```python
agent = AgenticRAG(docs_dir="data/docs", db_path="data/store.db")
await agent.initialize()
response = await agent.ask("VIP 고객의 반품 기간은?")
```

## 🎓 학습 포인트

1. **Agentic = 자율적 판단**
   - AI가 검색 결과를 평가하고 추가 검색 여부를 결정

2. **멀티 소스 통합**
   - 벡터 검색 (문서) + SQL 검색 (DB)을 필요에 따라 조합

3. **루프 제어**
   - 무한 루프 방지를 위한 max_iterations 설정

4. **Claude Agent SDK**
   - 로컬 Claude CLI를 Python에서 활용하는 방법

## ❓ 예시 질문

```
• "반품 정책이 어떻게 되나요?"
  → Vector 검색만 사용

• "가장 비싼 상품은?"
  → SQL 검색만 사용

• "VIP 고객이 가장 비싼 상품을 구매하면 반품 기간은?"
  → SQL + Vector 복합 검색, 재검색 가능
```

## 🔧 확장 아이디어

1. **더 많은 Retriever 추가**
   - API Retriever (외부 서비스 호출)
   - Web Search Retriever

2. **캐싱 추가**
   - 동일한 질문에 대한 결과 캐싱

3. **평가 정교화**
   - 더 세밀한 충분성 판단 로직

4. **멀티 에이전트**
   - 여러 전문 에이전트 협업
