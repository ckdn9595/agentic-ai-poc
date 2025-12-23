"""
Query Planner - 질문을 분석하고 검색 전략을 수립하는 모듈

┌─────────────────────────────────────────────────────────────────┐
│                    🎯 Planner의 역할                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  일반 RAG:                                                      │
│    질문 → 바로 벡터 검색 → 결과                                 │
│                                                                 │
│  Agentic RAG (with Planner):                                    │
│    질문 → Planner가 분석 → 검색 전략 수립 → 필요한 검색 실행   │
│                                                                 │
│  예시:                                                          │
│    "가장 비싼 상품의 반품 정책은?"                              │
│                                                                 │
│    [Planner 분석 결과]                                          │
│    1. "가장 비싼 상품" → SQL 검색 필요 (products 테이블)        │
│    2. "반품 정책" → 문서 검색 필요 (정책 문서)                  │
│    3. 실행 순서: SQL 먼저 → 그 결과로 문서 검색                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .claude_client import ClaudeClient


class SearchType(Enum):
    """
    검색 유형 정의

    VECTOR: 의미 기반 문서 검색 (정책, 가이드 등)
    SQL: 구조화된 데이터 검색 (상품, 고객, 주문 등)
    """
    VECTOR = "vector"
    SQL = "sql"


@dataclass
class SearchPlan:
    """
    검색 계획을 담는 컨테이너

    Attributes:
        search_type: 검색 유형 (VECTOR 또는 SQL)
        query: 실제 검색에 사용할 쿼리
        purpose: 이 검색의 목적 (디버깅/로깅용)
        priority: 실행 우선순위 (낮을수록 먼저 실행)
    """
    search_type: SearchType
    query: str
    purpose: str
    priority: int = 0


@dataclass
class QueryPlan:
    """
    전체 쿼리 계획

    Attributes:
        original_question: 원본 질문
        search_plans: 실행할 검색 계획들
        reasoning: Planner의 판단 근거
    """
    original_question: str
    search_plans: list[SearchPlan] = field(default_factory=list)
    reasoning: str = ""


class QueryPlanner:
    """
    질문을 분석하고 검색 전략을 수립하는 Planner

    ┌─────────────────────────────────────────────────────────────┐
    │                    동작 과정                                │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  1. 질문 수신: "VIP 고객 중 가장 많이 주문한 사람은?"       │
    │                                                             │
    │  2. Claude에게 분석 요청                                    │
    │     - 어떤 정보가 필요한가?                                 │
    │     - 어떤 검색이 필요한가?                                 │
    │     - 순서는 어떻게 되어야 하는가?                          │
    │                                                             │
    │  3. 검색 계획 생성                                          │
    │     [SQL] "VIP 고객 조회" (priority: 1)                     │
    │     [SQL] "해당 고객의 주문 수 조회" (priority: 2)          │
    │                                                             │
    │  4. QueryPlan 반환                                          │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, claude_client: "ClaudeClient"):
        """
        Args:
            claude_client: Claude API 클라이언트
        """
        self.claude = claude_client

        # 데이터베이스 스키마 정보 (Claude에게 제공)
        self.db_schema = """
[데이터베이스 스키마]

1. products (상품)
   - id: INTEGER (기본키)
   - name: TEXT (상품명)
   - category: TEXT (카테고리: 전자기기, 악세서리, 식품, 건강, 스포츠)
   - price: INTEGER (가격, 원)
   - stock: INTEGER (재고 수량)
   - is_premium: BOOLEAN (프리미엄 상품 여부)

2. customers (고객)
   - id: INTEGER (기본키)
   - name: TEXT (고객명)
   - email: TEXT (이메일)
   - membership: TEXT (등급: bronze, silver, gold, vip)
   - points: INTEGER (보유 포인트)

3. orders (주문)
   - id: INTEGER (기본키)
   - customer_id: INTEGER (고객 ID, 외래키)
   - product_id: INTEGER (상품 ID, 외래키)
   - quantity: INTEGER (주문 수량)
   - total_price: INTEGER (총 금액)
   - status: TEXT (상태: pending, processing, shipped, delivered, cancelled, returned)
   - order_date: TIMESTAMP (주문일)
"""

        # 문서 정보 (Claude에게 제공)
        self.doc_info = """
[문서 저장소]

다음과 같은 정책/가이드 문서가 있습니다:
- 반품 정책 (반품 기간, 조건, 환불 처리)
- 배송 정책 (배송 방법, 비용, 기간)
- 멤버십 프로그램 (등급, 혜택, 포인트)
"""

    async def create_plan(self, question: str) -> QueryPlan:
        """
        질문을 분석하고 검색 계획을 수립합니다.

        Args:
            question: 사용자 질문

        Returns:
            QueryPlan: 검색 계획

        💡 핵심 포인트:
           Planner는 직접 검색하지 않습니다.
           어떤 검색을 해야 하는지 '계획'만 세웁니다.
           실제 검색은 Retriever들이 수행합니다.
        """
        # Claude에게 질문 분석 요청
        prompt = f"""당신은 질문을 분석하고 검색 전략을 수립하는 전문가입니다.

{self.db_schema}

{self.doc_info}

사용자 질문: "{question}"

이 질문에 답하기 위해 어떤 검색이 필요한지 분석해주세요.

다음 JSON 형식으로 응답해주세요:
{{
    "reasoning": "분석 과정을 간단히 설명",
    "searches": [
        {{
            "type": "sql" 또는 "vector",
            "query": "실제 검색 쿼리 또는 SQL문",
            "purpose": "이 검색의 목적",
            "priority": 1부터 시작하는 실행 순서
        }}
    ]
}}

중요:
1. SQL 검색이 필요하면 실제 SQLite 쿼리를 작성해주세요
2. 문서 검색이 필요하면 검색할 핵심 키워드/문장을 적어주세요
3. 여러 검색이 필요하면 모두 포함해주세요
4. priority는 실행 순서입니다 (1이 먼저)
"""

        # Claude 응답 받기
        response = await self.claude.ask_for_json(prompt)

        # 기본 계획 (파싱 실패시 사용)
        plan = QueryPlan(
            original_question=question,
            reasoning="기본 검색 전략 사용"
        )

        if response and isinstance(response, dict):
            plan.reasoning = response.get("reasoning", "")

            searches = response.get("searches", [])
            for s in searches:
                search_type = SearchType.SQL if s.get("type") == "sql" else SearchType.VECTOR
                plan.search_plans.append(SearchPlan(
                    search_type=search_type,
                    query=s.get("query", question),
                    purpose=s.get("purpose", ""),
                    priority=s.get("priority", 99)
                ))

        # 검색 계획이 없으면 기본으로 벡터 검색 추가
        if not plan.search_plans:
            plan.search_plans.append(SearchPlan(
                search_type=SearchType.VECTOR,
                query=question,
                purpose="기본 문서 검색",
                priority=1
            ))

        # priority 순으로 정렬
        plan.search_plans.sort(key=lambda x: x.priority)

        return plan


# ============================================================
# 🧪 테스트 코드
# ============================================================
if __name__ == "__main__":
    import asyncio
    from .claude_client import ClaudeClient

    async def test():
        print("=" * 60)
        print("🧪 Query Planner 테스트")
        print("=" * 60)

        client = ClaudeClient()
        planner = QueryPlanner(client)

        test_questions = [
            "반품 정책이 뭐야?",
            "가장 비싼 상품은?",
            "VIP 고객 중 가장 많이 주문한 사람과 그 사람의 혜택은?",
        ]

        for q in test_questions:
            print(f"\n질문: {q}")
            print("-" * 40)

            plan = await planner.create_plan(q)

            print(f"분석: {plan.reasoning}")
            print(f"검색 계획:")
            for sp in plan.search_plans:
                print(f"  [{sp.priority}] {sp.search_type.value}: {sp.purpose}")
                print(f"      쿼리: {sp.query[:100]}...")

    asyncio.run(test())
