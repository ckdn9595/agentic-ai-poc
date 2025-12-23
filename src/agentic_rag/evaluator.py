"""
Evaluator - 검색 결과의 충분성을 판단하는 모듈

┌─────────────────────────────────────────────────────────────────┐
│                    ⭐ Evaluator = Agentic RAG의 핵심            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  일반 RAG:                                                      │
│    검색 → 결과를 그대로 사용 → 답변                             │
│    문제: 검색 결과가 부족해도 그냥 답변함                       │
│                                                                 │
│  Agentic RAG (with Evaluator):                                  │
│    검색 → Evaluator가 평가 → 충분? → Yes: 답변                  │
│                              ↓                                  │
│                             No: 재검색 전략 수립                │
│                                                                 │
│  Evaluator가 하는 질문:                                         │
│    1. "이 정보로 질문에 답할 수 있는가?"                        │
│    2. "빠진 정보는 무엇인가?"                                   │
│    3. "어떤 추가 검색이 필요한가?"                              │
│                                                                 │
│  이것이 "Agentic"의 핵심입니다 - AI가 스스로 판단합니다.        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .claude_client import ClaudeClient
    from .retrievers.vector_retriever import RetrievalResult


class EvaluationResult(Enum):
    """
    평가 결과 상태

    SUFFICIENT: 충분함 - 답변 생성 가능
    INSUFFICIENT: 부족함 - 추가 검색 필요
    PARTIAL: 부분적 - 일부 정보만 있음
    """
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    PARTIAL = "partial"


@dataclass
class Evaluation:
    """
    평가 결과를 담는 컨테이너

    Attributes:
        status: 평가 결과 (SUFFICIENT, INSUFFICIENT, PARTIAL)
        confidence: 판단 신뢰도 (0~1)
        reasoning: 판단 근거 설명
        missing_info: 부족한 정보 목록
        suggested_queries: 추가 검색을 위한 제안 쿼리들
    """
    status: EvaluationResult
    confidence: float
    reasoning: str
    missing_info: list[str] = field(default_factory=list)
    suggested_queries: list[dict] = field(default_factory=list)


class Evaluator:
    """
    검색 결과의 충분성을 평가하는 클래스

    ┌─────────────────────────────────────────────────────────────┐
    │                    동작 흐름                                │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  입력:                                                      │
    │    - 원본 질문                                              │
    │    - 현재까지의 검색 결과들                                 │
    │                                                             │
    │  Claude에게 질문:                                           │
    │    "이 정보로 질문에 충분히 답할 수 있나요?"                │
    │                                                             │
    │  출력:                                                      │
    │    - 충분/부족 여부                                         │
    │    - 부족하다면 어떤 정보가 필요한지                        │
    │    - 추가 검색 쿼리 제안                                    │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, claude_client: "ClaudeClient"):
        """
        Args:
            claude_client: Claude API 클라이언트
        """
        self.claude = claude_client

    async def evaluate(
        self,
        question: str,
        retrieval_results: list["RetrievalResult"],
        max_retries: int = 3
    ) -> Evaluation:
        """
        검색 결과가 질문에 답하기에 충분한지 평가합니다.

        Args:
            question: 원본 사용자 질문
            retrieval_results: 지금까지의 검색 결과들
            max_retries: 최대 재시도 횟수 (이 값을 초과하면 강제로 충분하다고 판단)

        Returns:
            Evaluation: 평가 결과

        ┌─────────────────────────────────────────────────────────┐
        │  💡 max_retries의 중요성                                │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  무한 루프 방지!                                        │
        │                                                         │
        │  Evaluator가 계속 "부족하다"고 하면:                    │
        │    검색 → 평가(부족) → 재검색 → 평가(부족) → ...       │
        │                                                         │
        │  max_retries를 설정하면:                                │
        │    3번 시도 후에는 있는 정보로 답변 생성                │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        # 검색 결과가 전혀 없으면 즉시 부족 판정
        if not retrieval_results or all(not r.results for r in retrieval_results):
            return Evaluation(
                status=EvaluationResult.INSUFFICIENT,
                confidence=1.0,
                reasoning="검색 결과가 없습니다.",
                missing_info=["관련 정보를 찾을 수 없음"],
                suggested_queries=[{
                    "type": "vector",
                    "query": question,
                    "purpose": "기본 검색 재시도"
                }]
            )

        # 검색 결과를 텍스트로 변환
        context = self._format_context(retrieval_results)

        # Claude에게 평가 요청
        prompt = f"""당신은 정보 충분성을 평가하는 전문가입니다.

사용자 질문: "{question}"

현재 수집된 정보:
{context}

위 정보만으로 사용자 질문에 완전하고 정확하게 답할 수 있는지 평가해주세요.

다음 JSON 형식으로 응답해주세요:
{{
    "status": "sufficient" 또는 "insufficient" 또는 "partial",
    "confidence": 0.0~1.0 사이의 신뢰도,
    "reasoning": "판단 근거 설명",
    "missing_info": ["부족한 정보 1", "부족한 정보 2"],
    "suggested_queries": [
        {{
            "type": "sql" 또는 "vector",
            "query": "추가 검색 쿼리",
            "purpose": "검색 목적"
        }}
    ]
}}

판단 기준:
1. sufficient: 질문에 완전히 답할 수 있음
2. partial: 부분적으로 답할 수 있지만 일부 정보 부족
3. insufficient: 핵심 정보가 없어서 답하기 어려움

중요:
- missing_info와 suggested_queries는 status가 "sufficient"가 아닐 때만 채워주세요
- suggested_queries의 type이 "sql"이면 실제 SQL 쿼리를, "vector"면 검색 키워드를 적어주세요
"""

        response = await self.claude.ask_for_json(prompt)

        # 기본 평가 (파싱 실패시)
        evaluation = Evaluation(
            status=EvaluationResult.SUFFICIENT,
            confidence=0.5,
            reasoning="평가를 완료할 수 없어 기본값 사용"
        )

        if response and isinstance(response, dict):
            # 상태 파싱
            status_str = response.get("status", "sufficient").lower()
            if status_str == "insufficient":
                evaluation.status = EvaluationResult.INSUFFICIENT
            elif status_str == "partial":
                evaluation.status = EvaluationResult.PARTIAL
            else:
                evaluation.status = EvaluationResult.SUFFICIENT

            # 나머지 필드 파싱
            evaluation.confidence = float(response.get("confidence", 0.5))
            evaluation.reasoning = response.get("reasoning", "")
            evaluation.missing_info = response.get("missing_info", [])
            evaluation.suggested_queries = response.get("suggested_queries", [])

        return evaluation

    def _format_context(self, results: list["RetrievalResult"]) -> str:
        """
        검색 결과들을 평가용 텍스트로 변환합니다.

        Args:
            results: 검색 결과 리스트

        Returns:
            포맷팅된 컨텍스트 문자열
        """
        formatted = []

        for i, result in enumerate(results, 1):
            if not result.success:
                formatted.append(f"[검색 {i}] 실패: {result.error}")
                continue

            if not result.results:
                formatted.append(f"[검색 {i}] 결과 없음")
                continue

            source_type = "📄 문서" if result.source_type == "vector" else "🗄️ DB"
            formatted.append(f"[검색 {i}] {source_type}")

            for j, item in enumerate(result.results, 1):
                # 긴 결과는 잘라서 표시
                content = item[:500] + "..." if len(item) > 500 else item
                formatted.append(f"  {j}. {content}")

        return "\n".join(formatted)

    def should_continue(
        self,
        evaluation: Evaluation,
        current_iteration: int,
        max_iterations: int = 3
    ) -> bool:
        """
        추가 검색을 계속해야 하는지 판단합니다.

        Args:
            evaluation: 현재 평가 결과
            current_iteration: 현재 반복 횟수
            max_iterations: 최대 반복 횟수

        Returns:
            True면 추가 검색 필요, False면 답변 생성 진행

        ┌─────────────────────────────────────────────────────────┐
        │  🔄 루프 제어 로직                                      │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  계속 검색하는 경우:                                    │
        │    - 평가가 INSUFFICIENT이고                            │
        │    - 아직 max_iterations에 도달하지 않았고              │
        │    - 추가 검색 쿼리 제안이 있음                         │
        │                                                         │
        │  중단하는 경우:                                         │
        │    - 평가가 SUFFICIENT                                  │
        │    - max_iterations 도달                                │
        │    - 추가 검색 쿼리가 없음                              │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        # 충분하면 중단
        if evaluation.status == EvaluationResult.SUFFICIENT:
            return False

        # 최대 반복 횟수 도달하면 중단
        if current_iteration >= max_iterations:
            return False

        # 추가 검색 쿼리가 없으면 중단
        if not evaluation.suggested_queries:
            return False

        # 그 외에는 계속
        return True


# ============================================================
# 🧪 테스트용 예시
# ============================================================
"""
사용 예시:

```python
async def example():
    client = ClaudeClient()
    evaluator = Evaluator(client)

    # 검색 결과 (예시)
    results = [
        RetrievalResult(
            source_type="vector",
            query="반품 정책",
            results=["반품은 14일 이내에 가능합니다."],
            metadata={},
            success=True
        )
    ]

    # 평가
    evaluation = await evaluator.evaluate(
        question="VIP 고객의 반품 기간은 얼마인가요?",
        retrieval_results=results
    )

    print(f"상태: {evaluation.status}")
    print(f"근거: {evaluation.reasoning}")

    if evaluation.status != EvaluationResult.SUFFICIENT:
        print(f"부족한 정보: {evaluation.missing_info}")
        print(f"추가 검색 제안: {evaluation.suggested_queries}")
```
"""
