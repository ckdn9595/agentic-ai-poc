"""
Agentic RAG Agent - 모든 컴포넌트를 조합하는 메인 에이전트

┌─────────────────────────────────────────────────────────────────┐
│                    🤖 Agent = 오케스트레이터                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Agent는 지휘자입니다:                                          │
│    - Planner에게 계획을 요청                                    │
│    - Retriever들에게 검색을 지시                                │
│    - Evaluator에게 결과 평가를 요청                             │
│    - 필요하면 재검색을 반복                                     │
│    - 최종 답변을 생성                                           │
│                                                                 │
│  이것이 "Agentic"의 의미:                                       │
│    단순 파이프라인이 아닌, 스스로 판단하고 행동하는 에이전트    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

전체 흐름:

  ┌──────────────┐
  │   질문 입력   │
  └──────┬───────┘
         ▼
  ┌──────────────┐
  │   Planner    │ ← 검색 전략 수립
  └──────┬───────┘
         ▼
  ┌──────────────┐
  │  Retrievers  │ ← 실제 검색 수행
  └──────┬───────┘
         ▼
  ┌──────────────┐     No     ┌──────────────┐
  │  Evaluator   │ ─────────▶ │  재검색 전략  │
  └──────┬───────┘            └──────┬───────┘
         │ Yes                       │
         ▼                           │
  ┌──────────────┐                   │
  │  답변 생성   │ ◀─────────────────┘
  └──────────────┘
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .claude_client import ClaudeClient
from .planner import QueryPlanner, SearchType, QueryPlan
from .evaluator import Evaluator, Evaluation, EvaluationResult
from .vector_store import VectorStore
from .retrievers import VectorRetriever, SQLRetriever
from .retrievers.vector_retriever import RetrievalResult


@dataclass
class AgentResponse:
    """
    Agent의 최종 응답

    Attributes:
        answer: 최종 답변
        sources: 사용된 소스들
        iterations: 총 검색 반복 횟수
        search_history: 검색 이력 (디버깅용)
    """
    answer: str
    sources: list[str] = field(default_factory=list)
    iterations: int = 0
    search_history: list[dict] = field(default_factory=list)


class AgenticRAG:
    """
    Agentic RAG 시스템의 메인 에이전트

    ┌─────────────────────────────────────────────────────────────┐
    │                    사용 방법                                │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  # 1. 에이전트 생성                                         │
    │  agent = AgenticRAG(                                        │
    │      docs_dir="data/docs",                                  │
    │      db_path="data/store.db"                                │
    │  )                                                          │
    │                                                             │
    │  # 2. 초기화 (문서 인덱싱)                                  │
    │  await agent.initialize()                                   │
    │                                                             │
    │  # 3. 질문하기                                              │
    │  response = await agent.ask("VIP 고객의 반품 기간은?")      │
    │  print(response.answer)                                     │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        docs_dir: str | Path,
        db_path: str | Path,
        cwd: str | Path | None = None,
        max_iterations: int = 3,
        verbose: bool = True
    ):
        """
        Args:
            docs_dir: 문서가 있는 디렉토리 경로
            db_path: SQLite 데이터베이스 파일 경로
            cwd: Claude CLI 작업 디렉토리 (None이면 프로젝트 루트)
            max_iterations: 최대 재검색 반복 횟수
            verbose: 상세 로그 출력 여부
        """
        self.docs_dir = Path(docs_dir)
        self.db_path = Path(db_path)
        self.max_iterations = max_iterations
        self.verbose = verbose

        # 컴포넌트 초기화
        self.claude = ClaudeClient(cwd=cwd)
        self.planner = QueryPlanner(self.claude)
        self.evaluator = Evaluator(self.claude)

        # Retriever들 (initialize에서 설정)
        self.vector_store: Optional[VectorStore] = None
        self.vector_retriever: Optional[VectorRetriever] = None
        self.sql_retriever: Optional[SQLRetriever] = None

        self._initialized = False

    def _log(self, message: str, level: str = "info"):
        """로그 출력 (verbose 모드일 때만)"""
        if self.verbose:
            icons = {
                "info": "ℹ️",
                "success": "✅",
                "warning": "⚠️",
                "error": "❌",
                "search": "🔍",
                "think": "🤔",
                "answer": "💬"
            }
            icon = icons.get(level, "•")
            print(f"{icon} {message}")

    async def initialize(self):
        """
        에이전트를 초기화합니다.

        - Vector Store 생성 및 문서 인덱싱
        - SQL Retriever 설정

        ┌─────────────────────────────────────────────────────────┐
        │  💡 왜 초기화가 별도인가?                               │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  문서 인덱싱은 시간이 걸립니다:                         │
        │    1. 문서 읽기                                         │
        │    2. 청크로 분할                                       │
        │    3. 각 청크를 벡터로 변환 (임베딩)                    │
        │    4. 벡터 DB에 저장                                    │
        │                                                         │
        │  생성자(__init__)에서 하면:                              │
        │    - 객체 생성이 느려짐                                 │
        │    - 비동기 처리 불가                                   │
        │                                                         │
        │  별도 초기화 메서드로 분리하면:                         │
        │    - 필요할 때만 초기화                                 │
        │    - 비동기로 처리 가능                                 │
        │    - 진행 상황 표시 가능                                │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        self._log("에이전트 초기화 시작...")

        # 1. Vector Store 초기화
        self._log("Vector Store 생성 중...")
        self.vector_store = VectorStore()

        # 2. 문서 인덱싱
        if self.docs_dir.exists():
            self._log(f"문서 인덱싱 중: {self.docs_dir}")
            results = self.vector_store.add_documents_from_directory(self.docs_dir)
            self._log(f"인덱싱 완료: {sum(results.values())}개 청크", "success")
        else:
            self._log(f"문서 디렉토리 없음: {self.docs_dir}", "warning")

        # 3. Retriever 설정
        self.vector_retriever = VectorRetriever(self.vector_store)

        if self.db_path.exists():
            self.sql_retriever = SQLRetriever(self.db_path)
            self._log("SQL Retriever 설정 완료", "success")
        else:
            self._log(f"DB 파일 없음: {self.db_path}", "warning")

        self._initialized = True
        self._log("에이전트 초기화 완료!", "success")

    async def ask(self, question: str) -> AgentResponse:
        """
        질문에 답변합니다.

        이것이 Agentic RAG의 핵심 메서드입니다!

        Args:
            question: 사용자 질문

        Returns:
            AgentResponse: 답변과 메타데이터

        ┌─────────────────────────────────────────────────────────┐
        │                    🔄 메인 루프                         │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  while True:                                            │
        │      1. 검색 계획 수립 (Planner)                        │
        │      2. 검색 실행 (Retrievers)                          │
        │      3. 결과 평가 (Evaluator)                           │
        │      4. 충분하면 → 답변 생성 후 종료                    │
        │         부족하면 → Evaluator의 제안으로 재검색          │
        │                                                         │
        │  이 루프가 "Agentic"의 핵심입니다!                      │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        if not self._initialized:
            await self.initialize()

        self._log(f"\n{'='*50}")
        self._log(f"질문: {question}", "think")
        self._log(f"{'='*50}")

        # 검색 결과 누적
        all_results: list[RetrievalResult] = []
        search_history: list[dict] = []
        iteration = 0

        # ========================================
        # 🔄 메인 Agentic 루프
        # ========================================
        while iteration < self.max_iterations:
            iteration += 1
            self._log(f"\n--- 반복 {iteration}/{self.max_iterations} ---")

            # ----------------------------------------
            # Step 1: 검색 계획 수립
            # ----------------------------------------
            self._log("검색 전략 수립 중...", "think")

            if iteration == 1:
                # 첫 번째 반복: Planner가 계획 수립
                plan = await self.planner.create_plan(question)
            else:
                # 재검색: Evaluator의 제안 사용
                plan = self._create_plan_from_suggestions(
                    question,
                    evaluation.suggested_queries  # type: ignore
                )

            self._log(f"계획: {plan.reasoning}")

            # ----------------------------------------
            # Step 2: 검색 실행
            # ----------------------------------------
            for search_plan in plan.search_plans:
                self._log(
                    f"검색 중: [{search_plan.search_type.value}] {search_plan.purpose}",
                    "search"
                )

                result = await self._execute_search(search_plan)
                all_results.append(result)

                # 검색 이력 기록
                search_history.append({
                    "iteration": iteration,
                    "type": search_plan.search_type.value,
                    "query": search_plan.query,
                    "purpose": search_plan.purpose,
                    "success": result.success,
                    "result_count": len(result.results)
                })

                if result.success:
                    self._log(f"  → {len(result.results)}개 결과 찾음", "success")
                else:
                    self._log(f"  → 실패: {result.error}", "error")

            # ----------------------------------------
            # Step 3: 결과 평가
            # ----------------------------------------
            self._log("결과 평가 중...", "think")
            evaluation = await self.evaluator.evaluate(question, all_results)

            self._log(f"평가: {evaluation.status.value} (신뢰도: {evaluation.confidence:.0%})")
            self._log(f"근거: {evaluation.reasoning}")

            # ----------------------------------------
            # Step 4: 계속할지 결정
            # ----------------------------------------
            if not self.evaluator.should_continue(evaluation, iteration, self.max_iterations):
                self._log("충분한 정보 수집 완료!", "success")
                break

            self._log(f"부족한 정보: {evaluation.missing_info}", "warning")
            self._log("추가 검색 진행...")

        # ========================================
        # 답변 생성
        # ========================================
        self._log("\n답변 생성 중...", "answer")
        answer = await self._generate_answer(question, all_results)

        # 소스 목록 추출
        sources = self._extract_sources(all_results)

        return AgentResponse(
            answer=answer,
            sources=sources,
            iterations=iteration,
            search_history=search_history
        )

    async def _execute_search(self, search_plan) -> RetrievalResult:
        """
        검색 계획을 실행합니다.

        Args:
            search_plan: 실행할 검색 계획

        Returns:
            RetrievalResult: 검색 결과
        """
        if search_plan.search_type == SearchType.VECTOR:
            if self.vector_retriever:
                return self.vector_retriever.retrieve(search_plan.query)
            else:
                return RetrievalResult(
                    source_type="vector",
                    query=search_plan.query,
                    results=[],
                    metadata={},
                    success=False,
                    error="Vector Retriever가 초기화되지 않음"
                )

        elif search_plan.search_type == SearchType.SQL:
            if self.sql_retriever:
                return self.sql_retriever.retrieve(search_plan.query)
            else:
                return RetrievalResult(
                    source_type="sql",
                    query=search_plan.query,
                    results=[],
                    metadata={},
                    success=False,
                    error="SQL Retriever가 초기화되지 않음"
                )

        else:
            return RetrievalResult(
                source_type="unknown",
                query=search_plan.query,
                results=[],
                metadata={},
                success=False,
                error=f"알 수 없는 검색 타입: {search_plan.search_type}"
            )

    def _create_plan_from_suggestions(
        self,
        question: str,
        suggestions: list[dict]
    ) -> QueryPlan:
        """
        Evaluator의 제안을 검색 계획으로 변환합니다.

        Args:
            question: 원본 질문
            suggestions: Evaluator가 제안한 추가 검색들

        Returns:
            QueryPlan: 변환된 검색 계획
        """
        from .planner import SearchPlan

        plan = QueryPlan(
            original_question=question,
            reasoning="Evaluator 제안에 따른 추가 검색"
        )

        for i, suggestion in enumerate(suggestions):
            search_type = SearchType.SQL if suggestion.get("type") == "sql" else SearchType.VECTOR
            plan.search_plans.append(SearchPlan(
                search_type=search_type,
                query=suggestion.get("query", question),
                purpose=suggestion.get("purpose", "추가 검색"),
                priority=i + 1
            ))

        return plan

    async def _generate_answer(
        self,
        question: str,
        results: list[RetrievalResult]
    ) -> str:
        """
        수집된 정보를 바탕으로 최종 답변을 생성합니다.

        Args:
            question: 원본 질문
            results: 모든 검색 결과

        Returns:
            최종 답변 문자열
        """
        # 컨텍스트 구성
        context_parts = []

        for i, result in enumerate(results, 1):
            if not result.success or not result.results:
                continue

            source_type = "문서" if result.source_type == "vector" else "데이터베이스"
            context_parts.append(f"[{source_type} 검색 결과 {i}]")

            for j, item in enumerate(result.results, 1):
                context_parts.append(f"{j}. {item}")

            context_parts.append("")  # 빈 줄

        context = "\n".join(context_parts)

        # Claude에게 답변 생성 요청
        prompt = f"""다음 정보를 바탕으로 사용자 질문에 답변해주세요.

사용자 질문: {question}

수집된 정보:
{context}

답변 지침:
1. 수집된 정보만을 바탕으로 답변하세요
2. 정보가 없는 부분은 "해당 정보를 찾을 수 없습니다"라고 명시하세요
3. 간결하고 명확하게 답변하세요
4. 관련 수치나 구체적인 내용이 있으면 포함하세요
"""

        response = await self.claude.ask(prompt)

        if response.success:
            return response.content
        else:
            return f"답변 생성 중 오류가 발생했습니다: {response.error}"

    def _extract_sources(self, results: list[RetrievalResult]) -> list[str]:
        """검색 결과에서 소스 목록을 추출합니다."""
        sources = set()

        for result in results:
            if result.success:
                if result.source_type == "vector":
                    # 메타데이터에서 소스 추출
                    for source in result.metadata.get("sources", []):
                        sources.add(f"📄 {source}")
                elif result.source_type == "sql":
                    sources.add("🗄️ 데이터베이스")

        return list(sources)


# ============================================================
# 🧪 테스트 코드
# ============================================================
if __name__ == "__main__":
    import asyncio

    async def test():
        print("=" * 60)
        print("🧪 Agentic RAG Agent 테스트")
        print("=" * 60)

        # 경로 설정
        project_root = Path(__file__).parent.parent.parent
        docs_dir = project_root / "data" / "docs"
        db_path = project_root / "data" / "store.db"

        # 에이전트 생성 및 초기화
        agent = AgenticRAG(
            docs_dir=docs_dir,
            db_path=db_path,
            max_iterations=3,
            verbose=True
        )

        await agent.initialize()

        # 테스트 질문들
        test_questions = [
            "반품 정책이 어떻게 되나요?",
            "가장 비싼 상품은 뭔가요?",
            "VIP 고객의 혜택과 가장 비싼 상품의 반품 기간을 알려주세요.",
        ]

        for q in test_questions:
            print("\n" + "=" * 60)
            response = await agent.ask(q)

            print("\n📝 최종 답변:")
            print(response.answer)
            print(f"\n📚 사용된 소스: {response.sources}")
            print(f"🔄 검색 반복 횟수: {response.iterations}")

    asyncio.run(test())
