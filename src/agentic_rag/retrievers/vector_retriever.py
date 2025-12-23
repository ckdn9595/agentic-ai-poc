"""
Vector Retriever - 벡터 스토어에서 문서를 검색하는 모듈

┌─────────────────────────────────────────────────────────────────┐
│                    📄 Vector Retriever 역할                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  입력: 검색 쿼리 (자연어)                                       │
│  출력: 관련 문서 조각들                                         │
│                                                                 │
│  예시:                                                          │
│    쿼리: "환불 기간이 얼마나 되나요?"                           │
│    결과: "반품은 14일 이내에 가능합니다..."                     │
│                                                                 │
│  VectorStore를 래핑하여 검색 결과를 통일된 형식으로 반환        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..vector_store import VectorStore


@dataclass
class RetrievalResult:
    """
    검색 결과를 담는 통일된 컨테이너

    모든 Retriever가 동일한 형식으로 결과를 반환합니다.
    이렇게 하면 Agent가 다양한 소스의 결과를 쉽게 통합할 수 있습니다.

    Attributes:
        source_type: 검색 소스 유형 ("vector", "sql" 등)
        query: 사용된 검색 쿼리
        results: 검색 결과 목록 (문자열)
        metadata: 추가 정보 (점수, 출처 등)
        success: 검색 성공 여부
        error: 에러 메시지 (실패시)
    """
    source_type: str
    query: str
    results: list[str]
    metadata: dict
    success: bool = True
    error: str | None = None


class VectorRetriever:
    """
    벡터 스토어를 사용한 문서 검색기

    ┌─────────────────────────────────────────────────────────────┐
    │                    사용 예시                                │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  # 초기화                                                   │
    │  store = VectorStore()                                      │
    │  store.add_documents_from_directory("data/docs")            │
    │  retriever = VectorRetriever(store)                         │
    │                                                             │
    │  # 검색                                                     │
    │  result = retriever.retrieve("반품 정책이 뭐야?")           │
    │  for doc in result.results:                                 │
    │      print(doc)                                             │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, vector_store: "VectorStore"):
        """
        Args:
            vector_store: 문서가 저장된 VectorStore 인스턴스
        """
        self.store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.3
    ) -> RetrievalResult:
        """
        쿼리와 유사한 문서를 검색합니다.

        Args:
            query: 검색 쿼리 (자연어)
            top_k: 반환할 최대 결과 수
            min_score: 최소 유사도 점수 (0~1)

        Returns:
            RetrievalResult: 검색 결과

        ┌─────────────────────────────────────────────────────────┐
        │  💡 min_score 설정 가이드                               │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  0.0~0.3: 느슨한 매칭 (관련성 낮은 결과도 포함)         │
        │  0.3~0.5: 보통 (권장)                                   │
        │  0.5~0.7: 엄격한 매칭                                   │
        │  0.7~1.0: 매우 엄격 (거의 정확히 일치해야 함)           │
        │                                                         │
        │  Agentic RAG에서는 낮게 설정하고,                       │
        │  Evaluator가 결과의 관련성을 다시 판단합니다.           │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        try:
            # VectorStore에서 검색
            search_results = self.store.search(
                query=query,
                top_k=top_k,
                min_score=min_score
            )

            # 결과 변환
            results = []
            sources = []
            scores = []

            for sr in search_results:
                results.append(sr.content)
                sources.append(sr.source)
                scores.append(sr.score)

            return RetrievalResult(
                source_type="vector",
                query=query,
                results=results,
                metadata={
                    "sources": sources,
                    "scores": scores,
                    "count": len(results)
                },
                success=True
            )

        except Exception as e:
            return RetrievalResult(
                source_type="vector",
                query=query,
                results=[],
                metadata={},
                success=False,
                error=str(e)
            )

    def format_results(self, result: RetrievalResult) -> str:
        """
        검색 결과를 사람이 읽기 쉬운 형식으로 포맷팅합니다.

        이 형식은 Claude에게 컨텍스트로 전달할 때 사용됩니다.

        Args:
            result: 검색 결과

        Returns:
            포맷팅된 문자열
        """
        if not result.success:
            return f"[검색 실패] {result.error}"

        if not result.results:
            return "[검색 결과 없음]"

        formatted = []
        sources = result.metadata.get("sources", [])
        scores = result.metadata.get("scores", [])

        for i, doc in enumerate(result.results):
            source = sources[i] if i < len(sources) else "unknown"
            score = scores[i] if i < len(scores) else 0

            formatted.append(f"""
[문서 {i+1}] 출처: {source} (관련도: {score:.0%})
{doc}
""")

        return "\n".join(formatted)
