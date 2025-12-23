"""
Vector Store - 문서를 벡터로 저장하고 검색하는 모듈

┌─────────────────────────────────────────────────────────────────┐
│                    🔍 Vector Search 이해하기                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  전통적인 검색 (키워드 기반):                                   │
│    "반품 정책" 검색 → "반품"과 "정책" 단어가 있는 문서 찾기     │
│    문제: "환불 규정"을 검색하면 "반품 정책"을 못 찾음           │
│                                                                 │
│  벡터 검색 (의미 기반):                                         │
│    문장 → 벡터(숫자 리스트)로 변환                              │
│    "반품 정책" → [0.2, 0.5, 0.1, ...]                           │
│    "환불 규정" → [0.21, 0.48, 0.12, ...]  ← 비슷한 벡터!        │
│                                                                 │
│    의미가 비슷한 문장은 벡터도 비슷함 → 유사도 계산 가능        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

이 모듈에서는 ChromaDB를 사용합니다:
- 로컬에서 실행 가능 (서버 불필요)
- 자동으로 임베딩(벡터 변환) 수행
- 간단한 API로 저장/검색 가능
"""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from dataclasses import dataclass


@dataclass
class SearchResult:
    """
    검색 결과를 담는 컨테이너

    Attributes:
        content: 검색된 문서 내용
        source: 문서 출처 (파일명 등)
        score: 유사도 점수 (0~1, 높을수록 유사)
    """
    content: str
    source: str
    score: float


class VectorStore:
    """
    문서를 벡터로 저장하고 검색하는 클래스

    ┌─────────────────────────────────────────────────────────────┐
    │                    동작 흐름                                │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  [문서 추가 시]                                             │
    │  문서 → 청크 분할 → 임베딩(벡터 변환) → ChromaDB 저장       │
    │                                                             │
    │  [검색 시]                                                  │
    │  쿼리 → 임베딩 → ChromaDB에서 유사 벡터 찾기 → 결과 반환   │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, persist_directory: str | Path | None = None):
        """
        Args:
            persist_directory: 벡터 DB를 저장할 디렉토리
                              None이면 메모리에만 저장 (재시작시 삭제)

        💡 persist_directory를 지정하면:
           - 프로그램 종료 후에도 데이터 유지
           - 다음 실행 시 기존 데이터 로드
        """
        if persist_directory:
            persist_path = Path(persist_directory)
            persist_path.mkdir(parents=True, exist_ok=True)

            # 영구 저장 클라이언트
            self.client = chromadb.PersistentClient(
                path=str(persist_path),
                settings=Settings(anonymized_telemetry=False)
            )
        else:
            # 메모리 전용 클라이언트
            self.client = chromadb.Client(
                settings=Settings(anonymized_telemetry=False)
            )

        # 컬렉션 생성 또는 가져오기
        # 컬렉션 = 문서들의 그룹 (관계형 DB의 테이블과 유사)
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"description": "Agentic RAG 문서 저장소"}
        )

    def add_document(
        self,
        content: str,
        source: str,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ) -> int:
        """
        문서를 청크로 분할하여 저장합니다.

        Args:
            content: 문서 전체 내용
            source: 문서 출처 (파일명 등)
            chunk_size: 청크 크기 (문자 수)
            chunk_overlap: 청크 간 겹침 (문자 수)

        Returns:
            저장된 청크 수

        ┌─────────────────────────────────────────────────────────┐
        │  📝 왜 청크로 분할하는가?                               │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  긴 문서 전체를 하나의 벡터로 만들면:                   │
        │    - 세부 정보가 희석됨                                 │
        │    - 관련 없는 부분도 함께 검색됨                       │
        │                                                         │
        │  청크로 분할하면:                                       │
        │    - 각 청크가 특정 주제에 집중                         │
        │    - 더 정확한 검색 가능                                │
        │                                                         │
        │  overlap(겹침)을 두는 이유:                             │
        │    - 문맥이 청크 경계에서 끊기는 것 방지                │
        │    - "환불은 3일 | 이내 가능합니다" → 분리 방지         │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        chunks = self._split_into_chunks(content, chunk_size, chunk_overlap)

        if not chunks:
            return 0

        # 각 청크에 고유 ID 생성
        ids = [f"{source}_chunk_{i}" for i in range(len(chunks))]

        # 메타데이터 (나중에 필터링에 사용 가능)
        metadatas = [
            {
                "source": source,
                "chunk_index": i,
                "total_chunks": len(chunks)
            }
            for i in range(len(chunks))
        ]

        # ChromaDB에 추가
        # ChromaDB가 자동으로 임베딩(벡터 변환)을 수행합니다
        self.collection.add(
            documents=chunks,
            ids=ids,
            metadatas=metadatas
        )

        return len(chunks)

    def _split_into_chunks(
        self,
        text: str,
        chunk_size: int,
        overlap: int
    ) -> list[str]:
        """
        텍스트를 청크로 분할합니다.

        Args:
            text: 분할할 텍스트
            chunk_size: 각 청크의 대략적 크기
            overlap: 청크 간 겹치는 문자 수

        Returns:
            청크 리스트

        예시:
            text = "ABCDEFGHIJ", chunk_size=4, overlap=1
            결과: ["ABCD", "DEFG", "GHIJ"]
                       ^겹침  ^겹침
        """
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            # 청크 끝 위치 계산
            end = start + chunk_size

            # 문장 중간에서 자르지 않도록 조정
            # 가능하면 마침표, 줄바꿈, 공백에서 자름
            if end < len(text):
                # 청크 끝에서 가장 가까운 구분점 찾기
                for sep in ['\n\n', '\n', '. ', ' ']:
                    sep_pos = text.rfind(sep, start + chunk_size // 2, end + 50)
                    if sep_pos != -1:
                        end = sep_pos + len(sep)
                        break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # 다음 청크 시작점 (overlap 적용)
            start = end - overlap

        return chunks

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0
    ) -> list[SearchResult]:
        """
        쿼리와 유사한 문서를 검색합니다.

        Args:
            query: 검색 쿼리
            top_k: 반환할 최대 결과 수
            min_score: 최소 유사도 점수 (0~1)

        Returns:
            SearchResult 리스트 (유사도 높은 순)

        ┌─────────────────────────────────────────────────────────┐
        │  🔍 검색 과정                                           │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  1. 쿼리를 벡터로 변환                                  │
        │     "반품 절차" → [0.3, 0.1, 0.8, ...]                  │
        │                                                         │
        │  2. 저장된 모든 벡터와 거리 계산                        │
        │     거리가 가까울수록 = 의미가 유사                     │
        │                                                         │
        │  3. 가장 가까운 top_k개 반환                            │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        # ChromaDB 쿼리 실행
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        # 결과 변환
        search_results = []

        if results and results["documents"] and results["documents"][0]:
            documents = results["documents"][0]
            metadatas = results["metadatas"][0] if results["metadatas"] else [{}] * len(documents)
            distances = results["distances"][0] if results["distances"] else [0] * len(documents)

            for doc, meta, dist in zip(documents, metadatas, distances):
                # ChromaDB는 거리(distance)를 반환
                # 거리가 작을수록 유사함 → 점수로 변환 (1 - 정규화된 거리)
                # L2 거리의 경우, 보통 0~4 범위이므로 정규화
                score = max(0, 1 - (dist / 4))

                if score >= min_score:
                    search_results.append(SearchResult(
                        content=doc,
                        source=meta.get("source", "unknown"),
                        score=score
                    ))

        return search_results

    def add_documents_from_directory(
        self,
        directory: str | Path,
        extensions: list[str] = [".md", ".txt"]
    ) -> dict[str, int]:
        """
        디렉토리의 모든 문서를 추가합니다.

        Args:
            directory: 문서가 있는 디렉토리 경로
            extensions: 처리할 파일 확장자 목록

        Returns:
            {파일명: 청크수} 딕셔너리
        """
        directory = Path(directory)
        results = {}

        for ext in extensions:
            for file_path in directory.glob(f"**/*{ext}"):
                content = file_path.read_text(encoding="utf-8")
                chunk_count = self.add_document(
                    content=content,
                    source=file_path.name
                )
                results[file_path.name] = chunk_count
                print(f"  ✅ {file_path.name}: {chunk_count}개 청크")

        return results

    def clear(self):
        """저장된 모든 문서를 삭제합니다."""
        # 기존 컬렉션 삭제 후 재생성
        self.client.delete_collection("documents")
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"description": "Agentic RAG 문서 저장소"}
        )

    @property
    def count(self) -> int:
        """저장된 문서(청크) 수를 반환합니다."""
        return self.collection.count()


# ============================================================
# 🧪 테스트 코드
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Vector Store 테스트")
    print("=" * 60)

    # 1. Vector Store 생성 (메모리 모드)
    store = VectorStore()
    print(f"\n[1] Vector Store 생성 완료")

    # 2. 샘플 문서 추가
    sample_docs = [
        ("반품은 14일 이내에 가능합니다. 상품이 훼손되지 않아야 합니다.", "반품정책.md"),
        ("배송은 보통 2-3일 소요됩니다. 도서산간 지역은 추가 비용이 발생합니다.", "배송정책.md"),
        ("VIP 회원은 무료 배송 혜택과 5% 추가 적립을 받습니다.", "멤버십.md"),
    ]

    print(f"\n[2] 문서 추가")
    for content, source in sample_docs:
        count = store.add_document(content, source)
        print(f"  - {source}: {count}개 청크")

    print(f"\n총 저장된 청크: {store.count}개")

    # 3. 검색 테스트
    test_queries = [
        "환불 기간이 얼마나 되나요?",  # "반품" 대신 "환불" 사용
        "배송비가 있나요?",
        "프리미엄 회원 혜택",
    ]

    print(f"\n[3] 검색 테스트")
    for query in test_queries:
        print(f"\n  쿼리: {query}")
        results = store.search(query, top_k=2)
        for i, r in enumerate(results, 1):
            print(f"    {i}. [{r.source}] (점수: {r.score:.2f})")
            print(f"       {r.content[:50]}...")
