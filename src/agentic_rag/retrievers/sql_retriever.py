"""
SQL Retriever - 데이터베이스에서 구조화된 데이터를 검색하는 모듈

┌─────────────────────────────────────────────────────────────────┐
│                    🗄️ SQL Retriever 역할                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  입력: SQL 쿼리 (Planner가 생성)                                │
│  출력: 쿼리 결과 (테이블 형식)                                  │
│                                                                 │
│  예시:                                                          │
│    쿼리: "SELECT name, price FROM products ORDER BY price DESC" │
│    결과:                                                        │
│      | name          | price     |                              │
│      | 맥북 프로     | 3,500,000 |                              │
│      | 아이폰 15 Pro | 1,550,000 |                              │
│                                                                 │
│  Vector Retriever와 달리 정확한 데이터를 반환합니다.            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
"""

import sqlite3
from pathlib import Path
from dataclasses import dataclass

from .vector_retriever import RetrievalResult


class SQLRetriever:
    """
    SQLite 데이터베이스 검색기

    ┌─────────────────────────────────────────────────────────────┐
    │                    보안 고려사항                            │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  ⚠️ 이 클래스는 학습/PoC 목적입니다.                        │
    │                                                             │
    │  프로덕션에서는:                                            │
    │  1. SQL 인젝션 방지를 위한 쿼리 검증 필요                   │
    │  2. 읽기 전용 연결 사용 권장                                │
    │  3. 허용된 테이블/컬럼만 접근 가능하도록 제한               │
    │  4. 쿼리 실행 시간 제한 설정                                │
    │                                                             │
    │  여기서는 학습 편의를 위해 간소화했습니다.                  │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    """

    # 허용된 SQL 명령어 (SELECT만)
    ALLOWED_COMMANDS = ["SELECT"]

    # 금지된 키워드 (데이터 변경 방지)
    FORBIDDEN_KEYWORDS = ["DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE"]

    def __init__(self, db_path: str | Path):
        """
        Args:
            db_path: SQLite 데이터베이스 파일 경로
        """
        self.db_path = Path(db_path)

        if not self.db_path.exists():
            raise FileNotFoundError(f"데이터베이스 파일이 없습니다: {self.db_path}")

    def _validate_query(self, query: str) -> tuple[bool, str]:
        """
        SQL 쿼리의 안전성을 검증합니다.

        Args:
            query: 검증할 SQL 쿼리

        Returns:
            (유효여부, 에러메시지) 튜플

        ┌─────────────────────────────────────────────────────────┐
        │  🛡️ 간단한 보안 검증                                    │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  1. SELECT 문만 허용                                    │
        │  2. 위험한 키워드 차단                                  │
        │                                                         │
        │  ⚠️ 실제 프로덕션에서는 더 정교한 검증이 필요합니다.    │
        │     - SQL 파서 사용                                     │
        │     - 허용 테이블 화이트리스트                          │
        │     - 파라미터 바인딩                                   │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        # 공백 정리 및 대문자 변환 (비교용)
        normalized = " ".join(query.upper().split())

        # SELECT로 시작하는지 확인
        if not normalized.startswith("SELECT"):
            return False, "SELECT 문만 허용됩니다"

        # 금지 키워드 확인
        for keyword in self.FORBIDDEN_KEYWORDS:
            if keyword in normalized:
                return False, f"금지된 키워드가 포함되어 있습니다: {keyword}"

        return True, ""

    def retrieve(self, query: str) -> RetrievalResult:
        """
        SQL 쿼리를 실행하고 결과를 반환합니다.

        Args:
            query: 실행할 SQL 쿼리

        Returns:
            RetrievalResult: 검색 결과

        ┌─────────────────────────────────────────────────────────┐
        │  📊 결과 형식                                           │
        ├─────────────────────────────────────────────────────────┤
        │                                                         │
        │  results 리스트에는 각 행이 문자열로 포맷팅됩니다:      │
        │                                                         │
        │  "name: 맥북 프로, price: 3500000, category: 전자기기"  │
        │                                                         │
        │  metadata에는 컬럼명과 행 수가 포함됩니다.              │
        │                                                         │
        └─────────────────────────────────────────────────────────┘
        """
        # 1. 쿼리 검증
        is_valid, error_msg = self._validate_query(query)
        if not is_valid:
            return RetrievalResult(
                source_type="sql",
                query=query,
                results=[],
                metadata={},
                success=False,
                error=error_msg
            )

        # 2. 데이터베이스 연결 및 쿼리 실행
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row  # 컬럼명으로 접근 가능하게 설정
            cursor = conn.cursor()

            cursor.execute(query)
            rows = cursor.fetchall()

            # 컬럼명 추출
            columns = [description[0] for description in cursor.description] if cursor.description else []

            # 결과를 읽기 쉬운 형식으로 변환
            results = []
            for row in rows:
                # "컬럼1: 값1, 컬럼2: 값2, ..." 형식으로 변환
                row_str = ", ".join([
                    f"{col}: {row[col]}"
                    for col in columns
                ])
                results.append(row_str)

            conn.close()

            return RetrievalResult(
                source_type="sql",
                query=query,
                results=results,
                metadata={
                    "columns": columns,
                    "row_count": len(results)
                },
                success=True
            )

        except sqlite3.Error as e:
            return RetrievalResult(
                source_type="sql",
                query=query,
                results=[],
                metadata={},
                success=False,
                error=f"SQL 실행 오류: {str(e)}"
            )

        except Exception as e:
            return RetrievalResult(
                source_type="sql",
                query=query,
                results=[],
                metadata={},
                success=False,
                error=f"예상치 못한 오류: {str(e)}"
            )

    def format_results(self, result: RetrievalResult) -> str:
        """
        SQL 결과를 테이블 형식으로 포맷팅합니다.

        Args:
            result: 검색 결과

        Returns:
            포맷팅된 문자열 (마크다운 테이블 형식)
        """
        if not result.success:
            return f"[SQL 오류] {result.error}"

        if not result.results:
            return "[검색 결과 없음]"

        # 마크다운 테이블 형식으로 포맷팅
        columns = result.metadata.get("columns", [])

        if columns:
            # 헤더
            header = "| " + " | ".join(columns) + " |"
            separator = "| " + " | ".join(["---"] * len(columns)) + " |"

            # 데이터 행
            rows = []
            for row_str in result.results:
                # "col: val, col: val" 형식에서 값만 추출
                values = []
                for pair in row_str.split(", "):
                    if ": " in pair:
                        _, val = pair.split(": ", 1)
                        values.append(str(val))
                    else:
                        values.append(pair)
                rows.append("| " + " | ".join(values) + " |")

            return f"""
[SQL 쿼리 결과] ({result.metadata.get('row_count', 0)}행)

{header}
{separator}
{chr(10).join(rows)}
"""
        else:
            # 컬럼 정보 없으면 단순 리스트로 표시
            return f"""
[SQL 쿼리 결과] ({len(result.results)}행)

{chr(10).join('- ' + r for r in result.results)}
"""

    def get_schema_info(self) -> str:
        """
        데이터베이스 스키마 정보를 반환합니다.

        디버깅이나 Planner에게 정보 제공용

        Returns:
            스키마 정보 문자열
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # 테이블 목록 조회
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]

            schema_info = ["[데이터베이스 스키마]"]

            for table in tables:
                cursor.execute(f"PRAGMA table_info({table})")
                columns = cursor.fetchall()

                schema_info.append(f"\n📋 {table}:")
                for col in columns:
                    # col: (cid, name, type, notnull, default, pk)
                    col_name = col[1]
                    col_type = col[2]
                    is_pk = "🔑" if col[5] else ""
                    schema_info.append(f"   - {col_name}: {col_type} {is_pk}")

            conn.close()
            return "\n".join(schema_info)

        except Exception as e:
            return f"스키마 조회 실패: {e}"


# ============================================================
# 🧪 테스트 코드
# ============================================================
if __name__ == "__main__":
    from pathlib import Path

    print("=" * 60)
    print("🧪 SQL Retriever 테스트")
    print("=" * 60)

    # 데이터베이스 경로
    db_path = Path(__file__).parent.parent.parent.parent / "data" / "store.db"

    if not db_path.exists():
        print(f"⚠️  데이터베이스가 없습니다. 먼저 setup_database.py를 실행하세요.")
        print(f"   경로: {db_path}")
        exit(1)

    retriever = SQLRetriever(db_path)

    # 스키마 정보 출력
    print("\n" + retriever.get_schema_info())

    # 테스트 쿼리들
    test_queries = [
        # 정상 쿼리
        "SELECT name, price FROM products ORDER BY price DESC LIMIT 3",
        "SELECT name, membership, points FROM customers WHERE membership = 'vip'",
        "SELECT status, COUNT(*) as count FROM orders GROUP BY status",

        # 차단되어야 하는 쿼리
        "DROP TABLE products",
        "DELETE FROM customers WHERE id = 1",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"쿼리: {query[:50]}...")

        result = retriever.retrieve(query)

        if result.success:
            print(retriever.format_results(result))
        else:
            print(f"❌ 실패: {result.error}")
