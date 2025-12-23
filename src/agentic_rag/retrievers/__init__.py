"""
Retrievers - 다양한 소스에서 정보를 검색하는 모듈들

┌─────────────────────────────────────────────────────────────────┐
│                    📚 Retriever란?                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Retriever = 정보를 "가져오는" 역할                             │
│                                                                 │
│  다양한 소스에서 정보를 검색:                                   │
│    - VectorRetriever: 문서에서 유사한 내용 검색                 │
│    - SQLRetriever: 데이터베이스에서 구조화된 데이터 검색        │
│    - (확장 가능: API, 웹 등)                                    │
│                                                                 │
│  Planner가 만든 계획을 실제로 실행하는 역할                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
"""

from .vector_retriever import VectorRetriever
from .sql_retriever import SQLRetriever

__all__ = ["VectorRetriever", "SQLRetriever"]
