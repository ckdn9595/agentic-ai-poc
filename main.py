#!/usr/bin/env python3
# ChromaDB의 tokenizers가 fork된 프로세스에서 deadlock 방지
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

"""
Agentic RAG - 메인 실행 파일

┌─────────────────────────────────────────────────────────────────┐
│                    🚀 실행 방법                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. 의존성 설치:                                                │
│     cd agentic-rag                                              │
│     uv sync                                                     │
│                                                                 │
│  2. 데이터베이스 설정:                                          │
│     uv run python data/setup_database.py                        │
│                                                                 │
│  3. 실행:                                                       │
│     uv run python main.py                                       │
│                                                                 │
│  4. 대화형 모드에서 질문하기!                                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
"""

import anyio
import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

from agentic_rag import AgenticRAG


def print_banner():
    """시작 배너 출력"""
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║               🤖 Agentic RAG - 학습용 프로젝트                    ║
║                                                                   ║
║    스스로 판단하고 재검색하는 지능형 RAG 시스템                   ║
║                                                                   ║
║    • Planner: 질문 분석 및 검색 전략 수립                        ║
║    • Retrievers: 문서/DB에서 정보 검색                           ║
║    • Evaluator: 검색 결과 충분성 판단                            ║
║    • Agent: 모든 컴포넌트 조율                                   ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
""")


def print_help():
    """도움말 출력"""
    print("""
┌─────────────────────────────────────────────────────────────────┐
│                        📖 사용법                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  질문 예시:                                                     │
│    • "반품 정책이 어떻게 되나요?"                               │
│    • "가장 비싼 상품은 뭔가요?"                                 │
│    • "VIP 고객의 혜택은 뭐가 있나요?"                           │
│    • "프리미엄 상품의 반품 기간은 며칠인가요?"                  │
│    • "골드 등급 조건과 배송 혜택을 알려주세요"                  │
│                                                                 │
│  명령어:                                                        │
│    help    - 이 도움말 표시                                     │
│    debug   - 상세 로그 켜기/끄기                                │
│    clear   - 화면 지우기                                        │
│    quit    - 종료                                               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
""")


async def interactive_mode(agent: AgenticRAG):
    """
    대화형 모드 실행

    사용자가 질문을 입력하면 Agent가 답변합니다.
    'quit' 또는 'exit'으로 종료합니다.
    """
    print_help()
    print("\n질문을 입력하세요 (종료: quit)\n")

    while True:
        try:
            # 사용자 입력 받기
            user_input = input("❓ 질문: ").strip()

            # 빈 입력 무시
            if not user_input:
                continue

            # 명령어 처리
            if user_input.lower() in ["quit", "exit", "q"]:
                print("\n👋 종료합니다. 감사합니다!")
                break

            elif user_input.lower() == "help":
                print(user_input)
                print_help()
                continue

            elif user_input.lower() == "debug":
                agent.verbose = not agent.verbose
                status = "켜짐" if agent.verbose else "꺼짐"
                print(f"🔧 상세 로그: {status}")
                continue

            elif user_input.lower() == "clear":
                print("\033[2J\033[H")  # 화면 지우기
                print_banner()
                continue

            # 질문 처리
            print()  # 빈 줄
            response = await agent.ask(user_input)

            # 답변 출력
            print("\n" + "─" * 60)
            print("💬 답변:")
            print("─" * 60)
            print(response.answer)
            print("─" * 60)

            # 메타 정보
            if response.sources:
                print(f"📚 출처: {', '.join(response.sources)}")
            print(f"🔄 검색 횟수: {response.iterations}회")
            print()

        except KeyboardInterrupt:
            print("\n\n👋 종료합니다. 감사합니다!")
            break

        except Exception as e:
            print(f"\n❌ 오류 발생: {e}")
            print("다시 시도해주세요.\n")


async def demo_mode(agent: AgenticRAG):
    """
    데모 모드 - 미리 정의된 질문들로 시스템 동작 확인

    Agentic RAG의 동작을 이해하기 위한 예시 질문들을 실행합니다.
    """
    demo_questions = [
        {
            "question": "반품 정책이 어떻게 되나요?",
            "description": "문서 검색 (단일 소스)"
        },
        {
            "question": "가장 비싼 상품은 뭔가요?",
            "description": "SQL 검색 (단일 소스)"
        },
        {
            "question": "VIP 고객이 가장 비싼 상품을 구매하면 반품 기간은 얼마나 되나요?",
            "description": "복합 검색 (SQL + 문서, 재검색 가능)"
        },
    ]

    print("\n" + "=" * 60)
    print("🎬 데모 모드 - Agentic RAG 동작 확인")
    print("=" * 60)

    for i, demo in enumerate(demo_questions, 1):
        print(f"\n\n{'='*60}")
        print(f"📌 데모 {i}: {demo['description']}")
        print(f"❓ 질문: {demo['question']}")
        print("=" * 60)

        response = await agent.ask(demo["question"])

        print("\n💬 답변:")
        print("-" * 40)
        print(response.answer)
        print("-" * 40)
        print(f"📚 출처: {response.sources}")
        print(f"🔄 검색 횟수: {response.iterations}회")

        # 검색 이력 출력
        if agent.verbose:
            print("\n📋 검색 이력:")
            for hist in response.search_history:
                status = "✅" if hist["success"] else "❌"
                print(f"  {status} [{hist['type']}] {hist['purpose']} → {hist['result_count']}개 결과")

        input("\n[Enter를 눌러 다음으로...]")


async def main():
    """메인 함수"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Agentic RAG - 스스로 판단하고 재검색하는 RAG 시스템"
    )
    parser.add_argument(
        "--mode",
        choices=["interactive", "demo"],
        default="interactive",
        help="실행 모드 (기본: interactive)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="상세 로그 출력"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="최대 재검색 횟수 (기본: 3)"
    )

    args = parser.parse_args()

    print(args.mode)
    # 배너 출력
    print_banner()

    # 경로 설정
    docs_dir = project_root / "data" / "docs"
    db_path = project_root / "data" / "store.db"

    # 데이터베이스 확인
    if not db_path.exists():
        print("⚠️  데이터베이스가 없습니다.")
        print("   다음 명령어로 생성하세요:")
        print(f"   python {project_root}/data/setup_database.py")
        print()

        response = input("데이터베이스를 지금 생성할까요? (y/n): ")
        if response.lower() == 'y':
            # setup_database 실행
            import subprocess
            subprocess.run([sys.executable, str(project_root / "data" / "setup_database.py")])
        else:
            print("데이터베이스 없이는 SQL 검색을 사용할 수 없습니다.")
            print("문서 검색만으로 진행합니다.\n")

    # Agent 생성
    print("🔧 에이전트 초기화 중...")
    agent = AgenticRAG(
        docs_dir=docs_dir,
        db_path=db_path,
        max_iterations=args.max_iterations,
        verbose=args.verbose
    )

    # 초기화
    await agent.initialize()

    # 모드에 따라 실행
    if args.mode == "demo":
        await demo_mode(agent)
    else:
        await interactive_mode(agent)


if __name__ == "__main__":
    anyio.run(main)
