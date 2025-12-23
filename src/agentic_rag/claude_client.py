"""
Claude Agent SDK 클라이언트 래퍼

┌─────────────────────────────────────────────────────────────────┐
│                    💡 왜 Claude Agent SDK인가?                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  일반적인 방법:                                                 │
│    anthropic.Anthropic() → API 키 필요 → 비용 발생              │
│                                                                 │
│  Claude Agent SDK:                                              │
│    claude-agent-sdk → 로컬 Claude CLI 사용 → 기존 구독 활용     │
│                                                                 │
│  즉, 이미 Claude Pro/Team 구독이 있다면 추가 비용 없이          │
│  Python에서 Claude를 사용할 수 있습니다.                        │
│                                                                 │
│  Note: 구 claude-code-sdk에서 claude-agent-sdk로 변경됨         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
"""

import anyio
from pathlib import Path
from dataclasses import dataclass

# Claude Agent SDK imports
from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, TextBlock


@dataclass
class ClaudeResponse:
    """Claude 응답을 담는 간단한 컨테이너"""
    content: str
    success: bool
    error: str | None = None


class ClaudeClient:
    """
    Claude Agent SDK를 감싸는 래퍼 클래스

    이 클래스가 하는 일:
    1. Claude CLI 세션의 작업 디렉토리 관리
    2. 프롬프트 전송 및 응답 수신
    3. 에러 처리 및 재시도 로직

    사용 예시:
    ```python
    client = ClaudeClient()
    response = await client.ask("이 코드를 분석해줘: def hello(): ...")
    print(response.content)
    ```
    """

    def __init__(self, cwd: str | Path | None = None):
        """
        Args:
            cwd: Claude CLI 세션의 작업 디렉토리
                 - None이면 현재 프로젝트 루트 사용
                 - 특정 경로를 지정하면 해당 경로에서 Claude가 작업

        왜 cwd가 중요한가?
        → Claude Code는 파일 시스템에 접근할 수 있음
        → cwd를 지정하면 해당 디렉토리의 파일들을 읽고 쓸 수 있음
        """
        if cwd is None:
            # 기본값: 이 프로젝트의 루트 디렉토리
            self.cwd = Path(__file__).parent.parent.parent
        else:
            self.cwd = Path(cwd)

    async def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_turns: int = 1
    ) -> ClaudeResponse:
        """
        Claude에게 질문하고 응답을 받습니다.

        Args:
            prompt: 사용자 질문/프롬프트
            system_prompt: 시스템 프롬프트 (Claude의 역할 정의)
            max_turns: 최대 대화 턴 수 (기본 1 = 단일 응답)

        Returns:
            ClaudeResponse: 응답 내용과 성공 여부

        ┌─────────────────────────────────────────────────────────┐
        │  📝 max_turns 이해하기                                  │
        ├─────────────────────────────────────────────────────────┤
        │  max_turns=1: 질문 → 답변 (1회)                        │
        │  max_turns=3: 질문 → 답변 → 도구사용 → 답변 ... (3회)  │
        │                                                         │
        │  Agentic RAG에서는 대부분 1로 충분합니다.              │
        │  복잡한 추론이 필요하면 높일 수 있습니다.              │
        └─────────────────────────────────────────────────────────┘
        """
        try:
            # Claude Agent SDK 옵션 설정
            options = ClaudeAgentOptions(
                max_turns=max_turns,
                cwd=str(self.cwd),
                system_prompt=system_prompt,  # 직접 지원됨!
            )

            # Claude에게 질문
            # query()는 AsyncIterator를 반환
            response_parts = []
            async for message in query(prompt=prompt, options=options):
                # AssistantMessage에서 텍스트 추출
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            response_parts.append(block.text)

            content = "\n".join(response_parts) if response_parts else ""

            return ClaudeResponse(
                content=content.strip(),
                success=True
            )

        except Exception as e:
            return ClaudeResponse(
                content="",
                success=False,
                error=str(e)
            )

    async def ask_for_json(
        self,
        prompt: str,
        system_prompt: str | None = None
    ) -> dict | list | None:
        """
        JSON 응답을 요청하고 파싱합니다.

        Args:
            prompt: JSON 응답을 요청하는 프롬프트
            system_prompt: 시스템 프롬프트

        Returns:
            파싱된 JSON (dict 또는 list), 실패시 None

        사용 예시:
        ```python
        result = await client.ask_for_json(
            "다음 문장에서 엔티티를 추출해서 JSON으로 반환해줘: ..."
        )
        # result = {"entities": ["삼성전자", "애플"]}
        ```

        💡 팁: JSON 응답을 확실히 받으려면 프롬프트에 명시하세요:
           "반드시 JSON 형식으로만 응답해주세요. 설명 없이 JSON만."
        """
        import json

        # JSON 응답을 강제하는 시스템 프롬프트 추가
        json_system = """당신은 JSON 응답 전문가입니다.
반드시 유효한 JSON 형식으로만 응답하세요.
추가 설명이나 마크다운 코드 블록 없이 순수 JSON만 반환하세요."""

        if system_prompt:
            json_system = f"{json_system}\n\n{system_prompt}"

        response = await self.ask(prompt, system_prompt=json_system)

        if not response.success:
            return None

        try:
            # JSON 파싱 시도
            content = response.content

            # 마크다운 코드 블록 제거 (```json ... ```)
            if "```" in content:
                import re
                json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', content)
                if json_match:
                    content = json_match.group(1)

            return json.loads(content)

        except json.JSONDecodeError:
            # JSON 파싱 실패 - 응답에서 JSON 부분만 추출 시도
            try:
                # { 또는 [ 로 시작하는 부분 찾기
                start_idx = min(
                    (content.find('{') if '{' in content else float('inf')),
                    (content.find('[') if '[' in content else float('inf'))
                )
                if start_idx != float('inf'):
                    # 매칭되는 닫는 괄호 찾기
                    if content[int(start_idx)] == '{':
                        end_char = '}'
                    else:
                        end_char = ']'

                    # 간단한 방법: 마지막 닫는 괄호까지 추출
                    end_idx = content.rfind(end_char) + 1
                    if end_idx > start_idx:
                        return json.loads(content[int(start_idx):end_idx])
            except:
                pass

            return None


# ============================================================
# 🧪 테스트 코드 - 직접 실행해서 동작 확인
# ============================================================
if __name__ == "__main__":
    async def test():
        """Claude 클라이언트 동작 테스트"""
        client = ClaudeClient()

        print("=" * 50)
        print("🧪 Claude Client 테스트")
        print("=" * 50)

        # 테스트 1: 간단한 질문
        print("\n[테스트 1] 간단한 질문")
        response = await client.ask("1 + 1은 뭐야? 숫자만 답해줘.")
        print(f"응답: {response.content}")
        print(f"성공: {response.success}")

        # 테스트 2: JSON 응답
        print("\n[테스트 2] JSON 응답 요청")
        json_response = await client.ask_for_json(
            '{"name": "테스트", "value": 123} 이 JSON의 name 필드 값을 추출해서 {"result": "값"} 형태로 반환해줘.'
        )
        print(f"JSON 응답: {json_response}")

    anyio.run(test)
