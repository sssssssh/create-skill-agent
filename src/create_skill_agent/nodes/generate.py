"""Generate node: produce the full skill file map in one LLM call."""

from __future__ import annotations

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages.tool import ToolCall

from create_skill_agent.llm import load_prompt
from create_skill_agent.state import State
from create_skill_agent.tools import ProduceSkillFilesArgs, TOOL_PRODUCE_FILES


def _format_input(state: State) -> str:
    intent = state.get("intent") or {}
    transcript_lines = []
    for m in state.get("interview_messages", []) or []:
        role = m.__class__.__name__.replace("Message", "").lower()
        text = getattr(m, "content", "") or ""
        tool_calls = getattr(m, "tool_calls", None) or []
        if not text and tool_calls:
            args = tool_calls[0].get("args", {})
            text = args.get("text") or json.dumps(args, ensure_ascii=False)
        transcript_lines.append(f"{role}: {text}")
    return (
        "Structured intent:\n"
        f"{json.dumps(intent, indent=2, ensure_ascii=False)}\n\n"
        "Interview transcript (for additional context):\n"
        + "\n".join(transcript_lines)
    )


def make_generate_node(model: BaseChatModel):
    bound = model.bind_tools([ProduceSkillFilesArgs])
    system = SystemMessage(content=load_prompt("generate_system"))

    def generate(state: State) -> dict:
        messages = [system, HumanMessage(content=_format_input(state))]
        response: AIMessage = bound.invoke(messages)  # type: ignore[assignment]

        call = _extract_files_call(response)
        if call is None:
            nudge = HumanMessage(
                content=f"Please call exactly the {TOOL_PRODUCE_FILES} tool."
            )
            response = bound.invoke([*messages, nudge])  # type: ignore[assignment]
            call = _extract_files_call(response)
            if call is None:
                raise RuntimeError(
                    "Generate model did not produce a ProduceSkillFiles tool call"
                )

        files = {f["path"]: f["content"] for f in call["args"]["files"]}
        if "SKILL.md" not in files:
            raise RuntimeError("Generated file map missing required SKILL.md")
        return {"skill_files": files, "revision_count": 0}

    return generate


def _extract_files_call(msg: AIMessage) -> ToolCall | None:
    for tc in msg.tool_calls or []:
        if tc["name"] == TOOL_PRODUCE_FILES:
            return tc
    return None
