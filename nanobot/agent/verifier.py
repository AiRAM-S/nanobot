"""LLM-backed verifier for task-step execution results."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import json_repair
from loguru import logger

from nanobot.agent.task_state import TaskStep, VerificationResult
from nanobot.providers.base import LLMProvider
from nanobot.utils.helpers import truncate_text
from nanobot.utils.prompt_templates import render_template


_VERIFY_MAX_FINAL_CONTENT_CHARS = 4_000
_VERIFY_MAX_TOOL_MESSAGE_CHARS = 2_000
_VERIFY_MAX_TOOL_MESSAGES = 8


@dataclass(slots=True)
class StepVerificationInput:
    """Inputs needed to verify one task step."""

    step: TaskStep
    stop_reason: str
    final_content: str | None
    tools_used: list[str] = field(default_factory=list)
    tool_messages: list[dict[str, Any]] = field(default_factory=list)


class TaskVerifier:
    """Verify task-step completion using runtime signals plus an LLM judge."""

    HARD_FAILURE_STOP_REASONS = frozenset({"error", "tool_error", "max_iterations"})
    SOFT_PENDING_STOP_REASONS = frozenset({"ask_user"})

    def __init__(self, provider: LLMProvider, model: str):
        self.provider = provider
        self.model = model

    def set_provider(self, provider: LLMProvider, model: str) -> None:
        self.provider = provider
        self.model = model

    async def verify(self, verification_input: StepVerificationInput) -> VerificationResult:
        stop_reason = verification_input.stop_reason
        if stop_reason in self.HARD_FAILURE_STOP_REASONS:
            return VerificationResult(
                status="failed",
                summary=f"Step failed because stop_reason was '{stop_reason}'.",
                evidence=self._runtime_evidence(verification_input),
                checked_at=self._checked_at(),
            )
        if stop_reason in self.SOFT_PENDING_STOP_REASONS:
            return VerificationResult(
                status="pending",
                summary="Step is waiting for user input before verification can complete.",
                evidence=self._runtime_evidence(verification_input),
                checked_at=self._checked_at(),
            )

        llm_result = await self._verify_with_llm(verification_input)
        if llm_result is not None:
            return llm_result

        return VerificationResult(
            status="failed",
            summary="LLM verification did not return a valid verdict.",
            evidence=self._runtime_evidence(verification_input),
            checked_at=self._checked_at(),
        )

    async def _verify_with_llm(
        self,
        verification_input: StepVerificationInput,
    ) -> VerificationResult | None:
        step = verification_input.step
        try:
            response = await self.provider.chat_with_retry(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._system_prompt()},
                    {"role": "user", "content": self._build_prompt(verification_input)},
                ],
                tools=None,
                tool_choice=None,
                max_tokens=700,
                temperature=0.0,
            )
        except Exception:
            logger.exception("TaskVerifier LLM call failed for step {}", step.step_id)
            return None

        content = (response.content or "").strip()
        try:
            payload = json_repair.loads(content)
        except Exception:
            logger.warning(
                "TaskVerifier could not parse LLM verdict for step {}: {}",
                step.step_id,
                truncate_text(content, 400),
            )
            return None
        if not isinstance(payload, dict):
            logger.warning(
                "TaskVerifier got non-dict verdict for step {}: {}",
                step.step_id,
                type(payload).__name__,
            )
            return None

        status = str(payload.get("status", "")).strip().lower()
        if status not in {"passed", "failed"}:
            logger.warning(
                "TaskVerifier got invalid status for step {}: {}",
                step.step_id,
                status,
            )
            return None

        summary = str(payload.get("summary", "")).strip()
        evidence = payload.get("evidence", [])
        if not isinstance(evidence, list):
            evidence = []
        cleaned_evidence = [str(item).strip() for item in evidence if str(item).strip()]
        merged_evidence = self._runtime_evidence(verification_input) + cleaned_evidence

        return VerificationResult(
            status=status,
            summary=summary or f"LLM verifier marked step as {status}.",
            evidence=merged_evidence,
            checked_at=self._checked_at(),
        )

    @staticmethod
    def _checked_at() -> str:
        return datetime.now().isoformat()

    @classmethod
    def _runtime_evidence(cls, verification_input: StepVerificationInput) -> list[str]:
        evidence: list[str] = [f"stop_reason={verification_input.stop_reason}"]
        if verification_input.tools_used:
            evidence.append("tools_used=" + ", ".join(verification_input.tools_used))
        final_content = (verification_input.final_content or "").strip()
        if final_content:
            evidence.append(
                "final_content=" + truncate_text(final_content, _VERIFY_MAX_FINAL_CONTENT_CHARS)
            )
        for message in verification_input.tool_messages[:_VERIFY_MAX_TOOL_MESSAGES]:
            name = str(message.get("name") or "tool").strip() or "tool"
            content = str(message.get("content") or "").strip()
            if content:
                evidence.append(
                    f"tool_message[{name}]="
                    + truncate_text(content, _VERIFY_MAX_TOOL_MESSAGE_CHARS)
                )
        return evidence

    @staticmethod
    def _system_prompt() -> str:
        return render_template("agent/task_verifier.md", part="system")

    @classmethod
    def _build_prompt(cls, verification_input: StepVerificationInput) -> str:
        step = verification_input.step
        criteria = (
            "\n".join(f"- {item}" for item in step.success_criteria)
            if step.success_criteria
            else "- (none provided)"
        )
        tool_messages = []
        for message in verification_input.tool_messages[:_VERIFY_MAX_TOOL_MESSAGES]:
            name = str(message.get("name") or "tool").strip() or "tool"
            content = str(message.get("content") or "").strip()
            if not content:
                continue
            tool_messages.append(
                f"### Tool: {name}\n{truncate_text(content, _VERIFY_MAX_TOOL_MESSAGE_CHARS)}"
            )
        tool_block = "\n\n".join(tool_messages) if tool_messages else "(no tool messages captured)"
        final_content = truncate_text(
            (verification_input.final_content or "").strip(),
            _VERIFY_MAX_FINAL_CONTENT_CHARS,
        ) or "(empty)"
        tools_used = ", ".join(verification_input.tools_used) if verification_input.tools_used else "(none)"
        return render_template(
            "agent/task_verifier.md",
            part="user",
            step_id=step.step_id,
            step_title=step.title,
            step_instructions=step.instructions,
            success_criteria=criteria,
            stop_reason=verification_input.stop_reason,
            tools_used=tools_used,
            final_content=final_content,
            tool_outputs=tool_block,
        )
