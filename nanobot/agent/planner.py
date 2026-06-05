"""Task planner for promoting complex user asks into structured plans."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import json_repair

from nanobot.agent.task_state import TaskPlan, TaskRunState, TaskStep
from nanobot.providers.base import LLMProvider


_COMPLEXITY_PATTERNS = (
    r"\bplan\b",
    r"\brefactor\b",
    r"\bmigrate\b",
    r"\bimplement\b",
    r"\bworkflow\b",
    r"\bstep by step\b",
    r"\bverify\b",
    r"\btest\b",
    r"\bresearch\b",
    r"\bcompare\b",
)

_COMPLEXITY_RE = re.compile("|".join(_COMPLEXITY_PATTERNS), re.IGNORECASE)


@dataclass(slots=True)
class PlannerDecision:
    """Decision about whether to enter task mode for a message."""

    should_plan: bool
    reason: str


class TaskPlanner:
    """Generate a first-pass task plan for complex user requests."""

    def __init__(
        self,
        provider: LLMProvider,
        model: str,
        get_available_tools: Callable[[], list[str]] | None = None,
    ):
        self.provider = provider
        self.model = model
        self._get_available_tools = get_available_tools or (lambda: [])

    def set_provider(self, provider: LLMProvider, model: str) -> None:
        self.provider = provider
        self.model = model

    @staticmethod
    def decide(
        current_message: str,
        *,
        existing_state: TaskRunState | None = None,
    ) -> PlannerDecision:
        text = (current_message or "").strip()
        if not text:
            return PlannerDecision(False, "empty")
        if existing_state is not None:
            return PlannerDecision(True, "existing_task_state")
        if len(text) >= 140:
            return PlannerDecision(True, "long_request")
        if _COMPLEXITY_RE.search(text):
            return PlannerDecision(True, "complexity_keyword")
        if text.count("\n") >= 2:
            return PlannerDecision(True, "multi_line_request")
        return PlannerDecision(False, "simple_request")

    async def create_plan(
        self,
        *,
        current_message: str,
        history: list[dict[str, Any]],
    ) -> TaskRunState:
        available_tools = self.available_tools()
        prompt = self._build_prompt(
            current_message=current_message,
            history=history,
        )
        response = await self.provider.chat_with_retry(
            model=self.model,
            messages=[
                {"role": "system", "content": self._system_prompt(available_tools)},
                {"role": "user", "content": prompt},
            ],
            tools=None,
            tool_choice=None,
        )
        plan = self._parse_plan_response(
            response.content or "",
            fallback_goal=current_message,
            available_tools=available_tools,
        )
        return TaskRunState(
            plan=plan,
            status="planning",
            current_step_id=plan.steps[0].step_id if plan.steps else None,
            last_user_message=current_message,
        )

    def available_tools(self) -> list[str]:
        tools = []
        for name in self._get_available_tools() or []:
            text = str(name).strip()
            if text:
                tools.append(text)
        # Stable order, dedup.
        return sorted(dict.fromkeys(tools))

    @staticmethod
    def _system_prompt(available_tools: list[str]) -> str:
        tool_text = ", ".join(available_tools) if available_tools else "(none reported)"
        return (
            "You are a task planner for a tool-using coding agent.\n"
            "Convert the user's request into a concise structured execution plan.\n"
            "Return JSON only. Do not wrap it in markdown fences.\n"
            "Schema:\n"
            "{\n"
            '  "goal": "string",\n'
            '  "summary": "string",\n'
            '  "steps": [\n'
            "    {\n"
            '      "step_id": "short-kebab-id",\n'
            '      "title": "string",\n'
            '      "instructions": "string",\n'
            '      "success_criteria": ["string"],\n'
            '      "allowed_tools": ["string"],\n'
            '      "depends_on": ["step_id"]\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Rules:\n"
            "- Produce 2 to 6 steps.\n"
            f"- The available tools in this runtime are: {tool_text}.\n"
            "- allowed_tools must only contain tool names from that runtime list.\n"
            "- Prefer serial dependency chains for now.\n"
            "- Make success_criteria concrete and checkable.\n"
        )

    @staticmethod
    def _build_prompt(
        *,
        current_message: str,
        history: list[dict[str, Any]],
    ) -> str:
        recent = history[-6:] if history else []
        rendered_recent = []
        for item in recent:
            role = item.get("role", "unknown")
            content = item.get("content", "")
            if isinstance(content, list):
                content = json.dumps(content, ensure_ascii=False)
            rendered_recent.append(f"{role}: {content}")
        history_block = "\n".join(rendered_recent) if rendered_recent else "(none)"
        return (
            "Recent conversation:\n"
            f"{history_block}\n\n"
            "Latest user request:\n"
            f"{current_message}\n\n"
            "Produce a structured plan for this request."
        )

    @staticmethod
    def _sanitize_allowed_tools(
        plan: TaskPlan,
        available_tools: list[str],
    ) -> TaskPlan:
        if not available_tools:
            return plan
        allowed = set(available_tools)
        for step in plan.steps:
            filtered = [name for name in step.allowed_tools if name in allowed]
            if filtered:
                step.allowed_tools = filtered
                continue
            # Fallback: pick a minimal safe subset relevant to the step title.
            safe_defaults = [
                name for name in ("read_file", "grep", "glob", "edit_file", "write_file", "exec")
                if name in allowed
            ]
            step.allowed_tools = safe_defaults[:3] if safe_defaults else []
        return plan

    @classmethod
    def _parse_plan_response(
        cls,
        content: str,
        *,
        fallback_goal: str,
        available_tools: list[str],
    ) -> TaskPlan:
        try:
            payload = json_repair.loads(content)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            with_steps = payload.get("steps")
            if isinstance(with_steps, list) and with_steps:
                return cls._sanitize_allowed_tools(
                    TaskPlan(
                        task_id=f"task-{uuid.uuid4().hex[:8]}",
                        goal=str(payload.get("goal") or fallback_goal).strip(),
                        summary=str(payload.get("summary") or fallback_goal).strip(),
                        steps=with_steps,
                    ),
                    available_tools,
                )
        return cls._sanitize_allowed_tools(
            TaskPlan(
                task_id=f"task-{uuid.uuid4().hex[:8]}",
                goal=fallback_goal.strip(),
                summary=fallback_goal.strip(),
                steps=[
                    TaskStep(
                        step_id="inspect",
                        title="Inspect requirements and context",
                        instructions="Read relevant files and identify the concrete scope of the request.",
                        success_criteria=[
                            "Relevant files or context identified",
                            "Execution scope clarified",
                        ],
                        allowed_tools=["read_file", "grep", "glob"],
                    ),
                    TaskStep(
                        step_id="execute",
                        title="Execute the requested work",
                        instructions="Perform the requested changes using the smallest safe set of edits.",
                        success_criteria=[
                            "Requested changes implemented",
                        ],
                        allowed_tools=["read_file", "edit_file", "write_file", "exec"],
                        depends_on=["inspect"],
                    ),
                    TaskStep(
                        step_id="verify",
                        title="Verify the result",
                        instructions="Check the outcome against the request and capture any residual risks.",
                        success_criteria=[
                            "Outcome checked against the original request",
                        ],
                        allowed_tools=["read_file", "exec"],
                        depends_on=["execute"],
                    ),
                ],
            ),
            available_tools,
        )
