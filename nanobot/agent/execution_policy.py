"""Execution policy for task-step tool restrictions."""

from __future__ import annotations

from dataclasses import dataclass

from nanobot.agent.task_state import TaskStep
from nanobot.agent.tools.registry import ToolRegistry


@dataclass(slots=True)
class StepExecutionPolicy:
    """Effective tool policy for one task step."""

    requested_tools: list[str]
    runtime_tools: list[str]
    effective_allowed_tools: list[str]
    fallback_used: bool = False

    def allows(self, tool_name: str) -> bool:
        return tool_name in set(self.effective_allowed_tools)


class TaskExecutionPolicy:
    """Build step-level tool policies from planner intent and runtime state."""

    ALWAYS_ALLOWED_TOOLS = ("ask_user",)
    SAFE_FALLBACK_TOOLS = (
        "read_file",
        "grep",
        "glob",
        "edit_file",
        "write_file",
        "exec",
        "web_search",
        "web_fetch",
    )

    @classmethod
    def for_step(
        cls,
        step: TaskStep,
        runtime_tools: ToolRegistry,
    ) -> tuple[ToolRegistry, StepExecutionPolicy]:
        runtime_names = sorted(dict.fromkeys(runtime_tools.tool_names))
        runtime_set = set(runtime_names)
        requested = [name for name in step.allowed_tools if name in runtime_set]
        fallback_used = False

        # 取step allowed tools和runtime tools的交集
        if requested:
            effective_core = requested
        # 如果没有交集，则使用安全的fallback tool集
        else:
            fallback_used = True
            effective_core = [
                name for name in cls.SAFE_FALLBACK_TOOLS
                if name in runtime_set
            ]
            # 如果连安全的fallback tool集都没有交集，则只保留ALWAYS_ALLOWED_TOOLS
            if not effective_core:
                effective_core = []

        # 合并effective_core和ALWAYS_ALLOWED_TOOLS
        effective: list[str] = []
        for name in (*cls.ALWAYS_ALLOWED_TOOLS, *effective_core):
            if name in runtime_set and name not in effective:
                effective.append(name)

        # 只把允许的tool注册到filtered中 并交给runner
        filtered = ToolRegistry()
        for name in effective:
            tool = runtime_tools.get(name)
            if tool is not None:
                filtered.register(tool)

        return filtered, StepExecutionPolicy(
            requested_tools=list(step.allowed_tools),
            runtime_tools=runtime_names,
            effective_allowed_tools=effective,
            fallback_used=fallback_used,
        )
