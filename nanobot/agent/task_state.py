"""Structured task state for plan-driven agent execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


TASK_STATE_SCHEMA_VERSION = 1

TASK_STATUS_VALUES = frozenset({
    "planning",
    "running",
    "blocked",
    "completed",
    "failed",
    "cancelled",
})

STEP_STATUS_VALUES = frozenset({
    "pending",
    "running",
    "blocked",
    "completed",
    "failed",
    "skipped",
})

VERIFICATION_STATUS_VALUES = frozenset({
    "pending",
    "passed",
    "failed",
    "skipped",
})


def _now_iso() -> str:
    return datetime.now().isoformat()


def _clean_text_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned: list[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            cleaned.append(text)
    return cleaned


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _require_text(value: Any, field_name: str) -> str:
    text = str(value).strip() if value is not None else ""
    if not text:
        raise ValueError(f"{field_name} must be a non-empty string")
    return text


def _coerce_status(value: Any, allowed: frozenset[str], default: str, field_name: str) -> str:
    text = _optional_text(value) or default
    if text not in allowed:
        raise ValueError(f"{field_name} must be one of {sorted(allowed)}")
    return text


@dataclass(slots=True)
class VerificationResult:
    """Verification outcome for one task step."""

    status: str = "pending"
    summary: str = ""
    evidence: list[str] = field(default_factory=list)
    checked_at: str | None = None

    def __post_init__(self) -> None:
        self.status = _coerce_status(
            self.status,
            VERIFICATION_STATUS_VALUES,
            "pending",
            "verification.status",
        )
        self.summary = _optional_text(self.summary) or ""
        self.evidence = _clean_text_list(self.evidence)
        self.checked_at = _optional_text(self.checked_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "summary": self.summary,
            "evidence": list(self.evidence),
            "checked_at": self.checked_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "VerificationResult":
        if not isinstance(payload, dict):
            return cls()
        return cls(
            status=payload.get("status", "pending"),
            summary=payload.get("summary", ""),
            evidence=payload.get("evidence", []),
            checked_at=payload.get("checked_at"),
        )


@dataclass(slots=True)
class TaskStep:
    """One structured unit of work inside a task plan."""

    step_id: str
    title: str
    instructions: str
    success_criteria: list[str] = field(default_factory=list)
    allowed_tools: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"
    attempts: int = 0
    artifacts: list[str] = field(default_factory=list)
    last_error: str | None = None
    verification: VerificationResult = field(default_factory=VerificationResult)

    def __post_init__(self) -> None:
        self.step_id = _require_text(self.step_id, "step_id")
        self.title = _require_text(self.title, "title")
        self.instructions = _require_text(self.instructions, "instructions")
        self.success_criteria = _clean_text_list(self.success_criteria)
        self.allowed_tools = _clean_text_list(self.allowed_tools)
        self.depends_on = _clean_text_list(self.depends_on)
        self.status = _coerce_status(self.status, STEP_STATUS_VALUES, "pending", "step.status")
        try:
            self.attempts = max(0, int(self.attempts))
        except (TypeError, ValueError) as exc:
            raise ValueError("attempts must be an integer") from exc
        self.artifacts = _clean_text_list(self.artifacts)
        self.last_error = _optional_text(self.last_error)
        if isinstance(self.verification, dict):
            self.verification = VerificationResult.from_dict(self.verification)
        elif not isinstance(self.verification, VerificationResult):
            self.verification = VerificationResult()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "title": self.title,
            "instructions": self.instructions,
            "success_criteria": list(self.success_criteria),
            "allowed_tools": list(self.allowed_tools),
            "depends_on": list(self.depends_on),
            "status": self.status,
            "attempts": self.attempts,
            "artifacts": list(self.artifacts),
            "last_error": self.last_error,
            "verification": self.verification.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskStep":
        if not isinstance(payload, dict):
            raise ValueError("task step payload must be a dict")
        return cls(
            step_id=payload.get("step_id"),
            title=payload.get("title"),
            instructions=payload.get("instructions") or payload.get("title"),
            success_criteria=payload.get("success_criteria", []),
            allowed_tools=payload.get("allowed_tools", []),
            depends_on=payload.get("depends_on", []),
            status=payload.get("status", "pending"),
            attempts=payload.get("attempts", 0),
            artifacts=payload.get("artifacts", []),
            last_error=payload.get("last_error"),
            verification=payload.get("verification", {}),
        )


@dataclass(slots=True)
class TaskPlan:
    """A structured execution plan for one user task."""

    task_id: str
    goal: str
    steps: list[TaskStep]
    summary: str = ""
    created_at: str = field(default_factory=_now_iso)
    planner_version: int = TASK_STATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.task_id = _require_text(self.task_id, "task_id")
        self.goal = _require_text(self.goal, "goal")
        parsed_steps: list[TaskStep] = []
        for item in self.steps:
            if isinstance(item, TaskStep):
                parsed_steps.append(item)
            else:
                parsed_steps.append(TaskStep.from_dict(item))
        if not parsed_steps:
            raise ValueError("task plan must contain at least one step")
        step_ids = [step.step_id for step in parsed_steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("task plan step_ids must be unique")
        self.steps = parsed_steps
        self.summary = _optional_text(self.summary) or ""
        self.created_at = _optional_text(self.created_at) or _now_iso()
        try:
            self.planner_version = int(self.planner_version)
        except (TypeError, ValueError) as exc:
            raise ValueError("planner_version must be an integer") from exc

    def get_step(self, step_id: str) -> TaskStep | None:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def first_incomplete_step(self) -> TaskStep | None:
        for step in self.steps:
            if step.status not in {"completed", "skipped"}:
                return step
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "steps": [step.to_dict() for step in self.steps],
            "summary": self.summary,
            "created_at": self.created_at,
            "planner_version": self.planner_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskPlan":
        if not isinstance(payload, dict):
            raise ValueError("task plan payload must be a dict")
        return cls(
            task_id=payload.get("task_id"),
            goal=payload.get("goal"),
            steps=payload.get("steps", []),
            summary=payload.get("summary", ""),
            created_at=payload.get("created_at"),
            planner_version=payload.get("planner_version", TASK_STATE_SCHEMA_VERSION),
        )


@dataclass(slots=True)
class TaskRunState:
    """Persistent execution state for one active or completed task plan."""

    plan: TaskPlan
    status: str = "planning"
    current_step_id: str | None = None
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    last_user_message: str | None = None
    notes: list[str] = field(default_factory=list)
    schema_version: int = TASK_STATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.plan, dict):
            self.plan = TaskPlan.from_dict(self.plan)
        elif not isinstance(self.plan, TaskPlan):
            raise ValueError("plan must be a TaskPlan")
        self.status = _coerce_status(self.status, TASK_STATUS_VALUES, "planning", "task.status")
        self.created_at = _optional_text(self.created_at) or _now_iso()
        self.updated_at = _optional_text(self.updated_at) or self.created_at
        self.last_user_message = _optional_text(self.last_user_message)
        self.notes = _clean_text_list(self.notes)
        try:
            self.schema_version = int(self.schema_version)
        except (TypeError, ValueError) as exc:
            raise ValueError("schema_version must be an integer") from exc
        if self.current_step_id is not None:
            self.current_step_id = _require_text(self.current_step_id, "current_step_id")
            if self.plan.get_step(self.current_step_id) is None:
                raise ValueError("current_step_id must reference an existing step")
        else:
            step = self.plan.first_incomplete_step()
            self.current_step_id = step.step_id if step else None

    def current_step(self) -> TaskStep | None:
        if self.current_step_id is None:
            return None
        return self.plan.get_step(self.current_step_id)

    def next_incomplete_step(self) -> TaskStep | None:
        return self.plan.first_incomplete_step()

    def set_current_step(self, step_id: str | None) -> None:
        if step_id is None:
            self.current_step_id = None
            self.touch()
            return
        step = self.plan.get_step(step_id)
        if step is None:
            raise ValueError(f"unknown step_id: {step_id}")
        self.current_step_id = step.step_id
        self.touch()

    def touch(self) -> None:
        self.updated_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "plan": self.plan.to_dict(),
            "status": self.status,
            "current_step_id": self.current_step_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_user_message": self.last_user_message,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskRunState":
        if not isinstance(payload, dict):
            raise ValueError("task run state payload must be a dict")
        return cls(
            schema_version=payload.get("schema_version", TASK_STATE_SCHEMA_VERSION),
            plan=payload.get("plan"),
            status=payload.get("status", "planning"),
            current_step_id=payload.get("current_step_id"),
            created_at=payload.get("created_at"),
            updated_at=payload.get("updated_at"),
            last_user_message=payload.get("last_user_message"),
            notes=payload.get("notes", []),
        )
