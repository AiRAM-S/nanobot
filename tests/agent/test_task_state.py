import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from nanobot.agent.execution_policy import TaskExecutionPolicy
from nanobot.agent.loop import AgentLoop
from nanobot.agent.planner import TaskPlanner
from nanobot.agent.task_state import TaskPlan, TaskRunState, TaskStep
from nanobot.agent.tools.ask import AskUserTool
from nanobot.agent.tools.message import MessageTool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.verifier import StepVerificationInput, TaskVerifier
from nanobot.bus.queue import MessageBus
from nanobot.providers.base import LLMResponse
from nanobot.agent.runner import AgentRunResult


def _make_loop(tmp_path: Path) -> AgentLoop:
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.chat_with_retry = AsyncMock(
        return_value=LLMResponse(
            content='{"status":"passed","summary":"verified","evidence":["llm_judge=pass"]}',
            finish_reason="stop",
        )
    )
    return AgentLoop(bus=MessageBus(), provider=provider, workspace=tmp_path, model="test-model")


def _make_state() -> TaskRunState:
    return TaskRunState(
        plan=TaskPlan(
            task_id="task-1",
            goal="Refactor auth module and verify behavior",
            summary="Refactor auth while preserving public API.",
            steps=[
                TaskStep(
                    step_id="inspect",
                    title="Inspect current module",
                    instructions="Read auth.py and enumerate public APIs.",
                    success_criteria=["List exported functions", "Capture current behaviors"],
                    allowed_tools=["read_file", "grep"],
                ),
                TaskStep(
                    step_id="verify",
                    title="Verify tests",
                    instructions="Run the relevant test suite and collect failures.",
                    success_criteria=["Relevant tests executed"],
                    allowed_tools=["exec"],
                    depends_on=["inspect"],
                ),
            ],
        ),
        status="running",
        current_step_id="inspect",
        last_user_message="Please refactor auth.py safely",
        notes=["created for regression coverage"],
    )


def test_task_run_state_round_trip_preserves_plan_and_current_step() -> None:
    original = _make_state()

    restored = TaskRunState.from_dict(original.to_dict())

    assert restored.status == "running"
    assert restored.current_step_id == "inspect"
    assert restored.current_step() is not None
    assert restored.current_step().allowed_tools == ["read_file", "grep"]
    assert restored.plan.steps[1].depends_on == ["inspect"]


def test_loop_task_state_helpers_persist_and_clear_metadata(tmp_path: Path) -> None:
    loop = _make_loop(tmp_path)
    session = loop.sessions.get_or_create("cli:task-state")
    state = _make_state()

    loop._save_task_run_state(session, state)
    restored = loop._load_task_run_state(session)

    assert restored is not None
    assert restored.plan.goal == state.plan.goal
    assert restored.current_step_id == "inspect"
    assert session.metadata[AgentLoop._TASK_RUN_STATE_KEY]["status"] == "running"

    loop._clear_task_run_state(session)
    assert AgentLoop._TASK_RUN_STATE_KEY not in session.metadata


def test_loop_task_state_helpers_drop_invalid_payload(tmp_path: Path) -> None:
    loop = _make_loop(tmp_path)
    session = loop.sessions.get_or_create("cli:bad-task-state")
    session.metadata[AgentLoop._TASK_RUN_STATE_KEY] = {
        "status": "running",
        "plan": {
            "task_id": "broken",
            "goal": "bad plan",
            "steps": [],
        },
    }

    restored = loop._load_task_run_state(session)

    assert restored is None
    assert AgentLoop._TASK_RUN_STATE_KEY not in session.metadata


def test_task_planner_decide_marks_complex_request() -> None:
    decision = TaskPlanner.decide(
        "Please refactor auth.py, add tests, and verify the result step by step.",
        existing_state=None,
    )

    assert decision.should_plan is True
    assert decision.reason in {"complexity_keyword", "long_request"}


def test_task_planner_fallback_plan_when_model_output_is_not_json() -> None:
    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(
        return_value=LLMResponse(content="not-json", finish_reason="stop")
    )
    planner = TaskPlanner(
        provider=provider,
        model="test-model",
        get_available_tools=lambda: ["read_file", "exec"],
    )

    state = asyncio.run(
        planner.create_plan(
            current_message="Refactor auth.py and verify it safely",
            history=[],
        )
    )

    assert state.plan.goal == "Refactor auth.py and verify it safely"
    assert len(state.plan.steps) == 3
    assert state.current_step_id == "inspect"
    assert state.plan.steps[0].allowed_tools == ["read_file"]
    assert state.plan.steps[1].allowed_tools == ["read_file", "exec"]
    assert state.plan.steps[2].allowed_tools == ["read_file", "exec"]


def test_ensure_task_run_state_creates_plan_for_complex_message(tmp_path: Path) -> None:
    loop = _make_loop(tmp_path)
    loop.provider.chat_with_retry = AsyncMock(
        return_value=LLMResponse(
            content=(
                '{"goal":"Refactor auth.py","summary":"Refactor and verify auth module.",'
                '"steps":[{"step_id":"inspect","title":"Inspect","instructions":"Read auth.py",'
                '"success_criteria":["Scope understood"],"allowed_tools":["read_file"],"depends_on":[]},'
                '{"step_id":"verify","title":"Verify","instructions":"Run tests",'
                '"success_criteria":["Tests executed"],"allowed_tools":["exec"],"depends_on":["inspect"]}]}'
            ),
            finish_reason="stop",
        )
    )
    loop.planner.set_provider(loop.provider, loop.model)
    session = loop.sessions.get_or_create("cli:plan-create")

    state = asyncio.run(
        loop._ensure_task_run_state(
            session=session,
            history=[],
            current_message="Please refactor auth.py and verify it with tests.",
        )
    )

    assert state is not None
    assert state.plan.goal == "Refactor auth.py"
    assert state.current_step_id == "inspect"
    assert AgentLoop._TASK_RUN_STATE_KEY in session.metadata


def test_task_planner_sanitizes_model_allowed_tools_against_runtime() -> None:
    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(
        return_value=LLMResponse(
            content=(
                '{"goal":"Refactor auth.py","summary":"Refactor and verify auth module.",'
                '"steps":[{"step_id":"inspect","title":"Inspect","instructions":"Read auth.py",'
                '"success_criteria":["Scope understood"],"allowed_tools":["read_file","web_search","spawn"],"depends_on":[]},'
                '{"step_id":"verify","title":"Verify","instructions":"Run tests",'
                '"success_criteria":["Tests executed"],"allowed_tools":["exec","message"],"depends_on":["inspect"]}]}'
            ),
            finish_reason="stop",
        )
    )
    planner = TaskPlanner(
        provider=provider,
        model="test-model",
        get_available_tools=lambda: ["read_file", "exec"],
    )

    state = asyncio.run(
        planner.create_plan(
            current_message="Please refactor auth.py and verify it with tests.",
            history=[],
        )
    )

    assert state.plan.steps[0].allowed_tools == ["read_file"]
    assert state.plan.steps[1].allowed_tools == ["exec"]


def test_apply_task_mode_to_messages_appends_current_step_context(tmp_path: Path) -> None:
    loop = _make_loop(tmp_path)
    state = _make_state()
    messages = [
        {"role": "system", "content": "Base system prompt"},
        {"role": "user", "content": "Please refactor auth.py safely"},
    ]

    updated = loop._apply_task_mode_to_messages(messages, state)

    assert updated[0]["role"] == "system"
    assert "[Task Mode]" in updated[0]["content"]
    assert "Current Step ID: inspect" in updated[0]["content"]
    assert "Allowed Tools: read_file, grep" in updated[0]["content"]


def test_execution_policy_filters_tools_to_current_step_and_runtime(tmp_path: Path) -> None:
    loop = _make_loop(tmp_path)
    state = _make_state()
    step = state.current_step()

    filtered, policy = TaskExecutionPolicy.for_step(step, loop.tools)

    assert policy.requested_tools == ["read_file", "grep"]
    assert set(filtered.tool_names) == {"ask_user", "read_file", "grep"}
    assert policy.fallback_used is False


def test_execution_policy_falls_back_to_ask_user_only_when_safe_tools_unavailable(
    tmp_path: Path,
) -> None:
    tools = ToolRegistry()
    tools.register(AskUserTool())
    tools.register(MessageTool(workspace=tmp_path))
    step = TaskStep(
        step_id="notify",
        title="Notify user",
        instructions="Send a progress update.",
        success_criteria=["User was notified"],
        allowed_tools=["nonexistent_tool"],
    )

    filtered, policy = TaskExecutionPolicy.for_step(step, tools)

    assert policy.requested_tools == ["nonexistent_tool"]
    assert policy.fallback_used is True
    assert policy.effective_allowed_tools == ["ask_user"]
    assert filtered.tool_names == ["ask_user"]


def test_task_verifier_returns_passed_for_completed_step_with_evidence() -> None:
    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(
        return_value=LLMResponse(
            content='{"status":"passed","summary":"Evidence matches the criteria.","evidence":["checked=final_content"]}',
            finish_reason="stop",
        )
    )
    verifier = TaskVerifier(provider=provider, model="test-model")
    step = _make_state().current_step()

    result = asyncio.run(
        verifier.verify(
            StepVerificationInput(
                step=step,
                stop_reason="completed",
                final_content="done",
                tools_used=["read_file"],
            )
        )
    )

    assert result.status == "passed"
    assert result.summary == "Evidence matches the criteria."
    assert "stop_reason=completed" in result.evidence
    assert "tools_used=read_file" in result.evidence
    assert "final_content=done" in result.evidence
    assert "checked=final_content" in result.evidence


def test_task_verifier_returns_pending_for_ask_user_stop_reason() -> None:
    provider = MagicMock()
    verifier = TaskVerifier(provider=provider, model="test-model")
    step = _make_state().current_step()

    result = asyncio.run(
        verifier.verify(
            StepVerificationInput(
                step=step,
                stop_reason="ask_user",
                final_content="Which file should I change first?",
                tools_used=["ask_user"],
            )
        )
    )

    assert result.status == "pending"
    assert "waiting for user input" in result.summary
    provider.chat_with_retry.assert_not_called()


def test_run_task_plan_advances_to_next_step_on_success(tmp_path: Path) -> None:
    loop = _make_loop(tmp_path)
    session = loop.sessions.get_or_create("cli:task-run")
    state = _make_state()
    loop._save_task_run_state(session, state)

    loop.runner.run = AsyncMock(
        return_value=AgentRunResult(
            final_content="step complete",
            messages=[{"role": "assistant", "content": "step complete"}],
            tools_used=["read_file"],
            stop_reason="completed",
        )
    )

    final_content, tools_used, all_msgs, stop_reason, had_injections = asyncio.run(
        loop._run_task_plan(
            state,
            [{"role": "system", "content": "Base prompt"}, {"role": "user", "content": "go"}],
            session=session,
            channel="cli",
            chat_id="direct",
        )
    )

    assert final_content == "step complete"
    assert tools_used == ["read_file"]
    assert all_msgs[-1]["content"] == "step complete"
    assert stop_reason == "completed"
    assert had_injections is False

    persisted = loop._load_task_run_state(session)
    assert persisted is not None
    assert persisted.plan.get_step("inspect").status == "completed"
    assert persisted.plan.get_step("inspect").verification.status == "passed"
    assert persisted.current_step_id == "verify"
    assert persisted.status == "running"


def test_run_task_plan_marks_failure_on_error_stop_reason(tmp_path: Path) -> None:
    loop = _make_loop(tmp_path)
    session = loop.sessions.get_or_create("cli:task-run-fail")
    state = _make_state()
    loop._save_task_run_state(session, state)

    loop.runner.run = AsyncMock(
        return_value=AgentRunResult(
            final_content="tool failed",
            messages=[{"role": "assistant", "content": "tool failed"}],
            tools_used=["exec"],
            stop_reason="tool_error",
        )
    )

    asyncio.run(
        loop._run_task_plan(
            state,
            [{"role": "system", "content": "Base prompt"}, {"role": "user", "content": "go"}],
            session=session,
            channel="cli",
            chat_id="direct",
        )
    )

    persisted = loop._load_task_run_state(session)
    assert persisted is not None
    assert persisted.plan.get_step("inspect").status == "failed"
    assert persisted.plan.get_step("inspect").verification.status == "failed"
    assert persisted.plan.get_step("inspect").last_error == "Step failed because stop_reason was 'tool_error'."
    assert persisted.status == "failed"


def test_run_task_plan_marks_step_blocked_on_ask_user(tmp_path: Path) -> None:
    loop = _make_loop(tmp_path)
    session = loop.sessions.get_or_create("cli:task-run-ask")
    state = _make_state()
    loop._save_task_run_state(session, state)

    loop.runner.run = AsyncMock(
        return_value=AgentRunResult(
            final_content="Which test target should I run?",
            messages=[{"role": "assistant", "content": "Which test target should I run?"}],
            tools_used=["ask_user"],
            stop_reason="ask_user",
        )
    )

    final_content, tools_used, all_msgs, stop_reason, had_injections = asyncio.run(
        loop._run_task_plan(
            state,
            [{"role": "system", "content": "Base prompt"}, {"role": "user", "content": "go"}],
            session=session,
            channel="cli",
            chat_id="direct",
        )
    )

    assert final_content == "Which test target should I run?"
    assert tools_used == ["ask_user"]
    assert all_msgs[-1]["content"] == "Which test target should I run?"
    assert stop_reason == "ask_user"
    assert had_injections is False

    persisted = loop._load_task_run_state(session)
    assert persisted is not None
    assert persisted.plan.get_step("inspect").status == "blocked"
    assert persisted.plan.get_step("inspect").verification.status == "pending"
    assert persisted.current_step_id == "inspect"
    assert persisted.status == "blocked"
