import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from agents import Model, OpenAIProvider, Runner, SQLiteSession

from travel_agent.patterns.plan_and_execute import create_plan_and_execute_agent
from travel_agent.patterns.reflection import MAX_REVIEWS, create_reflection_agent
from travel_agent.runner import run_agent


@pytest.fixture
def agent_calls(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    monkeypatch.setattr(
        OpenAIProvider, "get_model", Mock(return_value=Mock(spec=Model))
    )
    run = AsyncMock()
    monkeypatch.setattr(Runner, "run", run)
    return run


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_reflection_stops_on_approval_or_review_limit(agent_calls, approved):
    agent = create_reflection_agent([], "test-model")
    outcomes = ["Черновик"]
    for review in range(MAX_REVIEWS):
        if approved and review == 1:
            outcomes.append("OK")
            break
        outcomes.extend(["Укажи цену на двоих", f"Исправление {review + 1}"])
    agent_calls.side_effect = [SimpleNamespace(final_output=text) for text in outcomes]
    request = {"role": "user", "content": "Найди перелёт для двоих"}
    session = SQLiteSession("reflection")
    try:
        answer = await run_agent(
            agent, request["content"], session, tracing_disabled=True
        )
        assert await session.get_items() == [
            request,
            {"role": "assistant", "content": answer},
        ]
    finally:
        session.close()

    calls = agent_calls.await_args_list
    assert [call.args[0] for call in calls] == [
        agent if index % 2 == 0 else agent.critic for index in range(len(outcomes))
    ]
    assert answer == ("Исправление 1" if approved else f"Исправление {MAX_REVIEWS}")
    assert json.loads(calls[1].args[1][-1]["content"]) == {
        "диалог": [request],
        "черновик": "Черновик",
    }
    assert "Укажи цену на двоих" in calls[2].args[1][-1]["content"]


@pytest.mark.asyncio
async def test_plan_steps_receive_history_and_previous_results(agent_calls):
    agent = create_plan_and_execute_agent([], "test-model")
    outcomes = [
        '["Сравни перелёты", "Подбери отель на даты перелёта"]',
        "Перелёт найден на 15–17 мая",
        "Отель найден на 15–17 мая",
        "Готовый маршрут",
    ]
    agent_calls.side_effect = [SimpleNamespace(final_output=text) for text in outcomes]
    previous_turn = {"role": "user", "content": "Бюджет 600 евро"}
    session = SQLiteSession("plan")
    try:
        await session.add_items([previous_turn])
        answer = await run_agent(
            agent, "Подбери перелёт и отель", session, tracing_disabled=True
        )
        history = await session.get_items()
    finally:
        session.close()

    planner, first_step, second_step, synthesis = agent_calls.await_args_list
    assert [call.args[0] for call in agent_calls.await_args_list] == [
        agent.planner,
        agent.executor,
        agent.executor,
        agent,
    ]
    assert planner.args[1] == history[:2]
    assert first_step.args[1][:2] == second_step.args[1][:2] == history[:2]
    assert json.loads(second_step.args[1][-1]["content"]) == {
        "текущий шаг": "Подбери отель на даты перелёта",
        "выполненные шаги": [{"шаг": "Сравни перелёты", "результат": outcomes[1]}],
    }
    assert all(result in synthesis.args[1][-1]["content"] for result in outcomes[1:3])
    assert len(history) == 3
    assert history[-1] == {"role": "assistant", "content": answer}
