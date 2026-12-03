from agents import Agent, RunConfig, Runner
from agents.items import TResponseInputItem


class WorkflowAgent(Agent):
    """Агент, у которого порядок этапов определяется кодом."""

    async def respond(
        self,
        history: list[TResponseInputItem],
        *,
        max_turns: int,
        run_config: RunConfig,
    ) -> str:
        raise NotImplementedError


async def run_stage(
    agent: Agent,
    messages: list[TResponseInputItem],
    *,
    max_turns: int,
    run_config: RunConfig,
) -> str:
    """Выполнить этап, не добавляя промежуточные сообщения в историю чата."""
    result = await Runner.run(
        agent,
        messages,
        max_turns=max_turns,
        run_config=run_config,
    )
    return str(result.final_output)
