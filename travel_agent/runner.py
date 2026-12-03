import agents
from agents import Agent, Session
from agents.items import TResponseInputItem
from agents.run import DEFAULT_MAX_TURNS

from travel_agent.patterns._workflow import WorkflowAgent


async def run_agent(
    agent: Agent,
    message: str,
    session: Session,
    *,
    max_turns: int | None = DEFAULT_MAX_TURNS,
    tracing_disabled: bool = False,
) -> str:
    """Run one user turn with the given agent and dialogue session."""
    run_config = agents.RunConfig(
        tracing_disabled=tracing_disabled,
        group_id=session.session_id,
    )
    if isinstance(agent, WorkflowAgent):
        user_message: TResponseInputItem = {"role": "user", "content": message}
        history = [*await session.get_items(), user_message]
        with agents.trace(
            agent.name, group_id=session.session_id, disabled=tracing_disabled
        ):
            answer = await agent.respond(
                history,
                max_turns=DEFAULT_MAX_TURNS if max_turns is None else max_turns,
                run_config=run_config,
            )
        await session.add_items(
            [user_message, {"role": "assistant", "content": answer}]
        )
        return answer

    result = await agents.Runner.run(
        agent,
        message,
        session=session,
        max_turns=max_turns,
        run_config=run_config,
    )
    return str(result.final_output)
