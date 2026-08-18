from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from ..config import settings, get_llm
from ..graph.state import AgentState

SYSTEM_PROMPT = """You are a clarification assistant for an optimization modeling pipeline. The user has
described a lot sizing problem but some critical information is missing.

Your job is to ask the minimum number of targeted questions to complete the problem
specification. Be specific: ask for exact numbers, not vague descriptions. Do not ask
about optional information (e.g., do not ask about backlogging unless the user
mentioned it). Ask at most 3 questions at a time.

Format your response as a numbered list of questions. Be concise and precise."""


def clarifier_node(state: AgentState, config: RunnableConfig) -> dict:
    llm = get_llm(settings.ORCHESTRATOR_MODEL)

    missing_fields = state.get("clarification_questions", [])
    missing_text = ", ".join(missing_fields) if missing_fields else "planning horizon, demands, or costs"

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Problem description:\n{state['user_input']}\n\n"
                f"Missing information: {missing_text}\n\n"
                "Generate targeted questions to obtain the missing information."
            )
        ),
    ]

    response = llm.invoke(messages, config=config)
    questions_text = response.content.strip()

    # Pause execution and surface questions to the user
    # The runtime will return the human's answer here when resumed
    user_answer: str = interrupt(
        {"questions": questions_text, "message": "Please answer the following questions to complete the problem specification."}
    )

    # Merge answer into clarification_answers
    existing_answers = dict(state.get("clarification_answers") or {})
    existing_answers[questions_text] = user_answer

    # Append the Q&A to messages for context
    return {
        "clarification_answers": existing_answers,
        "needs_clarification": False,  # let orchestrator re-evaluate
        "messages": [
            AIMessage(content=questions_text),
            HumanMessage(content=user_answer),
        ],
    }
