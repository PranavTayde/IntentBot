"""LangGraph StateGraph definition, conditional routing, and compilation."""

from typing import Literal, Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from openai import AsyncAzureOpenAI

from app.graph.nodes import create_graph_nodes
from app.graph.state import ConversationState


def route_entry(
    state: ConversationState,
) -> Literal["greeting", "understand_and_extract"]:
    """Route an empty initial call connect straight to the opening greeting."""
    if not (state.get("latest_user_message") or "").strip() and state.get("turn_count", 0) == 0:
        return "greeting"
    return "understand_and_extract"


def route_after_validation(
    state: ConversationState,
) -> Literal["rag_lookup", "closing", "completion", "respond"]:
    """Deterministic traffic cop deciding the next workflow node from validated state."""
    intent = state.get("intent")
    stage = state.get("stage")

    # 1. Explicit stop, callback request, second decline, or "no thanks" after completion ends the call.
    if (
        state.get("explicit_stop")
        or intent == "CALLBACK_REQUESTED"
        or int(state.get("decline_count", 0)) >= 2
        or (stage == "completed" and intent == "NOT_INTERESTED")
    ):
        return "closing"

    # 2. Customer asking to verify their already-provided details -> answer from state.
    if intent == "RECALL_INFO":
        return "respond"

    # 3. General personal-loan FAQ routes to FAISS RAG before generating a reply.
    if intent == "PERSONAL_LOAN_QUERY":
        return "rag_lookup"

    # 4. First time all required fields are collected cleanly -> confirm details and invite RAG Q&A.
    if (
        stage != "completed"
        and state.get("collection_complete")
        and not state.get("validation_errors")
    ):
        return "completion"

    # 5. Otherwise continue qualifying, handling errors, or asking for the next field.
    return "respond"


def build_conversation_graph(
    client: AsyncAzureOpenAI,
    deployment: str,
    checkpointer: Optional[BaseCheckpointSaver] = None,
):
    """Build and compile the LangGraph StateGraph with session checkpointing."""
    nodes = create_graph_nodes(client, deployment)
    builder = StateGraph(ConversationState)

    for name, node_fn in nodes.items():
        builder.add_node(name, node_fn)

    # Conditional entry: greeting on empty initial call vs NLU on customer speech.
    builder.add_conditional_edges(
        START,
        route_entry,
        {
            "greeting": "greeting",
            "understand_and_extract": "understand_and_extract",
        },
    )

    builder.add_edge("greeting", END)
    builder.add_edge("understand_and_extract", "validate_and_update")

    # Conditional routing after deterministic validation.
    builder.add_conditional_edges(
        "validate_and_update",
        route_after_validation,
        {
            "rag_lookup": "rag_lookup",
            "closing": "closing",
            "completion": "completion",
            "respond": "respond",
        },
    )

    builder.add_edge("rag_lookup", "respond")
    builder.add_edge("respond", END)
    builder.add_edge("completion", END)
    builder.add_edge("closing", END)

    active_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=active_checkpointer)