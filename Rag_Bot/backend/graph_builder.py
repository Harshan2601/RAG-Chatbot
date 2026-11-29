from langgraph.graph import StateGraph, END

from graph_state import GraphState
from graph_nodes import (
    history_node,
    rewrite_node,
    retrieve_node,
    rerank_node,
    generate_node,
)


def build_graph():
    """
    Builds and compiles the LangGraph RAG pipeline.

    Flow:
      history → rewrite → retrieve → rerank → generate → END
    """
    workflow = StateGraph(GraphState)

    # --- Nodes ---
    workflow.add_node("history",  history_node)
    workflow.add_node("rewrite",  rewrite_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank",   rerank_node)
    workflow.add_node("generate", generate_node)

    # --- Entry point ---
    workflow.set_entry_point("history")

    # --- Edges ---
    workflow.add_edge("history",  "rewrite")
    workflow.add_edge("rewrite",  "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank",   "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()
