from langgraph.graph import StateGraph
from langgraph.graph import END

from graph_state import GraphState

from graph_nodes import (
    history_node,
    rewrite_node,
    retrieve_node,
    generate_node
)

def build_graph():

    workflow = StateGraph(
        GraphState
    )

    # Nodes

    workflow.add_node(
        "history",
        history_node
    )

    workflow.add_node(
        "rewrite",
        rewrite_node
    )

    workflow.add_node(
        "retrieve",
        retrieve_node
    )

    # NO RERANK NODE

    workflow.add_node(
        "generate",
        generate_node
    )

    # Entry Point

    workflow.set_entry_point(
        "history"
    )

    # Edges

    workflow.add_edge(
        "history",
        "rewrite"
    )

    workflow.add_edge(
        "rewrite",
        "retrieve"
    )

    workflow.add_edge(
        "retrieve",
        "generate"
    )

    workflow.add_edge(
        "generate",
        END
    )

    return workflow.compile()