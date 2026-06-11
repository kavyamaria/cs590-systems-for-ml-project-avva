"""
LangGraph graph definition for AVVA.

The graph implements:

    analyze → generate_poc → execute ──(success or budget exhausted)──→ finalize
                                  ↑                                          │
                                  └──────── reflect ←──(failure)─────────────┘

Usage:
    from avva.agent.graph import build_graph
    from avva.agent.state import initial_state

    app = build_graph(llm=my_llm_client, telemetry=my_telemetry)
    final_state = app.invoke(initial_state(vuln_report, max_iterations=5))
    print(final_state["verdict"])
"""

import os
from typing import TYPE_CHECKING

from langgraph.graph import END, StateGraph

from avva.agent.nodes import (
    LLMClient,
    finalize,
    make_analyze_node,
    make_execute_node,
    make_generate_poc_node,
    make_reflect_node,
    route_after_execute,
)
from avva.agent.state import AgentState

if TYPE_CHECKING:
    from avva.telemetry import Telemetry


def build_graph(llm: LLMClient, telemetry: "Telemetry | None" = None):
    """
    Compile and return the AVVA LangGraph application.

    Args:
        llm:       Any object satisfying the LLMClient protocol
                   (avva.agent.nodes.LLMClient). The real implementation
                   is avva.llm.client.OpenAIClient (added in M4).
        telemetry: Optional Telemetry instance for structured event logging.
                   If None, no telemetry is emitted.

    Returns:
        A compiled LangGraph CompiledStateGraph ready to call with .invoke().
    """
    workflow = StateGraph(AgentState)

    # ── Nodes ─────────────────────────────────────────────────────────────
    workflow.add_node("analyze", make_analyze_node(llm, telemetry))
    workflow.add_node("generate_poc", make_generate_poc_node(llm, telemetry))
    workflow.add_node("execute", make_execute_node(telemetry))
    workflow.add_node("reflect", make_reflect_node(llm, telemetry))
    workflow.add_node("finalize", finalize)

    # ── Edges ─────────────────────────────────────────────────────────────
    workflow.set_entry_point("analyze")

    workflow.add_edge("analyze", "generate_poc")
    workflow.add_edge("generate_poc", "execute")

    workflow.add_conditional_edges(
        "execute",
        route_after_execute,
        {
            "reflect": "reflect",
            "finalize": "finalize",
        },
    )

    workflow.add_edge("reflect", "execute")
    workflow.add_edge("finalize", END)

    return workflow.compile()


def default_max_iterations() -> int:
    return int(os.getenv("AVVA_MAX_RETRIES", "5"))
