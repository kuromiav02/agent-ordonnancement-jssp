from typing import Any, TypedDict
from langgraph.graph import END, StateGraph
from src.agent.explainer import explain_replan
from src.solver.model import ScheduleResult, solve_jssp_instance
from src.solver.replanner import ReplanResult, replan_with_machine_breakdown


class AgentState(TypedDict):
    instance: dict[str, Any]
    baseline: ScheduleResult | None
    replan: ReplanResult | None
    machine_id: int
    down_start: int
    down_end: int
    current_time: int
    question: str
    explanation: str


def node_solve_baseline(state: AgentState) -> dict[str, Any]:
    if state.get("baseline") is not None:
        return {}
    baseline = solve_jssp_instance(state["instance"], time_limit_sec=5.0)
    return {"baseline": baseline}


def node_replan_breakdown(state: AgentState) -> dict[str, Any]:
    if state.get("replan") is not None:
        return {}
    if "machine_id" not in state:
        return {}
    baseline = state["baseline"]
    assert baseline is not None
    replan = replan_with_machine_breakdown(
        instance=state["instance"],
        baseline=baseline,
        machine_id=state["machine_id"],
        down_start=state["down_start"],
        down_end=state["down_end"],
        current_time=state.get("current_time", 0),
        time_limit_sec=5.0,
    )
    return {"replan": replan}

def node_explain(state: AgentState) -> dict[str, Any]:
    replan = state["replan"]
    assert replan is not None
    text = explain_replan(
        replan=replan,
        user_question=state.get("question", ""),
        baseline=state.get("baseline"),
        instance=state.get("instance"),
    )
    return {"explanation": text}


def build_scheduling_agent():
    graph = StateGraph(AgentState)
    graph.add_node("solve_baseline", node_solve_baseline)
    graph.add_node("replan_breakdown", node_replan_breakdown)
    graph.add_node("explain", node_explain)

    graph.set_entry_point("solve_baseline")
    graph.add_edge("solve_baseline", "replan_breakdown")
    graph.add_edge("replan_breakdown", "explain")
    graph.add_edge("explain", END)

    return graph.compile()


if __name__ == "__main__":
    from src.data_loader import load_j2_dataset

    data = load_j2_dataset()
    inst = data["instances"][0]
    disruptions = inst.get("disruptions", [])
    d = disruptions[0] if disruptions else {"machine_id": 4, "start_time": 98, "duration": 10}

    agent = build_scheduling_agent()
    result = agent.invoke(
        {
            "instance": inst,
            "baseline": None,
            "replan": None,
            "machine_id": int(d["machine_id"]),
            "down_start": int(d["start_time"]),
            "down_end": int(d["start_time"]) + int(d["duration"]),
            "current_time": 0,
            "question": "Why did the makespan increase by +5 and what shifted on Job 0?",
            "explanation": "",
        }
    )
    print("=== AGENT EXPLANATION ===")
    print(result["explanation"])