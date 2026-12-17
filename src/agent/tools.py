import json
from typing import Any
from langchain_core.tools import tool
from src.solver.model import ScheduleResult
from src.solver.replanner import ReplanResult, replan_with_machine_breakdown


def build_scheduling_tools(
   replan: ReplanResult,
    baseline: ScheduleResult | None = None,
    instance: dict[str, Any] | None = None,
) -> list[Any]:
    """Builds interactive tools bound to the current replanning result."""

    @tool
    def get_replan_kpis() -> str:
        """Returns overall replanning KPIs: status, makespan before/after/delta, nervousness, tardiness, solve time, and disruption summary."""
        payload = {
            "status": replan.status,
            "old_makespan": replan.old_makespan,
            "new_makespan": replan.new_makespan,
            "makespan_delta": replan.makespan_delta,
            "total_changed_tasks": len(replan.changed_tasks),
            "nervousness_pct": replan.nervousness_pct,
            "avg_start_shift": replan.avg_start_shift,
            "total_tardiness": replan.total_tardiness,
            "objective_weights": replan.objective_weights,
            "disruption_summary": replan.disruption_summary,
        }
        return json.dumps(payload, ensure_ascii=False)

    @tool
    def get_machine_schedule(machine_id: int) -> str:
        """Returns all scheduled tasks on a given machine in the replanned schedule, ordered by start time."""
        tasks_on_machine = [
            {
                "job_id": t.job_id,
                "operation": t.operation,
                "machine": t.machine,
                "start": t.start,
                "end": t.end,
                "duration": t.duration,
            }
            for t in replan.new_tasks
            if t.machine == int(machine_id)
        ]
        tasks_on_machine.sort(key=lambda item: (item["start"], item["job_id"], item["operation"]))
        return json.dumps(
            {"machine_id": int(machine_id), "tasks": tasks_on_machine},
            ensure_ascii=False,
        )

    @tool
    def get_job_impact(job_id: int) -> str:
        """Returns all replanned tasks and any start/end shifts for a specific job_id."""
        job_tasks = [
            {
                "operation": t.operation,
                "machine": t.machine,
                "start": t.start,
                "end": t.end,
                "duration": t.duration,
            }
            for t in replan.new_tasks
            if t.job_id == int(job_id)
        ]
        job_tasks.sort(key=lambda item: item["operation"])

        job_changes = [
            {
                "operation": c.operation,
                "machine": c.machine,
                "old_start": c.old_start,
                "old_end": c.old_end,
                "new_start": c.new_start,
                "new_end": c.new_end,
                "end_delta": c.end_delta,
            }
            for c in replan.changed_tasks
            if c.job_id == int(job_id)
        ]

        baseline_tasks = []
        if baseline is not None:
            baseline_tasks = [
                {
                    "operation": t.operation,
                    "machine": t.machine,
                    "start": t.start,
                    "end": t.end,
                    "duration": t.duration,
                }
                for t in baseline.tasks
                if t.job_id == int(job_id)
            ]
            baseline_tasks.sort(key=lambda item: item["operation"])

        return json.dumps(
            {
                "job_id": int(job_id),
                "new_tasks": job_tasks,
                "baseline_tasks": baseline_tasks,
                "changes": job_changes,
            },
            ensure_ascii=False,
        )

    @tool
    def list_top_shifts(limit: int = 10) -> str:
        """Returns the largest task shifts sorted by absolute start shift then end delta."""
        safe_limit = max(1, min(50, int(limit)))
        ranked = sorted(
            replan.changed_tasks,
            key=lambda c: (abs(c.new_start - c.old_start), abs(c.end_delta)),
            reverse=True,
        )[:safe_limit]
        items = [
            {
                "job_id": c.job_id,
                "operation": c.operation,
                "machine": c.machine,
                "old_start": c.old_start,
                "old_end": c.old_end,
                "new_start": c.new_start,
                "new_end": c.new_end,
                "start_shift": c.new_start - c.old_start,
                "end_delta": c.end_delta,
            }
            for c in ranked
        ]
        return json.dumps({"count": len(items), "shifts": items}, ensure_ascii=False)

    @tool
    def simulate_machine_restart(machine_id: int, new_restart_time: int) -> str:
        """Simulates a what-if scenario where a machine restarts at new_restart_time, returning new KPIs and deltas vs the current replan."""
        if instance is None or baseline is None:
            return json.dumps(
                {"error": "Instance or baseline unavailable for what-if simulation."},
                ensure_ascii=False,
            )

        summary = replan.disruption_summary or {}
        weights = replan.objective_weights or {
            "w_makespan": 1.0,
            "w_tardiness": 1.0,
            "w_nervousness": 0.2,
        }
        current_time = int(summary.get("current_time", 0))

        # Determine breakdown start time: reuse down_start if same machine breakdown, else current_time
        if (
            summary.get("event_type") == "machine_breakdown"
            and int(summary.get("machine_id", -1)) == int(machine_id)
        ):
            down_start = int(summary.get("down_start", current_time))
        else:
            down_start = current_time

        down_end = max(down_start, int(new_restart_time))

        sim_res = replan_with_machine_breakdown(
            instance=instance,
            baseline=baseline,
            machine_id=int(machine_id),
            down_start=down_start,
            down_end=down_end,
            current_time=current_time,
            time_limit_sec=5.0,
            w_makespan=float(weights.get("w_makespan", 1.0)),
            w_tardiness=float(weights.get("w_tardiness", 1.0)),
            w_nervousness=float(weights.get("w_nervousness", 0.2)),
        )

        payload = {
            "scenario": "what_if_machine_restart",
            "machine_id": int(machine_id),
            "down_start": down_start,
            "simulated_restart_time": down_end,
            "solver_status": sim_res.status,
            "baseline_makespan": baseline.makespan,
            "current_replan_makespan": replan.new_makespan,
            "simulated_makespan": sim_res.new_makespan,
            "delta_vs_current_replan": sim_res.new_makespan - replan.new_makespan,
            "delta_vs_baseline": sim_res.makespan_delta,
            "current_changed_tasks": len(replan.changed_tasks),
            "simulated_changed_tasks": len(sim_res.changed_tasks),
            "simulated_nervousness_pct": sim_res.nervousness_pct,
            "simulated_total_tardiness": sim_res.total_tardiness,
        }
        return json.dumps(payload, ensure_ascii=False)

    return [
        get_replan_kpis,
        get_machine_schedule,
        get_job_impact,
        list_top_shifts,
        simulate_machine_restart,
    ]