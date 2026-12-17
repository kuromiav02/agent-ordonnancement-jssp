from dataclasses import dataclass
import time
from typing import Any
from ortools.sat.python import cp_model
from src.solver.model import ScheduleResult, ScheduledTask


@dataclass
class TaskChange:
    job_id: int
    operation: int
    machine: int
    old_start: int
    old_end: int
    new_start: int
    new_end: int
    end_delta: int


@dataclass
class ReplanResult:
    status: str
    old_makespan: int
    new_makespan: int
    makespan_delta: int
    new_tasks: list[ScheduledTask]
    changed_tasks: list[TaskChange]
    disruption_summary: dict[str, Any]
    solve_time_sec: float = 0.0
    nervousness_pct: float = 0.0
    avg_start_shift: float = 0.0
    total_tardiness: int = 0
    objective_weights: dict[str, float] | None = None


def _compute_job_due_dates(jobs: list[list[dict[str, Any]]], slack_factor: float = 1.25) -> list[int]:
    """Computes a deterministic due date per job when none is provided in the instance."""
    due_dates: list[int] = []
    for operations in jobs:
        job_work = sum(int(op["processing_time"]) for op in operations)
        due_dates.append(max(1, int(round(job_work * slack_factor))))
    return due_dates


def replan_with_machine_breakdown(
    instance: dict[str, Any],
    baseline: ScheduleResult,
    machine_id: int,
    down_start: int,
    down_end: int,
    current_time: int = 0,
    time_limit_sec: float = 10.0,
    w_makespan: float = 1.0,
    w_tardiness: float = 1.0,
    w_nervousness: float = 0.2,
    slack_factor: float = 1.25,
) -> ReplanResult:
    """Re-solves the JSSP instance with a configurable multi-criteria CP-SAT objective."""
    model = cp_model.CpModel()
    jobs = instance["jobs"]

    breakdown_duration = max(0, down_end - down_start)
    horizon = (
        sum(int(op["processing_time"]) for job in jobs for op in job)
        + breakdown_duration
        + max(0, down_end)
    )
    makespan = model.new_int_var(0, horizon, "makespan")

    baseline_map: dict[tuple[int, int], ScheduledTask] = {
        (t.job_id, t.operation): t for t in baseline.tasks
    }

    job_tasks: list[list[tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar, int, int]]] = []
    machine_to_intervals: dict[int, list[cp_model.IntervalVar]] = {}
    shift_vars: list[cp_model.IntVar] = []

    for job_idx, operations in enumerate(jobs):
        ops_vars = []
        for op_idx, op in enumerate(operations):
            machine = int(op["machine"])
            duration = int(op["processing_time"])
            op_num = int(op.get("operation", op_idx + 1))

            start_var = model.new_int_var(0, horizon, f"start_j{job_idx}_o{op_num}")
            end_var = model.new_int_var(0, horizon, f"end_j{job_idx}_o{op_num}")
            interval_var = model.new_interval_var(
                start_var, duration, end_var, f"iv_j{job_idx}_o{op_num}"
            )

            base_task = baseline_map.get((job_idx, op_num))
            if base_task is not None:
                if base_task.end <= current_time:
                    model.add(start_var == base_task.start)
                    model.add(end_var == base_task.end)

                # Linearized |start_var - base_task.start| for nervousness penalty
                abs_shift = model.new_int_var(0, horizon, f"shift_j{job_idx}_o{op_num}")
                model.add(abs_shift >= start_var - base_task.start)
                model.add(abs_shift >= base_task.start - start_var)
                shift_vars.append(abs_shift)

            ops_vars.append((start_var, end_var, interval_var, machine, op_num))
            machine_to_intervals.setdefault(machine, []).append(interval_var)

        job_tasks.append(ops_vars)

    # 1. Precedence within each job
    for ops_vars in job_tasks:
        for i in range(len(ops_vars) - 1):
            _, prev_end, _, _, _ = ops_vars[i]
            next_start, _, _, _, _ = ops_vars[i + 1]
            model.add(next_start >= prev_end)

    # 2. Fixed breakdown interval on the affected machine
    if breakdown_duration > 0 and down_end > down_start:
        down_start_var = model.new_constant(down_start)
        down_interval = model.new_interval_var(
            down_start_var,
            breakdown_duration,
            model.new_constant(down_end),
            f"breakdown_m{machine_id}_{down_start}_{down_end}",
        )
        machine_to_intervals.setdefault(machine_id, []).append(down_interval)

    # 3. No-overlap per machine
    for _, intervals in machine_to_intervals.items():
        model.add_no_overlap(intervals)

    # 4. Makespan & Tardiness per job
    due_dates = _compute_job_due_dates(jobs, slack_factor=slack_factor)
    tardiness_vars: list[cp_model.IntVar] = []

    for job_idx, ops_vars in enumerate(job_tasks):
        if ops_vars:
            _, last_end, _, _, _ = ops_vars[-1]
            model.add(makespan >= last_end)

            tard_var = model.new_int_var(0, horizon, f"tard_j{job_idx}")
            model.add(tard_var >= last_end - due_dates[job_idx])
            tardiness_vars.append(tard_var)

    # Scale float weights to integers for CP-SAT linear objective
    scale = 100
    wm = int(round(max(0.0, w_makespan) * scale))
    wt = int(round(max(0.0, w_tardiness) * scale))
    wn = int(round(max(0.0, w_nervousness) * scale))

    obj_expr = wm * makespan
    if wt > 0 and tardiness_vars:
        obj_expr += wt * sum(tardiness_vars)
    if wn > 0 and shift_vars:
        obj_expr += wn * sum(shift_vars)

    model.minimize(obj_expr)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_sec
    solver.parameters.num_search_workers = 2
    t0 = time.perf_counter()
    status_code = solver.solve(model)
    solve_time_sec = round(time.perf_counter() - t0, 3)
    status_name = solver.status_name(status_code)

    new_tasks: list[ScheduledTask] = []
    changed_tasks: list[TaskChange] = []
    new_makespan = -1
    total_tardiness = 0

    if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        new_makespan = int(solver.value(makespan))
        total_tardiness = int(sum(solver.value(v) for v in tardiness_vars))

        for job_idx, ops_vars in enumerate(job_tasks):
            for start_var, end_var, _, machine, op_num in ops_vars:
                s_val = int(solver.value(start_var))
                e_val = int(solver.value(end_var))
                task = ScheduledTask(
                    job_id=job_idx,
                    operation=op_num,
                    machine=machine,
                    start=s_val,
                    end=e_val,
                    duration=e_val - s_val,
                )
                new_tasks.append(task)

                base_task = baseline_map.get((job_idx, op_num))
                if base_task is not None and (
                    base_task.start != s_val or base_task.end != e_val
                ):
                    changed_tasks.append(
                        TaskChange(
                            job_id=job_idx,
                            operation=op_num,
                            machine=machine,
                            old_start=base_task.start,
                            old_end=base_task.end,
                            new_start=s_val,
                            new_end=e_val,
                            end_delta=e_val - base_task.end,
                        )
                    )

    total_tasks = max(1, len(new_tasks))
    nervousness_pct = round((len(changed_tasks) / total_tasks) * 100.0, 1)
    avg_start_shift = (
        round(sum(abs(c.new_start - c.old_start) for c in changed_tasks) / len(changed_tasks), 1)
        if changed_tasks
        else 0.0
    )

    weights_dict = {
        "w_makespan": float(w_makespan),
        "w_tardiness": float(w_tardiness),
        "w_nervousness": float(w_nervousness),
    }

    disruption_summary = {
        "event_type": "machine_breakdown",
        "machine_id": machine_id,
        "down_start": down_start,
        "down_end": down_end,
        "current_time": current_time,
        "num_changed_tasks": len(changed_tasks),
        "solve_time_sec": solve_time_sec,
        "nervousness_pct": nervousness_pct,
        "avg_start_shift": avg_start_shift,
        "total_tardiness": total_tardiness,
        "objective_weights": weights_dict,
    }

    return ReplanResult(
        status=status_name,
        old_makespan=baseline.makespan,
        new_makespan=new_makespan,
        makespan_delta=(new_makespan - baseline.makespan) if new_makespan != -1 else -1,
        new_tasks=new_tasks,
        changed_tasks=changed_tasks,
        disruption_summary=disruption_summary,
        solve_time_sec=solve_time_sec,
        nervousness_pct=nervousness_pct,
        avg_start_shift=avg_start_shift,
        total_tardiness=total_tardiness,
        objective_weights=weights_dict,
    )
def replan_with_rush_order(
    instance: dict[str, Any],
    baseline: ScheduleResult,
    rush_operations: list[dict[str, int]],
    arrival_time: int = 0,
    current_time: int = 0,
    rush_due_date: int | None = None,
    rush_tardiness_multiplier: float = 2.0,
    time_limit_sec: float = 10.0,
    w_makespan: float = 1.0,
    w_tardiness: float = 1.0,
    w_nervousness: float = 0.2,
    slack_factor: float = 1.25,
) -> ReplanResult:
    """Re-solves the JSSP instance by inserting an urgent rush job at index len(jobs)."""
    model = cp_model.CpModel()
    jobs = instance["jobs"]
    rush_job_idx = len(jobs)
    release_time = max(0, int(current_time), int(arrival_time))

    valid_rush_ops = [
        {"machine": int(op["machine"]), "processing_time": max(1, int(op["processing_time"]))}
        for op in rush_operations
        if int(op.get("processing_time", 0)) > 0
    ]

    rush_work = sum(op["processing_time"] for op in valid_rush_ops)
    horizon = (
        sum(int(op["processing_time"]) for job in jobs for op in job)
        + rush_work
        + release_time
        + 10
    )
    makespan = model.new_int_var(0, horizon, "makespan")

    baseline_map: dict[tuple[int, int], ScheduledTask] = {
        (t.job_id, t.operation): t for t in baseline.tasks
    }

    job_tasks: list[list[tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar, int, int]]] = []
    machine_to_intervals: dict[int, list[cp_model.IntervalVar]] = {}
    shift_vars: list[cp_model.IntVar] = []

    # 1. Existing jobs: temporal coherence freeze rule + linearized nervousness
    for job_idx, operations in enumerate(jobs):
        ops_vars = []
        for op_idx, op in enumerate(operations):
            machine = int(op["machine"])
            duration = int(op["processing_time"])
            op_num = int(op.get("operation", op_idx + 1))

            start_var = model.new_int_var(0, horizon, f"start_j{job_idx}_o{op_num}")
            end_var = model.new_int_var(0, horizon, f"end_j{job_idx}_o{op_num}")
            interval_var = model.new_interval_var(
                start_var, duration, end_var, f"iv_j{job_idx}_o{op_num}"
            )

            base_task = baseline_map.get((job_idx, op_num))
            if base_task is not None:
                if base_task.end <= current_time:
                    model.add(start_var == base_task.start)
                    model.add(end_var == base_task.end)

                abs_shift = model.new_int_var(0, horizon, f"shift_j{job_idx}_o{op_num}")
                model.add(abs_shift >= start_var - base_task.start)
                model.add(abs_shift >= base_task.start - start_var)
                shift_vars.append(abs_shift)

            ops_vars.append((start_var, end_var, interval_var, machine, op_num))
            machine_to_intervals.setdefault(machine, []).append(interval_var)

        job_tasks.append(ops_vars)

    # 2. Rush job operations (available from release_time = max(current_time, arrival_time))
    rush_ops_vars: list[tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar, int, int]] = []
    for op_idx, op in enumerate(valid_rush_ops):
        machine = op["machine"]
        duration = op["processing_time"]
        op_num = op_idx + 1

        start_var = model.new_int_var(release_time, horizon, f"start_j{rush_job_idx}_o{op_num}")
        end_var = model.new_int_var(release_time, horizon, f"end_j{rush_job_idx}_o{op_num}")
        interval_var = model.new_interval_var(
            start_var, duration, end_var, f"iv_j{rush_job_idx}_o{op_num}"
        )
        if op_idx == 0:
            model.add(start_var >= release_time)

        rush_ops_vars.append((start_var, end_var, interval_var, machine, op_num))
        machine_to_intervals.setdefault(machine, []).append(interval_var)

    # 3. Precedence within each existing job and within the rush job
    for ops_vars in job_tasks:
        for i in range(len(ops_vars) - 1):
            _, prev_end, _, _, _ = ops_vars[i]
            next_start, _, _, _, _ = ops_vars[i + 1]
            model.add(next_start >= prev_end)

    for i in range(len(rush_ops_vars) - 1):
        _, prev_end, _, _, _ = rush_ops_vars[i]
        next_start, _, _, _, _ = rush_ops_vars[i + 1]
        model.add(next_start >= prev_end)

    # 4. No-overlap per machine
    for _, intervals in machine_to_intervals.items():
        model.add_no_overlap(intervals)

    # 5. Makespan & Tardiness (existing jobs + rush job)
    due_dates = _compute_job_due_dates(jobs, slack_factor=slack_factor)
    tardiness_terms: list[tuple[cp_model.IntVar, float]] = []

    for job_idx, ops_vars in enumerate(job_tasks):
        if ops_vars:
            _, last_end, _, _, _ = ops_vars[-1]
            model.add(makespan >= last_end)

            tard_var = model.new_int_var(0, horizon, f"tard_j{job_idx}")
            model.add(tard_var >= last_end - due_dates[job_idx])
            tardiness_terms.append((tard_var, 1.0))

    rush_due = (
        int(rush_due_date)
        if rush_due_date is not None
        else max(release_time + 1, int(round(release_time + rush_work * slack_factor)))
    )
    rush_tard_var: cp_model.IntVar | None = None
    if rush_ops_vars:
        _, rush_last_end, _, _, _ = rush_ops_vars[-1]
        model.add(makespan >= rush_last_end)

        rush_tard_var = model.new_int_var(0, horizon, f"tard_j{rush_job_idx}")
        model.add(rush_tard_var >= rush_last_end - rush_due)
        tardiness_terms.append((rush_tard_var, max(0.1, float(rush_tardiness_multiplier))))

    # 6. Multi-criteria objective
    scale = 100
    wm = int(round(max(0.0, w_makespan) * scale))
    wt = int(round(max(0.0, w_tardiness) * scale))
    wn = int(round(max(0.0, w_nervousness) * scale))

    obj_expr = wm * makespan
    if wt > 0 and tardiness_terms:
        for t_var, mult in tardiness_terms:
            obj_expr += int(round(wt * mult)) * t_var
    if wn > 0 and shift_vars:
        obj_expr += wn * sum(shift_vars)

    model.minimize(obj_expr)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_sec
    solver.parameters.num_search_workers = 2
    t0 = time.perf_counter()
    status_code = solver.solve(model)
    solve_time_sec = round(time.perf_counter() - t0, 3)
    status_name = solver.status_name(status_code)

    new_tasks: list[ScheduledTask] = []
    changed_tasks: list[TaskChange] = []
    new_makespan = -1
    total_tardiness = 0
    rush_tardiness = 0

    if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        new_makespan = int(solver.value(makespan))
        total_tardiness = int(sum(solver.value(v) for v, _ in tardiness_terms))
        if rush_tard_var is not None:
            rush_tardiness = int(solver.value(rush_tard_var))

        for job_idx, ops_vars in enumerate(job_tasks):
            for start_var, end_var, _, machine, op_num in ops_vars:
                s_val = int(solver.value(start_var))
                e_val = int(solver.value(end_var))
                new_tasks.append(
                    ScheduledTask(
                        job_id=job_idx,
                        operation=op_num,
                        machine=machine,
                        start=s_val,
                        end=e_val,
                        duration=e_val - s_val,
                    )
                )

                base_task = baseline_map.get((job_idx, op_num))
                if base_task is not None and (
                    base_task.start != s_val or base_task.end != e_val
                ):
                    changed_tasks.append(
                        TaskChange(
                            job_id=job_idx,
                            operation=op_num,
                            machine=machine,
                            old_start=base_task.start,
                            old_end=base_task.end,
                            new_start=s_val,
                            new_end=e_val,
                            end_delta=e_val - base_task.end,
                        )
                    )

        for start_var, end_var, _, machine, op_num in rush_ops_vars:
            s_val = int(solver.value(start_var))
            e_val = int(solver.value(end_var))
            new_tasks.append(
                ScheduledTask(
                    job_id=rush_job_idx,
                    operation=op_num,
                    machine=machine,
                    start=s_val,
                    end=e_val,
                    duration=e_val - s_val,
                )
            )

    total_tasks = max(1, len(new_tasks))
    nervousness_pct = round((len(changed_tasks) / total_tasks) * 100.0, 1)
    avg_start_shift = (
        round(sum(abs(c.new_start - c.old_start) for c in changed_tasks) / len(changed_tasks), 1)
        if changed_tasks
        else 0.0
    )

    weights_dict = {
        "w_makespan": float(w_makespan),
        "w_tardiness": float(w_tardiness),
        "w_nervousness": float(w_nervousness),
    }

    disruption_summary = {
        "event_type": "rush_order",
        "rush_job_id": rush_job_idx,
        "arrival_time": arrival_time,
        "release_time": release_time,
        "rush_due_date": rush_due,
        "rush_tardiness": rush_tardiness,
        "num_rush_ops": len(valid_rush_ops),
        "current_time": current_time,
        "num_changed_tasks": len(changed_tasks),
        "solve_time_sec": solve_time_sec,
        "nervousness_pct": nervousness_pct,
        "avg_start_shift": avg_start_shift,
        "total_tardiness": total_tardiness,
        "objective_weights": weights_dict,
    }

    return ReplanResult(
        status=status_name,
        old_makespan=baseline.makespan,
        new_makespan=new_makespan,
        makespan_delta=(new_makespan - baseline.makespan) if new_makespan != -1 else -1,
        new_tasks=new_tasks,
        changed_tasks=changed_tasks,
        disruption_summary=disruption_summary,
        solve_time_sec=solve_time_sec,
        nervousness_pct=nervousness_pct,
        avg_start_shift=avg_start_shift,
        total_tardiness=total_tardiness,
        objective_weights=weights_dict,
    )