from dataclasses import dataclass
from typing import Any
from ortools.sat.python import cp_model


@dataclass
class ScheduledTask:
    job_id: int
    operation: int
    machine: int
    start: int
    end: int
    duration: int


@dataclass
class ScheduleResult:
    status: str
    makespan: int
    tasks: list[ScheduledTask]


def solve_jssp_instance(instance: dict[str, Any], time_limit_sec: float = 10.0) -> ScheduleResult:
    """Solves a Job-Shop Scheduling instance using OR-Tools CP-SAT (minimizing makespan)."""
    model = cp_model.CpModel()
    jobs = instance["jobs"]

    # Horizon (upper bound on completion time): sum of all processing times
    horizon = sum(op["processing_time"] for job in jobs for op in job)
    makespan = model.new_int_var(0, horizon, "makespan")

    # Store task variables per job: job_tasks[job_idx][op_idx]
    job_tasks: list[list[tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar, int, int]]] = []
    machine_to_intervals: dict[int, list[cp_model.IntervalVar]] = {}

    for job_idx, operations in enumerate(jobs):
        ops_vars = []
        for op_idx, op in enumerate(operations):
            machine = int(op["machine"])
            duration = int(op["processing_time"])
            op_num = int(op.get("operation", op_idx + 1))

            start_var = model.new_int_var(0, horizon, f"start_j{job_idx}_o{op_num}")
            end_var = model.new_int_var(0, horizon, f"end_j{job_idx}_o{op_num}")
            interval_var = model.new_interval_var(start_var, duration, end_var, f"iv_j{job_idx}_o{op_num}")

            ops_vars.append((start_var, end_var, interval_var, machine, op_num))
            machine_to_intervals.setdefault(machine, []).append(interval_var)

        job_tasks.append(ops_vars)

    # 1. Precedence constraints within each job
    for ops_vars in job_tasks:
        for i in range(len(ops_vars) - 1):
            _, prev_end, _, _, _ = ops_vars[i]
            next_start, _, _, _, _ = ops_vars[i + 1]
            model.add(next_start >= prev_end)

    # 2. No-overlap constraints on each machine
    for _, intervals in machine_to_intervals.items():
        model.add_no_overlap(intervals)

    # 3. Makespan is >= completion of every job's last operation
    for ops_vars in job_tasks:
        if ops_vars:
            _, last_end, _, _, _ = ops_vars[-1]
            model.add(makespan >= last_end)

    # Objective: minimize makespan
    model.minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_sec
    status_code = solver.solve(model)

    status_name = solver.status_name(status_code)
    tasks: list[ScheduledTask] = []

    if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for job_idx, ops_vars in enumerate(job_tasks):
            for start_var, end_var, _, machine, op_num in ops_vars:
                s_val = int(solver.value(start_var))
                e_val = int(solver.value(end_var))
                tasks.append(
                    ScheduledTask(
                        job_id=job_idx,
                        operation=op_num,
                        machine=machine,
                        start=s_val,
                        end=e_val,
                        duration=e_val - s_val,
                    )
                )
        makespan_val = int(solver.value(makespan))
    else:
        makespan_val = -1

    return ScheduleResult(status=status_name, makespan=makespan_val, tasks=tasks)


if __name__ == "__main__":
    from src.data_loader import load_j2_dataset

    data = load_j2_dataset()
    first_instance = data["instances"][0]
    res = solve_jssp_instance(first_instance, time_limit_sec=5.0)
    print(f"Instance: {first_instance['instance_id']} | Status: {res.status} | Makespan: {res.makespan}")
    print("Sample scheduled tasks (first 5):")
    for t in res.tasks[:5]:
        print(" ", t)