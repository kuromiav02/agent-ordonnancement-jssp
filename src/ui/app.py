import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.explainer import explain_replan
from src.agent.graph import build_scheduling_agent
from src.data_loader import load_j2_dataset
from src.solver.model import ScheduleResult, ScheduledTask, solve_jssp_instance
from src.solver.replanner import (
    ReplanResult,
    replan_with_machine_breakdown,
    replan_with_rush_order,
)

st.set_page_config(page_title="Agent d'Ordonnancement de Production", layout="wide")
st.title("Agent d'Ordonnancement de Production Intelligent")
st.caption("Optimisation sous contraintes (OR-Tools CP-SAT) + Replanification + Agent LangGraph & LLM local")


@st.cache_data(show_spinner=False)
def cached_baseline_solve(instance_key: str, _instance: dict, time_limit: float) -> ScheduleResult:
    return solve_jssp_instance(_instance, time_limit_sec=time_limit)


def tasks_to_df(tasks: list[ScheduledTask], schedule_label: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Schedule": schedule_label,
                "Job": f"Job {t.job_id}",
                "Operation": f"Op {t.operation}",
                "Machine": f"Machine {t.machine}",
                "Start": t.start,
                "End": t.end,
                "Duration": t.duration,
                "Label": f"J{t.job_id}-O{t.operation}",
            }
            for t in tasks
        ]
    )

def plot_gantt(df: pd.DataFrame, title: str):
    if df.empty:
        st.info("Aucune tâche à afficher.")
        return

    # Tri numérique des jobs (Job 0, Job 1, ..., Job 14) pour garder un ordre propre
    unique_jobs = sorted(
        df["Job"].unique(),
        key=lambda j: int(str(j).replace("Job ", "")) if str(j).replace("Job ", "").isdigit() else 0,
    )
    palette = (
        px.colors.qualitative.Dark24
        + px.colors.qualitative.Light24
        + px.colors.qualitative.Alphabet
    )
    color_map = {job: palette[idx % len(palette)] for idx, job in enumerate(unique_jobs)}

    fig = px.timeline(
        df.assign(
            Start_dt=pd.to_datetime(df["Start"], unit="m", origin="2026-01-01"),
            Finish_dt=pd.to_datetime(df["End"], unit="m", origin="2026-01-01"),
        ),
        x_start="Start_dt",
        x_end="Finish_dt",
        y="Machine",
        color="Job",
        color_discrete_map=color_map,
        category_orders={"Job": unique_jobs},
        hover_data=["Operation", "Start", "End", "Duration"],
        title=title,
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=460, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig, use_container_width=True)



dataset = load_j2_dataset()
instances = dataset.get("instances", [])
instance_ids = [inst.get("instance_id", f"inst_{i}") for i, inst in enumerate(instances)]
with st.sidebar:
    st.header("Paramètres de Simulation")
    selected_idx = st.selectbox(
        "Instance REALM-Bench (J2.json)",
        options=range(len(instances)),
        format_func=lambda i: f"{instance_ids[i]} ({instances[i]['num_jobs']}J / {instances[i]['num_machines']}M)",
    )
    inst = instances[selected_idx]
    time_limit = st.slider("Limite temps solveur (sec)", min_value=1.0, max_value=20.0, value=5.0, step=1.0)

    default_disruptions = inst.get("disruptions", [])
    d0 = default_disruptions[0] if default_disruptions else {"machine_id": 4, "start_time": 98, "duration": 10}

    ARBITRATION_PRESETS: dict[str, tuple[float, float, float]] = {
        "Équilibré": (1.0, 1.0, 0.2),
        "Makespan prioritaire": (3.0, 0.5, 0.2),
        "Ponctualité prioritaire": (0.5, 3.0, 0.2),
        "Stabilité prioritaire": (0.5, 0.5, 2.0),
    }

    if "w_makespan" not in st.session_state:
        st.session_state["w_makespan"] = 1.0
    if "w_tardiness" not in st.session_state:
        st.session_state["w_tardiness"] = 1.0
    if "w_nervousness" not in st.session_state:
        st.session_state["w_nervousness"] = 0.2
    if "last_preset" not in st.session_state:
        st.session_state["last_preset"] = "Équilibré"

    st.subheader("Arbitrage Multi-Critères")
    selected_preset = st.selectbox(
        "Profil d'arbitrage",
        options=list(ARBITRATION_PRESETS.keys()),
        index=list(ARBITRATION_PRESETS.keys()).index(st.session_state["last_preset"]),
    )

    if selected_preset != st.session_state["last_preset"]:
        wm, wt, wn = ARBITRATION_PRESETS[selected_preset]
        st.session_state["w_makespan"] = wm
        st.session_state["w_tardiness"] = wt
        st.session_state["w_nervousness"] = wn
        st.session_state["last_preset"] = selected_preset

    w_makespan = st.slider(
        "Poids Makespan (w_makespan)",
        min_value=0.0,
        max_value=5.0,
        step=0.1,
        key="w_makespan",
    )
    w_tardiness = st.slider(
        "Poids Retard (w_tardiness)",
        min_value=0.0,
        max_value=5.0,
        step=0.1,
        key="w_tardiness",
    )
    w_nervousness = st.slider(
        "Poids Nervosité (w_nervousness)",
        min_value=0.0,
        max_value=5.0,
        step=0.1,
        key="w_nervousness",
    )

    st.subheader("Type d'Aléa")
    disruption_type = st.radio(
        "Scénario à simuler",
        options=["Panne Machine", "Ordre Urgent (Rush Order)"],
        horizontal=True,
    )
    current_time = st.number_input("Instant courant (min)", min_value=0, max_value=5000, value=0, step=1)

    if disruption_type == "Panne Machine":
        machine_id = st.number_input("Machine ID", min_value=0, max_value=100, value=int(d0.get("machine_id", 4)), step=1)
        down_start = st.number_input("Début panne (min)", min_value=0, max_value=5000, value=int(d0.get("start_time", 98)), step=1)
        down_end = st.number_input(
            "Fin panne (min)",
            min_value=1,
            max_value=5000,
            value=int(d0.get("start_time", 98)) + int(d0.get("duration", 10)),
            step=1,
        )
    else:
        num_machines = max(1, int(inst.get("num_machines", 5)))
        arrival_time = st.number_input("Arrivée ordre urgent (min)", min_value=0, max_value=5000, value=int(current_time), step=1)
        rush_m1 = st.number_input("Op 1 — Machine ID", min_value=0, max_value=max(0, num_machines - 1), value=0, step=1)
        rush_d1 = st.number_input("Op 1 — Durée (min)", min_value=1, max_value=1000, value=15, step=1)
        rush_m2 = st.number_input("Op 2 — Machine ID", min_value=0, max_value=max(0, num_machines - 1), value=min(1, num_machines - 1), step=1)
        rush_d2 = st.number_input("Op 2 — Durée (min)", min_value=1, max_value=1000, value=20, step=1)
        rush_due_input = st.number_input("Échéance souhaitée (0 = auto)", min_value=0, max_value=10000, value=0, step=1)

    st.subheader("Fonction Objectif (Poids)")
    w_makespan = st.slider("Poids Makespan", min_value=0.0, max_value=5.0, value=1.0, step=0.5)
    w_tardiness = st.slider("Poids Retards (Tardiness)", min_value=0.0, max_value=5.0, value=1.0, step=0.5)
    w_nervousness = st.slider("Poids Stabilité / Nervousness", min_value=0.0, max_value=2.0, value=0.2, step=0.1)

    question = st.text_area(
        "Question au chef d'atelier / Agent",
        value="Pourquoi le makespan a-t-il changé et quels sont les principaux arbitrages ?",
    )
    run_btn = st.button("Calculer & Replanifier avec l'Agent", type="primary", use_container_width=True)

if run_btn:
    with st.spinner("Résolution du planning initial, replanification et génération de l'explication..."):
        baseline = cached_baseline_solve(
            str(inst.get("instance_id", selected_idx)),
            inst,
            float(time_limit),
        )
        if disruption_type == "Panne Machine":
            replan: ReplanResult = replan_with_machine_breakdown(
                instance=inst,
                baseline=baseline,
                machine_id=int(machine_id),
                down_start=int(down_start),
                down_end=int(down_end),
                current_time=int(current_time),
                time_limit_sec=float(time_limit),
                w_makespan=float(w_makespan),
                w_tardiness=float(w_tardiness),
                w_nervousness=float(w_nervousness),
            )
            agent_payload = {
                "instance": inst,
                "baseline": baseline,
                "replan": replan,
                "machine_id": int(machine_id),
                "down_start": int(down_start),
                "down_end": int(down_end),
                "current_time": int(current_time),
                "question": question,
                "explanation": "",
            }
        else:
            rush_ops = [
                {"machine": int(rush_m1), "processing_time": int(rush_d1)},
                {"machine": int(rush_m2), "processing_time": int(rush_d2)},
            ]
            replan = replan_with_rush_order(
                instance=inst,
                baseline=baseline,
                rush_operations=rush_ops,
                arrival_time=int(arrival_time),
                current_time=int(current_time),
                rush_due_date=(int(rush_due_input) if int(rush_due_input) > 0 else None),
                time_limit_sec=float(time_limit),
                w_makespan=float(w_makespan),
                w_tardiness=float(w_tardiness),
                w_nervousness=float(w_nervousness),
            )
            agent_payload = {
                "instance": inst,
                "baseline": baseline,
                "replan": replan,
                "current_time": int(current_time),
                "question": question,
                "explanation": "",
            }

        agent = build_scheduling_agent()
        agent_out = agent.invoke(agent_payload)
        st.session_state["sim_data"] = {
            "baseline": baseline,
            "replan": replan,
            "explanation": agent_out["explanation"],
        }
def compute_late_jobs_count(instance: dict, rep_result: ReplanResult) -> int:
    """Compte le nombre de jobs dont la fin dépasse l'échéance (due_date) sur le planning replanifié."""
    due_dates: dict[int, float] = {}
    raw_jobs = instance.get("jobs", [])

    iterable_jobs = (
        list(raw_jobs.items()) if isinstance(raw_jobs, dict) else list(enumerate(raw_jobs))
    )

    for fallback_idx, job_item in iterable_jobs:
        if isinstance(job_item, dict):
            jid = int(job_item.get("job_id", job_item.get("id", fallback_idx)))
            if "due_date" in job_item and job_item["due_date"] is not None:
                due_dates[jid] = float(job_item["due_date"])
                continue
            ops = job_item.get("operations", [])
        elif isinstance(job_item, list):
            jid = int(fallback_idx)
            ops = job_item
        else:
            continue

        total_proc = 0.0
        for op in ops:
            if isinstance(op, dict):
                total_proc += float(op.get("duration", op.get("proc_time", op.get("time", 0))))
            elif isinstance(op, (list, tuple)) and len(op) >= 2:
                total_proc += float(op[1])
            elif isinstance(op, (int, float)):
                total_proc += float(op)
        due_dates[jid] = 1.25 * total_proc

    tasks = (
        getattr(rep_result, "new_tasks", None)
        or getattr(rep_result, "scheduled_tasks", None)
        or getattr(rep_result, "tasks", None)
        or []
    )
    job_end_times: dict[int, float] = {}
    for t in tasks:
        if isinstance(t, dict):
            jid = int(t.get("job_id", -1))
            end_val = float(t.get("end", 0))
        else:
            jid = int(getattr(t, "job_id"))
            end_val = float(getattr(t, "end"))
        if jid >= 0 and (jid not in job_end_times or end_val > job_end_times[jid]):
            job_end_times[jid] = end_val

    if not job_end_times:
        return 0

    return sum(
        1
        for jid, end_t in job_end_times.items()
        if jid in due_dates and end_t > due_dates[jid] + 1e-6
    )

if "sim_data" in st.session_state:
    sim = st.session_state["sim_data"]
    base_res: ScheduleResult = sim["baseline"]
    rep_res: ReplanResult = sim["replan"]

    solver_status = getattr(rep_res, "status", "UNKNOWN")
    if solver_status == "OPTIMAL":
        st.success(
            "Statut solveur : **OPTIMAL** — Solution optimale garantie sous les contraintes actuelles."
        )
    elif solver_status == "FEASIBLE":
        st.warning(
            "Statut solveur : **FEASIBLE** — Meilleure solution faisable trouvée dans la limite de temps "
            "(l'optimalité globale n'est pas encore prouvée)."
        )
    else:
        st.info(f"Statut solveur : **{solver_status}**.")

    late_jobs_count = compute_late_jobs_count(inst, rep_res)

    row1_c1, row1_c2, row1_c3, row1_c4 = st.columns(4)
    row1_c1.metric("Makespan Initial", base_res.makespan)
    row1_c2.metric("Makespan Replanifié", rep_res.new_makespan, delta=rep_res.makespan_delta)
    row1_c3.metric("Retard Total", f"{rep_res.total_tardiness} min")
    row1_c4.metric("Jobs en retard", late_jobs_count)

    row2_c1, row2_c2, row2_c3, row2_c4 = st.columns(4)
    row2_c1.metric("Tâches Modifiées", len(rep_res.changed_tasks))
    row2_c2.metric("Nervousness", f"{rep_res.nervousness_pct}%")
    row2_c3.metric("Décalage Moyen", f"{rep_res.avg_start_shift} min")
    row2_c4.metric("Temps Solveur", f"{rep_res.solve_time_sec} s")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Gantt Replanifié", "Gantt Initial", "Tâches Modifiées", "Explication Agent LLM"]
    )

    with tab1:
        plot_gantt(tasks_to_df(rep_res.new_tasks, "Replanifié"), f"Planning Replanifié — {inst['instance_id']}")

    with tab2:
        plot_gantt(tasks_to_df(base_res.tasks, "Initial"), f"Planning Initial — {inst['instance_id']}")

    with tab3:
        if rep_res.changed_tasks:
            changes_df = pd.DataFrame(
                [
                    {
                        "Job": ch.job_id,
                        "Operation": ch.operation,
                        "Machine": ch.machine,
                        "Old Start": ch.old_start,
                        "Old End": ch.old_end,
                        "New Start": ch.new_start,
                        "New End": ch.new_end,
                        "End Delta": ch.end_delta,
                    }
                    for ch in rep_res.changed_tasks
                ]
            )
            st.dataframe(changes_df, use_container_width=True)
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                job_filter = st.selectbox(
                    "Filtrer par Job",
                    options=["Tous"] + sorted(changes_df["Job"].unique().tolist()),
                    key="filter_job_changes",
                )
            with col_f2:
                mach_filter = st.selectbox(
                    "Filtrer par Machine",
                    options=["Toutes"] + sorted(changes_df["Machine"].unique().tolist()),
                    key="filter_mach_changes",
                )
            filtered_df = changes_df.copy()
            if job_filter != "Tous":
                filtered_df = filtered_df[filtered_df["Job"] == job_filter]
            if mach_filter != "Toutes":
                filtered_df = filtered_df[filtered_df["Machine"] == mach_filter]
            if job_filter != "Tous" or mach_filter != "Toutes":
                st.dataframe(filtered_df, use_container_width=True)
        else:
            st.info("Aucune tâche modifiée.")

    with tab4:
        st.markdown("### Réponse de l'Agent")
        st.write(sim["explanation"])
        st.divider()
        st.markdown("#### Questions interactives (avec outils d'inspection)")
        follow_up_q = st.text_input(
            "Poser une question ciblée (ex. machine, job, plus gros décalages)",
            key="followup_question",
            placeholder="Ex: Quelles tâches ont été modifiées sur la machine 4 et quel est l'impact sur le Job 0 ?",
        )
        if st.button("Interroger l'Agent", key="ask_followup_btn"):
            if follow_up_q.strip():
                with st.spinner("Consultation des outils d'ordonnancement..."):
                    tool_answer = explain_replan(
                        replan=rep_res,
                        user_question=follow_up_q.strip(),
                        baseline=base_res,
                        instance=inst,
                    )
                st.markdown("**Réponse ciblée :**")
                st.write(tool_answer)
            else:
                st.warning("Saisis une question avant de lancer l'agent.")
else:
    st.info("Configure les paramètres dans la barre latérale à gauche puis clique sur **Calculer & Replanifier avec l'Agent**.")