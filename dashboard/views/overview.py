"""Project overview and frozen headline results."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..services.data import unique_attempt_counts
from ..services.scientific import completed_outcomes
from .common import page_heading


def render(ctx: dict) -> None:
    page_heading("Multi-Objective Graph Partitioning", "A frozen-results research dashboard for graph partitioning with GraphSAGE and reinforcement learning.")
    st.markdown(
        """
        This project assigns every graph node to one of **two partitions** while limiting
        partition load and reducing the weight of edges crossing between partitions.
        The primary learned method is **GraphSAGE-DQN**. Saved results below come from the
        frozen Phase 5E artifacts; this dashboard does not train or tune models.
        """
    )
    try:
        results = ctx["cohort"]("test")
        completed = completed_outcomes(results)
        sage = completed.loc[completed.method_key == "graphsage_dqn"]
        by_seed = sage.groupby("training_seed").common_objective.mean()
        mean_j = float(by_seed.mean())
        sd_seed = float(by_seed.std(ddof=1))
        feasible = float(sage.feasible.mean())
        feasible_count = int(sage.feasible.sum())
        exact_frame = ctx["table"]("optimality-summary.csv")
        exact_sage = exact_frame.loc[exact_frame.method_key == "graphsage_dqn"]
        exact_rate = float(pd.to_numeric(exact_sage.optimal_solution_rate_all_expected, errors="coerce").mean())
        exact_matches = int(pd.to_numeric(exact_sage.optimal_feasible_matches, errors="coerce").sum())
        exact_expected = int(pd.to_numeric(exact_sage.expected_method_evaluations, errors="coerce").sum())
        method_meta = ctx["summary"].get("method_comparison", {}).get("graphsage_dqn", {})
        official_random = method_meta.get("improvement_over_random_percent")
        st.subheader("Frozen GraphSAGE-DQN results")
        cards = st.columns(3)
        cards[0].metric("Held-out common J", f"{mean_j:.6f}", help="Mean of the five training-seed means across the 225 test graphs.")
        cards[1].metric("Sample SD across seeds", f"{sd_seed:.6f}", help="Sample standard deviation of five seed-level graph means.")
        cards[2].metric("Feasibility", f"{feasible:.0%}", help=f"{feasible_count:,} completed feasible results; denominator {len(sage):,}.")
        cards = st.columns(2)
        cards[0].metric("Exact optimal matches", f"{exact_rate:.2%}", help=f"{exact_matches} / {exact_expected} expected method evaluations.")
        cards[1].metric("Official matched gain vs Random", f"{official_random:.2f}%" if official_random is not None else "Unavailable", help="Stored Phase 5E matched aggregation definition; not ratio of aggregate means.")
        st.caption("Feasibility indicates constraint satisfaction; exact optimality and classification accuracy are different measures.")
    except Exception as error:
        st.warning(f"Headline results are unavailable: {error}")

    st.subheader("Problem and evaluation")
    left, right = st.columns(2)
    with left:
        st.markdown("**Common evaluation objective**")
        st.latex(r"J = 0.5\,\mathrm{cut\_ratio} + 0.5\,\mathrm{imbalance} + 10\,\mathrm{normalized\_violation}")
        st.markdown("The core suite uses unit node loads and unit edge weights. Capacity and nonempty-partition constraints define feasibility.")
    with right:
        protocol = ctx.get("protocol", {})
        st.markdown("**Frozen evaluation identity**")
        st.code(ctx.get("protocol_sha256", "Unavailable"), language="text")
        st.write("Graph families: ER, BA, SBM · Training sizes: 20, 50, 100 nodes · Training seeds: 11, 22, 33, 44, 55")
    st.subheader("Scientific context")
    comparison = ctx["summary"].get("method_comparison", {})
    primary = comparison.get("graphsage_dqn", {})
    st.info(
        "The primary GraphSAGE-DQN result is feasible on the frozen test cohort. "
        "The stored Phase 5E comparison reports stronger mean objective for GraphSAGE imitation "
        "and Kernighan–Lin, and a slightly lower objective for MLP-DQN. The dashboard preserves "
        "those outcomes and does not describe the primary model as the best method."
    )
    metis = ctx["summary"].get("metis_status", {})
    st.write(f"**METIS:** {'available' if metis.get('available') else 'backend unavailable'} — unavailable attempts are not treated as infeasible assignments.")
    st.write("**Limitations:** five learned training seeds; one external SNAP graph case study; no claim of broad real-world generalization; held-out cohorts were evaluated once under frozen protocols.")
    matrix = ctx["matrix"]()
    counts = unique_attempt_counts(matrix)
    registry = ctx["registry"]()
    st.subheader("Phase 5E artifact counts")
    count_cols = st.columns(4)
    count_cols[0].metric("Evaluation groups", f"{counts['evaluation_groups']:,}")
    count_cols[1].metric("Unique outcome attempts", f"{counts['unique_attempts']:,}")
    count_cols[2].metric("Unique frozen checkpoints", str(registry.get("unique_evaluation_checkpoint_count", "Unavailable")))
    count_cols[3].metric("Selection records", str(len(registry.get("selections", []))))
    st.caption("Expanded rows in the method-specific CSVs include aliases. They are useful for method views but are not independent additional attempts.")
    with st.expander("Primary architecture"):
        st.markdown("""
        ```text
        Graph topology + 6 per-node features
                    │
          GraphSAGE (2 mean layers, 64 hidden)
                    │ current-node embedding (64)
                    ├── shared decision features (8)
                    ▼
             action head → 2 raw Q-values
                    │ valid-action mask
                    ▼
         sequential two-way partition assignment
        ```
        """)
