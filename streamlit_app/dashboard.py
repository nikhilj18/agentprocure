# streamlit_app/dashboard.py
# ─────────────────────────────────────────────────────────────
# The SINGLE source of truth for the AgentProcure dashboard body
# (Task 1.13). Both entry points import render():
#   * app.py       — no auth (render() with defaults)
#   * app_auth.py  — login gate, then render(role=..., auth_user=...)
# so a UI change is made in exactly one place.
#
# Role gating: viewers get read-only access (no "Run Full Analysis",
# no AVL writes); admin/buyer get full access. When called without a
# role (app.py), everything is enabled.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

from modules.module1_classifier import classify_bom
from modules.module2_supplier   import build_supplier_metrics, cluster_suppliers, rank_suppliers_for_part
from modules.module4_risk       import build_supplier_features, train_svm_classifier
from modules.module5_optimizer  import generate_pareto_scenarios, pareto_frontier

_NAV = ["📤 Upload BOM", "🏷️ Classification", "🏆 Suppliers",
        "💰 Cost Analysis", "⚠️ Risk Assessment", "✅ Recommendations",
        "🤖 Ask AgentProcure", "🔮 What-If", "📋 AVL Manager"]


_DEMO = os.getenv("DEMO_MODE", "").strip().lower() in ("1", "true", "yes")


@st.cache_resource
def _ensure_demo_data():
    """On a fresh (server-less) deploy the SQLite fixture is empty — seed it
    once, seeded so it's deterministic. Cached so it runs a single time."""
    from database.db_connect import get_backend, run_query
    if get_backend() != "sqlite":
        return False
    try:
        n = int(run_query("SELECT COUNT(*) AS n FROM component_master")["n"].iloc[0])
    except Exception:
        n = 0
    if n == 0:
        from synthetic_data import generate_data as gd
        parts = gd.generate_components()
        sup = gd.generate_suppliers()
        gd.generate_avl(parts, sup)
        gd.generate_po_history(parts, sup)
    return True


def render(role="admin", configure=True, auth_user=None):
    """Render the full dashboard. `role` gates write actions; `configure`
    controls whether st.set_page_config is called here (app_auth calls it
    itself before the login screen); `auth_user` adds a signed-in sidebar."""
    _can_run = role in (None, "admin", "buyer")
    _can_edit = role in (None, "admin", "buyer")
    if _DEMO:
        _can_edit = False          # read-only public demo: no AVL writes

    if configure:
        st.set_page_config(page_title="AgentProcure", page_icon="🔧",
                           layout="wide", initial_sidebar_state="expanded")

    _ensure_demo_data()            # self-seed the fixture on a fresh deploy

    # ── Sidebar ───────────────────────────────────────────────
    st.sidebar.title("🔧 AgentProcure")
    st.sidebar.caption("Procurement Decision Intelligence")
    if _DEMO:
        st.sidebar.info("🌐 Public read-only demo — AVL editing disabled.")
    if auth_user:
        badge = {'admin': '🔴 Admin', 'buyer': '🟡 Buyer',
                 'viewer': '🟢 Viewer'}.get(role, '⚪')
        st.sidebar.markdown(f"**{auth_user}**")
        st.sidebar.caption(f"Role: {badge}")
        if st.sidebar.button("Sign Out"):
            st.session_state.logged_in = False
            st.session_state.username = None
            st.session_state.role = None
            st.session_state.name = None
            st.rerun()
    st.sidebar.divider()
    page = st.sidebar.radio("Navigate", _NAV, index=0)
    st.sidebar.divider()
    st.sidebar.caption("Built with Random Forest · TOPSIS · ARIMA · SVM")

    # ── Session state (persists across pages) ─────────────────
    for _k in ['bom_df', 'classified', 'importance', 'scenarios', 'metrics_df',
               'features_df', 'svm_model', 'svm_scaler', 'svm_fcols', 'frontier',
               'whatif_cands']:
        if _k not in st.session_state:
            st.session_state[_k] = None

    def risk_colour(score):
        if score >= 60: return "🔴"
        if score >= 30: return "🟡"
        return "🟢"

    if not _can_run:
        st.info("👁️ Read-only role — analysis and AVL editing are disabled.")

    if page == "📤 Upload BOM":
        st.title("📤 Upload Bill of Materials")
        st.markdown("Upload a CSV file with your BOM. The system will validate, "
                    "classify, and generate sourcing recommendations.")

        col1, col2 = st.columns([2, 1])

        with col1:
            uploaded = st.file_uploader(
                "Choose a BOM CSV file",
                type=['csv'],
                help="CSV must contain columns: part_no, quantity_required"
            )

            if uploaded:
                try:
                    bom_df = pd.read_csv(uploaded)
                    required_cols = {'part_no', 'quantity_required'}
                    if not required_cols.issubset(bom_df.columns):
                        st.error(f"CSV must contain: {required_cols}")
                    else:
                        st.session_state.bom_df = bom_df
                        st.success(f"✅ BOM loaded — {len(bom_df)} line items")
                        st.dataframe(bom_df, use_container_width=True)
                except Exception as e:
                    st.error(f"Error reading file: {e}")

        with col2:
            st.markdown("### Or use Sample BOM")
            if st.button("📋 Load Sample BOM", use_container_width=True):
                sample = pd.DataFrame([
                    {'part_no': 'RES-0402-10K',   'quantity_required': 5000},
                    {'part_no': 'CAP-0402-100N',  'quantity_required': 8000},
                    {'part_no': 'IGBT-G4PC50W',   'quantity_required': 200},
                    {'part_no': 'IC-MCU-STM32',   'quantity_required': 300},
                    {'part_no': 'ASM-XFMR-LVCT', 'quantity_required': 100},
                    {'part_no': 'ASM-INV-1KW',    'quantity_required': 50},
                    {'part_no': 'MAG-CORE-ETD39', 'quantity_required': 500},
                    {'part_no': 'MOSFET-IRF540',  'quantity_required': 400},
                ])
                st.session_state.bom_df = sample
                st.success("✅ Sample BOM loaded!")
                st.dataframe(sample, use_container_width=True)

            st.markdown("### CSV Format")
            st.code("part_no,quantity_required\nRES-0402-10K,5000\nIGBT-G4PC50W,200", language='csv')

        if st.session_state.bom_df is not None:
            st.divider()
            if _can_run and st.button("🚀 Run Full Analysis", type="primary", use_container_width=True):
                with st.spinner("Running classification, supplier scoring, cost analysis, risk assessment..."):
                    try:
                        classified, importance, accuracy = classify_bom(st.session_state.bom_df)
                        st.session_state.classified = classified
                        st.session_state.importance = importance

                        metrics_df, _, _ = cluster_suppliers(build_supplier_metrics())
                        st.session_state.metrics_df = metrics_df

                        features_df = build_supplier_features()
                        svm, scaler, _, fcols = train_svm_classifier(features_df)
                        st.session_state.features_df = features_df
                        st.session_state.svm_model   = svm
                        st.session_state.svm_scaler  = scaler
                        st.session_state.svm_fcols   = fcols

                        scenarios = generate_pareto_scenarios(classified)
                        st.session_state.scenarios = scenarios

                        # MILP cost-vs-risk Pareto frontier (Stage 2.4).
                        st.session_state.frontier = pareto_frontier(
                            classified, concentration_cap=0.5)

                        st.success("✅ Analysis complete! Navigate to the pages on the left.")
                    except Exception as e:
                        st.error(f"Analysis error: {e}")
                        st.exception(e)

    # ══════════════════════════════════════════════
    # PAGE 2 — CLASSIFICATION
    # ══════════════════════════════════════════════
    elif page == "🏷️ Classification":
        st.title("🏷️ BOM Classification")

        if st.session_state.classified is None:
            st.warning("Please upload a BOM and run analysis first.")
            st.stop()

        df = st.session_state.classified

        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        valid = df[df['validation_status'] == 'Valid']
        col1.metric("Total Parts",    len(df))
        col2.metric("Valid Parts",    len(valid))
        col3.metric("Invalid Parts",  len(df) - len(valid))
        col4.metric("RF Accuracy",    f"{df['rf_confidence'].mean():.0%}")

        st.divider()

        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.subheader("Classification Results")
            display_df = df[['part_no','component_class','rf_confidence',
                             'sourcing_trigger','category','unit_cost_avg',
                             'validation_status']].copy()
            display_df['rf_confidence'] = display_df['rf_confidence'].apply(lambda x: f"{x:.0%}")

            def highlight_class(val):
                colours = {'Commodity':'background-color:#d4edda',
                           'Critical': 'background-color:#fff3cd',
                           'Custom':   'background-color:#cce5ff'}
                return colours.get(val, '')

            st.dataframe(
                display_df.style.map(highlight_class, subset=['component_class']),
                use_container_width=True, height=350
            )

        with col_right:
            st.subheader("Class Distribution")
            class_counts = valid['component_class'].value_counts()
            fig = px.pie(
                values=class_counts.values,
                names=class_counts.index,
                color_discrete_map={
                    'Commodity':'#28a745','Critical':'#ffc107','Custom':'#007bff'}
            )
            fig.update_layout(height=300, margin=dict(t=20,b=20))
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("🌲 Feature Importance — What Drives Classification")
        imp = st.session_state.importance
        fig2 = px.bar(
            imp, x='importance', y='feature', orientation='h',
            color='importance', color_continuous_scale='Greens',
            labels={'importance':'Importance Score','feature':'Feature'}
        )
        fig2.update_layout(height=300, margin=dict(t=20,b=20),
                           yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig2, use_container_width=True)

        # ── SHAP per-part explanation (Stage 2.3) ──
        st.divider()
        st.subheader("🔎 Why was this part classified this way? (SHAP)")
        valid_parts = valid['part_no'].tolist()
        pick = st.selectbox("Part", valid_parts, key='shap_part')
        if pick:
            from modules.explain import explain_classification
            reasons = explain_classification(pick, k=3)
            pcls = df[df['part_no'] == pick]['component_class'].iloc[0]
            st.caption(f"Predicted class: **{pcls}** — top drivers:")
            for r in reasons:
                arrow = "⬆️" if r['direction'] == 'increases' else "⬇️"
                st.markdown(
                    f"- {arrow} **{r['feature']}** "
                    f"(SHAP {r['shap_value']:+.3f})")

    # ══════════════════════════════════════════════
    # PAGE 3 — SUPPLIERS
    # ══════════════════════════════════════════════
    elif page == "🏆 Suppliers":
        st.title("🏆 Supplier Intelligence")

        if st.session_state.metrics_df is None:
            st.warning("Please run analysis first.")
            st.stop()

        metrics = st.session_state.metrics_df

        # Supplier performance table
        st.subheader("Supplier Performance Tiers (K-Means Clustering)")
        display = metrics[['supplier_name','country','otif_rate',
                            'quality_rate','avg_lead_time_days',
                            'order_count','performance_tier','iso_certified']].copy()
        display['otif_rate']         = display['otif_rate'].apply(lambda x: f"{x:.0%}")
        display['quality_rate']      = display['quality_rate'].apply(lambda x: f"{x:.0%}")
        display['avg_lead_time_days']= display['avg_lead_time_days'].apply(lambda x: f"{x:.0f}d")
        display['iso_certified']     = display['iso_certified'].apply(lambda x: "✅" if x else "❌")
        st.dataframe(display, use_container_width=True, height=400)

        st.divider()

        # TOPSIS rankings for selected part
        st.subheader("TOPSIS Supplier Ranking")
        classified = st.session_state.classified
        if classified is not None:
            valid_parts = classified[classified['validation_status']=='Valid']['part_no'].tolist()
            selected    = st.selectbox("Select a part to see supplier ranking:", valid_parts)

            if selected:
                row = classified[classified['part_no']==selected].iloc[0]
                cls = row['component_class']
                st.caption(f"Component class: **{cls}** — weights optimised for {cls}")

                top3 = rank_suppliers_for_part(selected, cls, metrics)
                if not top3.empty:
                    cols = ['supplier_name','country','topsis_score',
                            'otif_rate','quality_rate','avg_lead_time_days']
                    display3 = top3[cols].copy()
                    display3['otif_rate']    = display3['otif_rate'].apply(lambda x: f"{x:.0%}")
                    display3['quality_rate'] = display3['quality_rate'].apply(lambda x: f"{x:.0%}")
                    display3['avg_lead_time_days'] = display3['avg_lead_time_days'].apply(lambda x: f"{x:.0f}d")
                    st.dataframe(display3, use_container_width=True)

                    fig = px.bar(
                        top3, x='supplier_name', y='topsis_score',
                        color='topsis_score', color_continuous_scale='Blues',
                        title=f"TOPSIS Scores — {selected} ({cls})"
                    )
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)

    # ══════════════════════════════════════════════
    # PAGE 4 — COST ANALYSIS
    # ══════════════════════════════════════════════
    elif page == "💰 Cost Analysis":
        st.title("💰 Cost Analysis + ARIMA Forecasting")

        if st.session_state.scenarios is None:
            st.warning("Please run analysis first.")
            st.stop()

        balanced_recs = st.session_state.scenarios['balanced']['recommendations']
        df = pd.DataFrame(balanced_recs)

        # Anomaly summary
        anomalies = df[df['is_price_anomaly'] == True]
        col1, col2, col3 = st.columns(3)
        col1.metric("Total BOM Value",   f"${df['line_value'].sum():,.2f}")
        col2.metric("Price Anomalies",   len(anomalies), delta=f"{len(anomalies)} flagged")
        col3.metric("Avg Landed Cost",   f"${df['landed_cost'].mean():.4f}")

        st.divider()

        st.subheader("Landed Cost Breakdown")
        cost_display = df[['part_no','recommended_supplier','landed_cost',
                            'line_value','is_price_anomaly','anomaly_flag']].copy()
        cost_display['is_price_anomaly'] = cost_display['is_price_anomaly'].apply(
            lambda x: "⚠️ YES" if x else "✅ OK")
        cost_display['line_value']  = cost_display['line_value'].apply(lambda x: f"${x:,.2f}")
        cost_display['landed_cost'] = cost_display['landed_cost'].apply(lambda x: f"${x:.4f}")
        st.dataframe(cost_display, use_container_width=True)

        st.divider()
        st.subheader("BOM Value by Part")
        fig = px.bar(
            df.sort_values('line_value', ascending=True),
            x='line_value', y='part_no', orientation='h',
            color='component_class',
            color_discrete_map={'Commodity':'#28a745','Critical':'#ffc107','Custom':'#007bff'},
            labels={'line_value':'Total Line Value ($)','part_no':'Part Number'}
        )
        fig.update_layout(height=400, margin=dict(t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)

        # ── ARIMA price forecast with 95% prediction interval (Task 1.4) ──
        st.divider()
        st.subheader("📈 Commodity Price Forecast — 95% Prediction Interval")
        from modules.module3_cost import get_price_history_blended, forecast_price_arima
        fc_part = st.selectbox("Select a part to forecast its price path:",
                               df['part_no'].tolist(), key='cost_forecast_part')
        if fc_part:
            hist, fred_used = get_price_history_blended(fc_part)
            if hist is None or hist.empty:
                st.info("No price history available for this part.")
            else:
                price_col = 'blended_price' if 'blended_price' in hist.columns else 'avg_price'
                series = hist[price_col].astype(float).tolist()
                steps = 3
                point, lower, upper = forecast_price_arima(series, steps=steps)

                hist_x = list(pd.to_datetime(hist['month']))
                future_x = [hist_x[-1] + pd.DateOffset(months=i) for i in range(1, steps + 1)]

                fig_fc = go.Figure()
                fig_fc.add_trace(go.Scatter(
                    x=hist_x, y=series, mode='lines+markers', name='History',
                    line=dict(color='#007bff')))
                # 95% band: upper then lower filled to it
                fig_fc.add_trace(go.Scatter(
                    x=future_x, y=upper, mode='lines', name='95% upper',
                    line=dict(width=0), showlegend=False))
                fig_fc.add_trace(go.Scatter(
                    x=future_x, y=lower, mode='lines', name='95% interval',
                    line=dict(width=0), fill='tonexty',
                    fillcolor='rgba(40,167,69,0.20)'))
                fig_fc.add_trace(go.Scatter(
                    x=future_x, y=point, mode='lines+markers', name='Forecast',
                    line=dict(color='#28a745', dash='dash')))
                fig_fc.update_layout(
                    height=360, margin=dict(t=20, b=20),
                    xaxis_title='Month', yaxis_title='Price',
                    legend=dict(orientation='h', yanchor='bottom', y=1.02))
                st.plotly_chart(fig_fc, use_container_width=True)
                src = "FRED-calibrated blended price" if fred_used else "PO-history price"
                st.caption(f"Source: {src}. Forecast via ARIMA (auto-selected order); "
                           f"shaded band is the 95% prediction interval.")

    # ══════════════════════════════════════════════
    # PAGE 5 — RISK ASSESSMENT
    # ══════════════════════════════════════════════
    elif page == "⚠️ Risk Assessment":
        st.title("⚠️ Risk Assessment")

        if st.session_state.scenarios is None:
            st.warning("Please run analysis first.")
            st.stop()

        balanced_recs = st.session_state.scenarios['balanced']['recommendations']
        df = pd.DataFrame(balanced_recs)

        # Risk summary metrics
        high_risk = df[df['risk_score'] >= 60]
        med_risk  = df[(df['risk_score'] >= 30) & (df['risk_score'] < 60)]
        low_risk  = df[df['risk_score'] < 30]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Avg Risk Score", f"{df['risk_score'].mean():.1f}/100")
        col2.metric("🔴 High Risk",   len(high_risk))
        col3.metric("🟡 Medium Risk", len(med_risk))
        col4.metric("🟢 Low Risk",    len(low_risk))

        st.divider()

        # Risk heatmap
        st.subheader("Risk Heatmap")
        fig = px.bar(
            df.sort_values('risk_score', ascending=True),
            x='risk_score', y='part_no', orientation='h',
            color='risk_score',
            color_continuous_scale=[[0,'green'],[0.4,'yellow'],[0.7,'red'],[1,'darkred']],
            range_color=[0, 100],
            labels={'risk_score':'Risk Score (0-100)','part_no':'Part Number'},
            text='risk_score'
        )
        fig.update_layout(height=400, margin=dict(t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # Risk flags detail
        st.subheader("Risk Flags Detail")
        st.caption("The 0–100 score is a transparent weighted composite of real "
                   "PO-history signals (single-source HHI, OTIF, lead-time "
                   "variance, price volatility, country risk, quality); the "
                   "flags below are its top contributors.")
        for _, row in df.sort_values('risk_score', ascending=False).iterrows():
            icon = risk_colour(row['risk_score'])
            with st.expander(f"{icon} {row['part_no']} — Score: {row['risk_score']}/100 "
                             f"| Supplier: {row['recommended_supplier']}"):
                for flag in row['risk_flags']:
                    st.markdown(f"- `{flag}`")

    # ══════════════════════════════════════════════
    # PAGE 6 — RECOMMENDATIONS
    # ══════════════════════════════════════════════
    elif page == "✅ Recommendations":
        st.title("✅ Sourcing Recommendations")

        if st.session_state.scenarios is None:
            st.warning("Please run analysis first.")
            st.stop()

        # Scenario selector
        scenario_choice = st.radio(
            "Select scenario:",
            ["balanced", "lowest_cost", "lowest_risk"],
            horizontal=True,
            format_func=lambda x: {
                'balanced':    '⚖️ Balanced (Default)',
                'lowest_cost': '💰 Lowest Cost',
                'lowest_risk': '🛡️ Lowest Risk'
            }[x]
        )

        data = st.session_state.scenarios[scenario_choice]
        recs = data['recommendations']
        df   = pd.DataFrame(recs)

        # Summary
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total BOM Value",  f"${data['total_value']:,.2f}")
        col2.metric("Avg Risk Score",   f"{data['avg_risk']:.1f}/100")
        col3.metric("Parts Sourced",    len(recs))
        col4.metric("Swaps Performed",  len(data['swap_log']))

        st.divider()

        # Pareto comparison
        st.subheader("📊 Scenario Comparison")
        scenarios = st.session_state.scenarios
        comp_df = pd.DataFrame([
            {'Scenario': k,
             'Total Value ($)': v['total_value'],
             'Avg Risk': v['avg_risk']}
            for k, v in scenarios.items()
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # MILP cost-vs-risk Pareto frontier (Stage 2.4).
        frontier = st.session_state.get('frontier')
        if frontier:
            st.subheader("📈 Cost vs Risk — MILP Pareto Frontier")
            fdf = pd.DataFrame(frontier)
            fig_p = px.line(
                fdf.sort_values('total_cost'), x='total_cost', y='avg_risk',
                markers=True, hover_data=['weight'],
                labels={'total_cost': 'Total landed cost ($)',
                        'avg_risk': 'Average risk (0-100)'},
                title="Each point is a provably-feasible MILP solution "
                      "(one supplier/part, ≤50% concentration cap)")
            fig_p.update_traces(line_color='#007bff')
            fig_p.update_layout(height=360, margin=dict(t=40, b=20))
            st.plotly_chart(fig_p, use_container_width=True)
            st.caption("The three named scenarios above are points on this "
                       "trade-off curve — swept by the cost/risk weight.")

        st.divider()

        # Main recommendation table
        st.subheader(f"Recommendation Table — {scenario_choice.replace('_',' ').title()}")
        for _, row in df.sort_values('risk_score', ascending=False).iterrows():
            icon = risk_colour(row['risk_score'])
            anom = " ⚠️ Price Anomaly" if row.get('is_price_anomaly') else ""
            with st.expander(
                f"{icon} {row['part_no']} → {row['recommended_supplier']} "
                f"| Risk: {row['risk_score']}/100 "
                f"| Landed: ${row['landed_cost']:.4f}{anom}"
            ):
                c1, c2, c3 = st.columns(3)
                c1.metric("TOPSIS Score",   f"{row['topsis_score']:.4f}")
                c2.metric("Landed Cost",    f"${row['landed_cost']:.4f}")
                c3.metric("Risk Score",     f"{row['risk_score']}/100")

                st.markdown(f"**Backup Supplier:** {row.get('backup_supplier','N/A')}")
                st.markdown("**Risk Flags:**")
                for flag in row['risk_flags']:
                    st.markdown(f"  - `{flag}`")

                if row.get('swap_log'):
                    st.markdown("**Rebalancing Actions:**")
                    for s in row['swap_log']:
                        st.info(s)

        # Swap log
        if data['swap_log']:
            st.divider()
            st.subheader("📋 Portfolio Rebalancing Log")
            for entry in data['swap_log']:
                st.warning(entry)

        # Export
        st.divider()
        st.subheader("📥 Export")
        export_cols = ['part_no','component_class','recommended_supplier',
                       'topsis_score','landed_cost','line_value',
                       'risk_score','backup_supplier']
        export_df = df[export_cols].copy()
        csv = export_df.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Recommendations CSV",
            data=csv,
            file_name=f"agentprocure_{scenario_choice}.csv",
            mime='text/csv',
            use_container_width=True
        )

    # ══════════════════════════════════════════════
    # PAGE 7 — ASK AGENTPROCURE (Stage 2.5 orchestrator)
    # ══════════════════════════════════════════════
    elif page == "🤖 Ask AgentProcure":
        st.title("🤖 Ask AgentProcure")
        st.caption("A Claude-driven agent that calls the five analytics modules "
                   "as tools and returns a recommendation citing the exact numbers.")
        if st.session_state.bom_df is None:
            st.warning("Please load a BOM first (Upload BOM page).")
            st.stop()

        bom = st.session_state.bom_df[['part_no', 'quantity_required']]\
            .to_dict('records')
        goal = st.text_area(
            "Your goal (natural language)",
            placeholder="e.g. Source this at lowest risk, or: what happens if our "
                        "copper supplier is suspended?",
            height=80)

        if not os.getenv("ANTHROPIC_API_KEY"):
            st.info("🔑 Set `ANTHROPIC_API_KEY` (see `.env.example`) to run the "
                    "agent live. The tool layer and grounded loop are implemented "
                    "and unit-tested; only the Claude call needs a key.")

        if st.button("Ask", type="primary", disabled=not os.getenv("ANTHROPIC_API_KEY")):
            from agent.orchestrator import ask_agentprocure
            with st.spinner("Agent is planning and calling tools..."):
                try:
                    res = ask_agentprocure(goal, bom)
                except Exception as e:
                    st.error(f"Agent error: {e}")
                    st.stop()
            st.markdown(res["answer"] or "_(no answer)_")
            if res["ungrounded_figures"]:
                st.warning("⚠️ Figures not traced to a tool result: "
                           + ", ".join(res["ungrounded_figures"]))
            else:
                st.success("✅ Every quantitative claim traces to a tool result.")
            st.caption(f"{len(res['tool_calls'])} tool call(s) · {res['turns']} turn(s) "
                       f"· model {res['model']}")
            with st.expander("🔧 Tool calls"):
                for c in res["tool_calls"]:
                    st.markdown(f"**{c['name']}** ← `{c['args']}`")
                    st.json(c["result"])

    # ══════════════════════════════════════════════
    # PAGE 8 — WHAT-IF SIMULATION (Stage 2.6)
    # ══════════════════════════════════════════════
    elif page == "🔮 What-If":
        st.title("🔮 What-If Simulation")
        if st.session_state.classified is None:
            st.warning("Please run analysis first.")
            st.stop()
        classified = st.session_state.classified

        from modules.module5_optimizer import build_cost_risk_candidates
        from modules.whatif import run_scenario
        if st.session_state.get('whatif_cands') is None:
            with st.spinner("Building cost/risk candidate matrix..."):
                st.session_state.whatif_cands = build_cost_risk_candidates(classified)
        cands = st.session_state.whatif_cands

        metrics = st.session_state.metrics_df
        st.markdown("Perturb the sourcing problem and re-optimize (MILP). "
                    "Deltas are vs the balanced baseline plan.")
        kind = st.radio("Scenario", ["Suspend a supplier",
                                     "Commodity price shock",
                                     "Demand surge on a part"], horizontal=True)

        params, run_kind = {}, None
        if kind == "Suspend a supplier":
            run_kind = "suspend_supplier"
            names = metrics[['supplier_id', 'supplier_name']].drop_duplicates()
            opts = {f"{r['supplier_name']} (#{int(r['supplier_id'])})": int(r['supplier_id'])
                    for _, r in names.iterrows()}
            sel = st.selectbox("Supplier to suspend", list(opts))
            params = {"supplier_id": opts[sel]}
        elif kind == "Commodity price shock":
            run_kind = "commodity_shock"
            from modules.module3_cost import COMMODITY_SERIES
            c = st.selectbox("Commodity", list(COMMODITY_SERIES))
            pct = st.slider("Price change", -0.5, 1.0, 0.25, 0.05)
            params = {"commodity": c, "pct": pct}
        else:
            run_kind = "demand_surge"
            vp = classified[classified['validation_status'] == 'Valid']['part_no'].tolist()
            p = st.selectbox("Part", vp)
            factor = st.slider("Demand multiplier", 0.5, 5.0, 2.0, 0.5)
            params = {"part_no": p, "factor": factor}

        if st.button("▶️ Run scenario", type="primary"):
            with st.spinner("Re-optimizing..."):
                res = run_scenario(classified, run_kind, cands=cands, **params)
            d = res['delta']
            st.subheader(f"Result — {res['scenario']}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total cost", f"${d['cost_after']:,.0f}",
                      delta=f"{d['cost_delta']:+,.0f}", delta_color="inverse")
            c2.metric("Avg risk", f"{d['risk_after']:.1f}",
                      delta=f"{d['risk_delta']:+.1f}", delta_color="inverse")
            c3.metric("Suppliers changed", len(d['changed_suppliers']))
            if d['changed_suppliers']:
                st.markdown("**Re-sourced lines:**")
                st.dataframe(pd.DataFrame(d['changed_suppliers']),
                             use_container_width=True, hide_index=True)
            else:
                st.info("No supplier changes — the plan absorbed the shock via cost only.")

    elif page == "📋 AVL Manager":
        from database.db_connect import run_query, run_insert
        from datetime import date

        st.title("📋 AVL Manager — Approved Vendor List")
        st.caption("Add, suspend, or update supplier qualifications in real time.")

        @st.cache_data(ttl=30)
        def load_avl():
            return run_query("""
                SELECT a.avl_id, a.part_no, c.description, c.component_class,
                       s.supplier_name, s.country, s.region,
                       a.qualification_status, a.qualified_date, a.supplier_id
                FROM approved_vendor_list a
                JOIN component_master c ON a.part_no = c.part_no
                JOIN supplier_master  s ON a.supplier_id = s.supplier_id
                ORDER BY a.part_no, a.qualification_status
            """)

        @st.cache_data(ttl=60)
        def load_parts_avl():
            return run_query("SELECT part_no, description, component_class FROM component_master ORDER BY part_no")

        @st.cache_data(ttl=60)
        def load_suppliers_avl():
            return run_query("SELECT supplier_id, supplier_name, country FROM supplier_master WHERE status='Active' ORDER BY supplier_name")

        avl_df = load_avl()
        parts_df_avl = load_parts_avl()
        supplier_df_avl = load_suppliers_avl()

        qualified = avl_df[avl_df['qualification_status'] == 'Qualified']
        suspended = avl_df[avl_df['qualification_status'] == 'Suspended']
        part_sup_count = qualified.groupby('part_no')['supplier_id'].count()
        single_source  = part_sup_count[part_sup_count == 1]
        crit_parts     = parts_df_avl[parts_df_avl['component_class']=='Critical']['part_no']
        crit_single    = single_source[single_source.index.isin(crit_parts)]

        col1,col2,col3,col4 = st.columns(4)
        col1.metric("Total AVL Entries", len(avl_df))
        col2.metric("Qualified", len(qualified))
        col3.metric("Suspended", len(suspended), delta=str(len(suspended)) if len(suspended)>0 else None, delta_color="inverse")
        col4.metric("Single-Source", len(single_source), delta=f"{len(crit_single)} critical" if len(crit_single)>0 else None, delta_color="inverse")

        if len(crit_single) > 0:
            st.warning(f"⚠️ {len(crit_single)} Critical parts single-sourced: {', '.join(crit_single.index.tolist()[:5])}")

        st.divider()
        st.subheader("🔍 Current AVL Entries")
        c1,c2,c3 = st.columns(3)
        fc = c1.selectbox("Filter class",  ["All","Commodity","Critical","Custom"])
        fs = c2.selectbox("Filter status", ["All","Qualified","Suspended","Under Review"])
        fq = c3.text_input("Search part", placeholder="e.g. IGBT")
        ddf = avl_df.copy()
        if fc != "All": ddf = ddf[ddf['component_class']==fc]
        if fs != "All": ddf = ddf[ddf['qualification_status']==fs]
        if fq: ddf = ddf[ddf['part_no'].str.contains(fq, case=False)]
        st.dataframe(ddf[['part_no','description','component_class','supplier_name','country','qualification_status','qualified_date']], use_container_width=True, height=300)

        st.divider()
        st.subheader("➕ Add New Supplier Qualification")
        with st.form("add_avl"):
            ca1,ca2 = st.columns(2)
            sp = ca1.selectbox("Component", parts_df_avl['part_no'].tolist())
            cur = qualified[qualified['part_no']==sp]['supplier_name'].tolist()
            if cur: ca1.info(f"Qualified: {', '.join(cur)}")
            else:   ca1.warning("No qualified suppliers!")
            done_ids = avl_df[(avl_df['part_no']==sp)&(avl_df['qualification_status']=='Qualified')]['supplier_id'].tolist()
            avail = supplier_df_avl[~supplier_df_avl['supplier_id'].isin(done_ids)]
            if avail.empty:
                ca2.info("All suppliers already qualified.")
                nsid = None
            else:
                opts = avail.apply(lambda r: f"{r['supplier_name']} ({r['country']})", axis=1).tolist()
                sel  = ca2.selectbox("New Supplier", opts)
                nsid = avail.iloc[opts.index(sel)]['supplier_id']
            qd = ca2.date_input("Qualification Date", value=date.today())
            if _can_edit and st.form_submit_button("✅ Add", type="primary", use_container_width=True) and nsid:
                try:
                    run_insert("INSERT INTO approved_vendor_list (part_no,supplier_id,qualification_status,qualified_date) VALUES (%s,%s,%s,%s) ON CONFLICT (part_no,supplier_id) DO UPDATE SET qualification_status='Qualified',qualified_date=%s", (sp,int(nsid),'Qualified',qd,qd))
                    st.success(f"✅ Added!")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        st.divider()
        st.subheader("✏️ Update or Suspend")
        with st.form("upd_avl"):
            cu1,cu2,cu3 = st.columns(3)
            eopts = avl_df.apply(lambda r: f"{r['part_no']} — {r['supplier_name']}", axis=1).tolist()
            esel  = cu1.selectbox("AVL Entry", eopts)
            eidx  = eopts.index(esel)
            eavl  = avl_df.iloc[eidx]['avl_id']
            ecur  = avl_df.iloc[eidx]['qualification_status']
            sopts = ["Qualified","Suspended","Under Review"]
            nstat = cu2.selectbox("New Status", sopts, index=sopts.index(ecur) if ecur in sopts else 0)
            ndate = cu3.date_input("Date", value=date.today())
            if _can_edit and st.form_submit_button("💾 Update", use_container_width=True):
                try:
                    run_insert("UPDATE approved_vendor_list SET qualification_status=%s,qualified_date=%s WHERE avl_id=%s", (nstat,ndate,int(eavl)))
                    st.success(f"Updated to {nstat}")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        if len(single_source) > 0:
            st.divider()
            st.subheader("⚠️ Single-Source Risk")
            sdf = qualified[qualified['part_no'].isin(single_source.index)][['part_no','component_class','supplier_name','country']].copy()
            sdf['risk'] = sdf['component_class'].map({'Critical':'🔴 High','Custom':'🟡 Medium','Commodity':'🟢 Low'})
            st.dataframe(sdf, use_container_width=True, hide_index=True)

