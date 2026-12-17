import matplotlib.pyplot as plt
import streamlit as st


def render_dashboard_view():
    """Render Health Analysis Dashboard."""
    st.subheader("📈 Health Analysis Dashboard")

    if not st.session_state.severity_trend:
        st.info("No data yet. Start a medical chat first.")
        st.stop()

    visits = list(range(1, len(st.session_state.severity_trend) + 1))
    severity = st.session_state.severity_trend

    c1, c2, c3 = st.columns(3)
    c1.metric("Consultations", len(visits))
    c2.metric("Latest Severity", severity[-1])
    c3.metric("Health Status", "Stable" if severity[-1] <= 2 else "Needs Attention")

    fig, ax = plt.subplots()
    ax.plot(visits, severity, marker="o")
    ax.set_xlabel("Consultation")
    ax.set_ylabel("Symptom Count")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)
