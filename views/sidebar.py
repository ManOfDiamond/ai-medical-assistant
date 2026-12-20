import streamlit as st
from controllers.app_controller import clear_all_data
from controllers.chat_controller import (
    new_chat,
    switch_chat,
    rename_chat,
    delete_chat,
    list_chats,
    get_active_chat,
)


@st.dialog("⚠️ Delete All Data?")
def _clear_all_data_dialog():
    st.warning("This will permanently delete chat history and dashboard data.")
    if st.button("Yes, Delete Everything", type="primary"):
        clear_all_data()
        st.rerun()


@st.dialog("🗑️ Delete this chat?")
def _delete_chat_dialog(session_id, title):
    st.warning(f"This will permanently delete the chat \"{title}\".")
    if st.button("Yes, Delete Chat", type="primary"):
        delete_chat(session_id)
        st.rerun()


def _render_chat_sessions():
    """Saved chats: switch, rename and delete."""
    st.sidebar.markdown("## 💬 Chats")
    chats = list_chats()
    titles = {sid: f"{session['title']} · {session['updated_at'][:10]}" for sid, session in chats}
    active_id, active = get_active_chat()

    selected = st.sidebar.selectbox(
        "Saved chats",
        options=[sid for sid, _ in chats],
        index=[sid for sid, _ in chats].index(active_id),
        format_func=lambda sid: titles[sid],
        label_visibility="collapsed",
    )
    if selected != active_id:
        switch_chat(selected)
        st.rerun()

    col1, col2 = st.sidebar.columns(2)
    with col1:
        with st.popover("✏️ Rename", use_container_width=True):
            new_title = st.text_input("Chat title", value=active["title"], key=f"rename_{active_id}")
            if st.button("Save", key=f"rename_save_{active_id}"):
                rename_chat(active_id, new_title)
                st.rerun()
    with col2:
        if st.button("🗑️ Delete", key="delete_chat", use_container_width=True):
            _delete_chat_dialog(active_id, active["title"])


def render_sidebar():
    """Render application sidebar and return selected page name."""
    st.sidebar.markdown("## 🩺 AI Medical Assistant")

    if st.sidebar.button("➕ New Chat", use_container_width=True):
        new_chat()
        st.rerun()

    _render_chat_sessions()

    st.sidebar.markdown("---")

    st.sidebar.markdown("## 🧭 Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Medical Assistant", "Health Dashboard", "Medical Report Explainer"],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")

    st.sidebar.markdown("## ⚙️ Controls")

    if st.sidebar.button("🗑️ Clear All Data", use_container_width=True):
        _clear_all_data_dialog()

    st.sidebar.markdown("---")
    st.sidebar.info("⚠️ Educational use only")

    return page
