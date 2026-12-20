import os
import json
import shutil
import uuid
from datetime import datetime

DATA_FILE = "health_data.json"

def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []

def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f)



# ---------- Chat sessions (separate from the severity-trend data above) ----------

CHAT_FILE = os.path.join(os.path.dirname(DATA_FILE), "chat_sessions.json")
DEFAULT_TITLE = "New chat"
TITLE_MAX_LEN = 40


def _empty_sessions():
    return {"active_id": None, "sessions": {}}


def _now():
    return datetime.now().isoformat(timespec="seconds")


UNTITLED_TITLE = "Untitled chat"


def _is_valid_sessions(data):
    """Top-level shape check only; individual sessions are normalised separately."""
    return isinstance(data, dict) and isinstance(data.get("sessions"), dict)


def _is_valid_message(message):
    return isinstance(message, dict) and "role" in message and "content" in message


def _normalise_session(session):
    """Return a copy of ``session`` with every field the UI reads set to a
    usable value, or ``None`` if the session cannot be salvaged."""
    if not isinstance(session, dict):
        return None
    messages = session.get("messages")
    if not isinstance(messages, list) or not all(_is_valid_message(m) for m in messages):
        return None

    session = dict(session)
    title = session.get("title")
    if not isinstance(title, str) or not title.strip():
        session["title"] = UNTITLED_TITLE

    created_at = session.get("created_at")
    updated_at = session.get("updated_at")
    if not isinstance(created_at, str) or not created_at:
        created_at = updated_at if isinstance(updated_at, str) and updated_at else _now()
    if not isinstance(updated_at, str) or not updated_at:
        updated_at = created_at
    session["created_at"] = created_at
    session["updated_at"] = updated_at
    return session


def _normalise_sessions(data):
    """Normalise every session in place. Returns how many were dropped."""
    sessions = {}
    for session_id, session in data["sessions"].items():
        normalised = _normalise_session(session)
        if normalised is not None:
            sessions[session_id] = normalised
    dropped = len(data["sessions"]) - len(sessions)
    data["sessions"] = sessions
    return dropped


def load_sessions():
    """Load saved chat sessions.

    Returns ``(data, warning)``. A missing file gives an empty state and no
    warning. A corrupted or unreadable file is moved to ``<file>.bak`` and an
    empty state is returned with a warning message, so the app never crashes.
    Individual sessions with missing or wrong-typed fields are repaired with
    defaults; sessions that cannot be repaired are skipped (with a warning)
    while the valid ones are kept, and the original file is copied to
    ``<file>.bak`` so the skipped sessions survive the next save.
    """
    if not os.path.exists(CHAT_FILE):
        return _empty_sessions(), None
    try:
        with open(CHAT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not _is_valid_sessions(data):
            raise ValueError("unexpected chat sessions format")
    except (OSError, ValueError):  # json.JSONDecodeError is a ValueError
        backup = CHAT_FILE + ".bak"
        try:
            os.replace(CHAT_FILE, backup)
            warning = f"Saved chats could not be read and were moved to {backup}. Starting fresh."
        except OSError:
            warning = "Saved chats could not be read. Starting fresh."
        return _empty_sessions(), warning
    dropped = _normalise_sessions(data)
    if data.get("active_id") not in data["sessions"]:
        data["active_id"] = None
    warning = None
    if dropped:
        # Keep the original file so the skipped sessions are not lost when the
        # next save overwrites it. Copy (not move): the valid sessions stay put.
        noun = "chat" if dropped == 1 else "chats"
        try:
            shutil.copy2(CHAT_FILE, CHAT_FILE + ".bak")
            warning = f"{dropped} saved {noun} could not be read and were skipped (a backup was kept)."
        except OSError:
            warning = f"{dropped} saved {noun} could not be read and were skipped."
    return data, warning


def save_sessions(data):
    """Write chat sessions atomically: temp file first, then os.replace."""
    tmp_file = CHAT_FILE + ".tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_file, CHAT_FILE)


def create_session(data):
    """Add an empty session, make it active and return its id."""
    session_id = uuid.uuid4().hex
    now = _now()
    data["sessions"][session_id] = {
        "title": DEFAULT_TITLE,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    data["active_id"] = session_id
    return session_id


def get_active_session(data):
    """Return the active session, creating one if there is none."""
    if data.get("active_id") not in data["sessions"]:
        create_session(data)
    return data["sessions"][data["active_id"]]


def set_active_session(data, session_id):
    if session_id not in data["sessions"]:
        raise KeyError(session_id)
    data["active_id"] = session_id


def rename_session(data, session_id, title):
    title = title.strip()
    if title:
        data["sessions"][session_id]["title"] = title
        data["sessions"][session_id]["updated_at"] = _now()


def delete_session(data, session_id):
    """Delete a session. If it was active, switch to the most recently
    updated remaining session, or create a fresh one if none are left."""
    data["sessions"].pop(session_id, None)
    if data.get("active_id") == session_id or data.get("active_id") not in data["sessions"]:
        remaining = list(reversed(list(data["sessions"])))
        if remaining:
            data["active_id"] = max(remaining, key=lambda sid: data["sessions"][sid]["updated_at"])
        else:
            create_session(data)


def append_message(data, session_id, message):
    """Append a message. The first user message becomes the title, unless
    the session was renamed."""
    session = data["sessions"][session_id]
    is_first_user_message = not any(m.get("role") == "user" for m in session["messages"])
    session["messages"].append(dict(message))
    if message.get("role") == "user" and is_first_user_message and session["title"] == DEFAULT_TITLE:
        text = " ".join(str(message.get("content", "")).split())
        if text:
            session["title"] = text if len(text) <= TITLE_MAX_LEN else text[:TITLE_MAX_LEN].rstrip() + "…"
    session["updated_at"] = _now()


def replace_messages(data, session_id, messages):
    """Replace all messages of a session (used when a retry removes one)."""
    session = data["sessions"][session_id]
    session["messages"] = [dict(m) for m in messages]
    session["updated_at"] = _now()


def export_markdown(session):
    lines = [
        f"# {session.get('title', DEFAULT_TITLE)}",
        "",
        f"Date: {session.get('created_at', '')[:10]}",
        "",
    ]
    for msg in session.get("messages", []):
        speaker = "You" if msg.get("role") == "user" else "Assistant"
        lines.append(f"**{speaker}:** {msg.get('content', '')}")
        if msg.get("red_flags"):
            lines.append("")
            lines.append(f"> 🚨 Emergency symptoms detected: {', '.join(msg['red_flags'])}")
        lines.append("")
    lines.append("---")
    lines.append("*This summary is for educational purposes only and does not replace professional medical advice.*")
    return "\n".join(lines) + "\n"


def export_json(session):
    return json.dumps(session, ensure_ascii=False, indent=2)
