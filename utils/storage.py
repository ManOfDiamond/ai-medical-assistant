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


VALID_ROLES = ("user", "assistant")


def _normalise_message(message):
    """Return ``(message, flags_dropped)``: a copy of ``message`` with every
    field the UI reads set to a usable value (``None`` if the message cannot
    be salvaged), and how many red-flag values were thrown away.

    The UI reads ``role`` (passed to ``st.chat_message``), ``content``
    (``st.markdown`` and the LLM providers, which reject non-strings) and
    ``red_flags`` (``", ".join(...)``, so every item must be a string)."""
    if not isinstance(message, dict):
        return None, 0
    if message.get("role") not in VALID_ROLES or not isinstance(message.get("content"), str):
        return None, 0

    message = dict(message)
    red_flags = message.get("red_flags")
    if isinstance(red_flags, list):
        kept = [flag for flag in red_flags if isinstance(flag, str) and flag.strip()]
        flags_dropped = len(red_flags) - len(kept)
    else:
        kept = []
        # A missing/None/empty value loses nothing; anything else did hold data.
        flags_dropped = 1 if red_flags else 0
    message["red_flags"] = kept
    return message, flags_dropped


def _normalise_session(session):
    """Return ``(session, messages_dropped, flags_dropped)``. ``session`` is a
    copy with every field the UI reads set to a usable value, or ``None`` if
    the session cannot be salvaged. Unusable messages are dropped; a session
    left with no messages is kept as an empty chat."""
    if not isinstance(session, dict):
        return None, 0, 0
    messages = session.get("messages")
    if not isinstance(messages, list):
        return None, 0, 0

    kept_messages = []
    flags_dropped = 0
    for message in messages:
        normalised, lost_flags = _normalise_message(message)
        if normalised is not None:
            kept_messages.append(normalised)
            flags_dropped += lost_flags
    messages_dropped = len(messages) - len(kept_messages)

    session = dict(session)
    session["messages"] = kept_messages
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
    return session, messages_dropped, flags_dropped


def _normalise_sessions(data):
    """Normalise every session in place. Returns how many sessions, messages
    (in kept sessions) and red-flag values were dropped."""
    sessions = {}
    messages_dropped = flags_dropped = 0
    for session_id, session in data["sessions"].items():
        normalised, lost_messages, lost_flags = _normalise_session(session)
        if normalised is not None:
            sessions[session_id] = normalised
            messages_dropped += lost_messages
            flags_dropped += lost_flags
    sessions_dropped = len(data["sessions"]) - len(sessions)
    data["sessions"] = sessions
    return sessions_dropped, messages_dropped, flags_dropped


def _plural(count, singular, plural):
    return f"{count} {singular if count == 1 else plural}"


def _skipped_summary(sessions_dropped, messages_dropped, flags_dropped):
    """E.g. "2 saved chats and 1 message could not be read and were skipped"."""
    parts = []
    if sessions_dropped:
        parts.append(_plural(sessions_dropped, "saved chat", "saved chats"))
    if messages_dropped:
        parts.append(_plural(messages_dropped, "message", "messages"))
    if flags_dropped:
        parts.append(_plural(flags_dropped, "emergency flag", "emergency flags"))
    items = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    single = len(parts) == 1 and (sessions_dropped + messages_dropped + flags_dropped) == 1
    return f"{items} could not be read and {'was' if single else 'were'} skipped"


def load_sessions():
    """Load saved chat sessions.

    Returns ``(data, warning)``. A missing file gives an empty state and no
    warning. A corrupted or unreadable file is moved to ``<file>.bak`` and an
    empty state is returned with a warning message, so the app never crashes.
    Individual sessions and messages with missing or wrong-typed fields are
    repaired with defaults; sessions, messages and red-flag values that cannot
    be repaired are skipped (with a warning) while the valid ones are kept, and
    the original file is copied to ``<file>.bak`` so the skipped data survives
    the next save. A session whose messages were all skipped is kept, empty.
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
    if any(dropped):
        # Keep the original file so the skipped data is not lost when the next
        # save overwrites it. Copy (not move): the valid sessions stay put.
        summary = _skipped_summary(*dropped)
        try:
            shutil.copy2(CHAT_FILE, CHAT_FILE + ".bak")
            warning = f"{summary} (a backup was kept)."
        except OSError:
            warning = f"{summary}."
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
