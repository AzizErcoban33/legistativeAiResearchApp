import time
from typing import List, Dict, Any, Optional


class ChatHistory:
    """
    In-memory chat history storage per session.

    Each session stores a list of turns:
        {"role": "user", "content": "..."}
        {"role": "assistant", "content": "..."}
    """

    def __init__(self, max_turns: int = 20, session_ttl: int = 7200):
        """
        Args:
            max_turns: max conversation turns per session (user + assistant pairs)
            session_ttl: session expires after this many seconds (default 2 hours)
        """
        self.max_turns = max_turns
        self.session_ttl = session_ttl
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def _cleanup_expired(self):
        now = time.time()
        expired = [
            sid for sid, data in self._sessions.items()
            if now - data["last_active"] > self.session_ttl
        ]
        for sid in expired:
            del self._sessions[sid]

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        self._cleanup_expired()
        session = self._sessions.get(session_id)
        if not session:
            return []
        session["last_active"] = time.time()
        return session["turns"]

    def add_turn(self, session_id: str, user_message: str, assistant_message: str):
        self._cleanup_expired()

        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "turns": [],
                "last_active": time.time(),
            }

        session = self._sessions[session_id]
        session["last_active"] = time.time()
        session["turns"].append({"role": "user", "content": user_message})
        session["turns"].append({"role": "assistant", "content": assistant_message})

        # Truncate oldest turns if over limit
        max_messages = self.max_turns * 2  # each turn = user + assistant
        if len(session["turns"]) > max_messages:
            session["turns"] = session["turns"][-max_messages:]

    def clear_session(self, session_id: str):
        self._sessions.pop(session_id, None)