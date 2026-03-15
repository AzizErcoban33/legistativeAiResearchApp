from typing import Any, Dict, List


class SessionStore:
    def __init__(self):
        self.sessions: Dict[str, List[Dict[str, Any]]] = {}

    def get_turns(self, session_id: str) -> List[Dict[str, Any]]:
        return self.sessions.get(session_id, [])

    def add_turn(self, session_id: str, turn: Dict[str, Any]) -> None:
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append(turn)