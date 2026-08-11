from typing import List, Dict


class ConversationMemory:
    """
    Level 3 conversational memory.

    Stores recent user/assistant conversation turns
    and provides them as context for the RAG pipeline.
    """

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self.history: List[Dict[str, str]] = []

    def _limit_history(self):
        """
        Keep only the latest max_turns conversations.

        Each conversation contains:
        1 user message
        1 assistant message
        """

        max_messages = self.max_turns * 2

        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def add_user_message(self, message: str):
        self.history.append({
            "role": "user",
            "content": message
        })

        self._limit_history()

    def add_assistant_message(self, message: str):
        self.history.append({
            "role": "assistant",
            "content": message
        })

        self._limit_history()

    def add_turn(self, question: str, answer: str):
        """
        Add one complete conversation turn.
        """

        self.history.append({
            "role": "user",
            "content": question
        })

        self.history.append({
            "role": "assistant",
            "content": answer
        })

        self._limit_history()

    def get_history(self) -> List[Dict[str, str]]:
        """
        Return complete conversation history.
        """

        return self.history.copy()

    def get_recent_history(self, turns: int = 5) -> List[Dict[str, str]]:
        """
        Return the most recent N conversation turns.
        """

        messages = turns * 2

        return self.history[-messages:]

    def get_context(self, turns: int = 5) -> str:
        """
        Convert conversation history into text
        that can be supplied to the LLM.
        """

        recent_history = self.get_recent_history(turns)

        if not recent_history:
            return ""

        context_lines = []

        for message in recent_history:

            role = message["role"].upper()
            content = message["content"]

            context_lines.append(
                f"{role}: {content}"
            )

        return "\n".join(context_lines)

    def clear(self):
        """
        Clear all conversation history.
        """

        self.history.clear()

    def is_empty(self) -> bool:
        """
        Check whether memory contains any messages.
        """

        return len(self.history) == 0

    def get_turn_count(self) -> int:
        """
        Return number of conversation turns.
        """

        return len(self.history) // 2

    def __len__(self):
        return len(self.history)