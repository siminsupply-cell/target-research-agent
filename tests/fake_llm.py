"""A scripted chat model for offline graph tests."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    """Returns queued AIMessages in order; bind_tools returns self."""

    replies: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if not self.replies:
            raise AssertionError("ScriptedChatModel ran out of replies")
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])

    def bind_tools(self, tools, **kwargs):
        return self


class RoutedChatModel(BaseChatModel):
    """Routes replies by prompt substring/key so parallel section subgraphs don't race."""

    queues: dict[str, list[AIMessage]]

    @property
    def _llm_type(self) -> str:
        return "routed"

    def _pick_key(self, messages) -> str:
        text = "\n".join(str(m.content) for m in messages)
        if "ResearchPlan" in text:
            return "planner"
        if "CitationCheckResult" in text:
            return "verifier"
        for key in self.queues:
            if key not in ("planner", "verifier") and f'writing the "{key}" section' in text:
                return key
        raise AssertionError(f"RoutedChatModel could not match prompt: {text[:200]}")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        key = self._pick_key(messages)
        q = self.queues.get(key)
        if not q:
            raise AssertionError(f"RoutedChatModel queue '{key}' ran out of replies")
        return ChatResult(generations=[ChatGeneration(message=q.pop(0))])

    def bind_tools(self, tools, **kwargs):
        return self


def tool_call(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def draft_call(claims: list[dict], call_id: str = "draft-1") -> AIMessage:
    return tool_call("SectionDraft", {"claims": claims}, call_id)
