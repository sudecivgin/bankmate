"""Session-level facade around the graph: guardrails in, graph, guardrails out."""

from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from bankmate.agents.graph import message_text
from bankmate.guardrails.injection import BLOCKED_REPLY, screen_input
from bankmate.guardrails.pii import redact_output, tokenize


@dataclass
class ChatResult:
    reply: str
    route: str | None = None
    sources: list[str] = field(default_factory=list)
    approval: dict | None = None  # set when a transfer awaits the customer's decision
    blocked: bool = False
    blocked_reason: str | None = None


class BankMateAssistant:
    def __init__(self, graph) -> None:
        self.graph = graph

    @staticmethod
    def _config(session_id: str, customer_id: int) -> dict:
        # The thread is bound to the customer, so a session id can't be reused across customers.
        return {"configurable": {"thread_id": f"{customer_id}:{session_id}"}}

    def chat(self, session_id: str, customer_id: int, text: str) -> ChatResult:
        config = self._config(session_id, customer_id)

        verdict = screen_input(text)
        if not verdict.allowed:
            return ChatResult(reply=BLOCKED_REPLY, blocked=True, blocked_reason=verdict.reason)

        snapshot = self.graph.get_state(config)
        if snapshot.interrupts:
            # The customer moved on without answering the approval prompt: cancel, don't guess.
            self.graph.invoke(Command(resume=False), config)
            snapshot = self.graph.get_state(config)

        vault = (snapshot.values or {}).get("pii_vault", {})
        masked, vault = tokenize(text, vault)
        self.graph.invoke(
            {"messages": [HumanMessage(masked)], "customer_id": customer_id, "pii_vault": vault},
            config,
        )
        return self._result(config)

    def decide(self, session_id: str, customer_id: int, approve: bool) -> ChatResult:
        config = self._config(session_id, customer_id)
        if not self.graph.get_state(config).interrupts:
            return ChatResult(reply="Onay bekleyen bir transfer bulunmuyor.")
        self.graph.invoke(Command(resume=approve), config)
        return self._result(config)

    def _result(self, config: dict) -> ChatResult:
        snapshot = self.graph.get_state(config)
        values = snapshot.values
        if snapshot.interrupts:
            payload = snapshot.interrupts[0].value
            return ChatResult(
                reply="Aşağıdaki transferi onaylıyor musunuz? Onay vermeden hiçbir tutar gönderilmez.",
                route=values.get("route"),
                approval=payload,
            )
        last = next((m for m in reversed(values["messages"]) if isinstance(m, AIMessage)), None)
        reply = message_text(last) if last else ""
        return ChatResult(
            reply=redact_output(reply) or "Üzgünüm, bir yanıt oluşturamadım. Lütfen tekrar dener misiniz?",
            route=values.get("route"),
            sources=values.get("sources", []),
        )
