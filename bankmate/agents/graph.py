"""The BankMate multi-agent graph (LangGraph).

    START → router ─┬─ knowledge  (RAG over bank documents, cited answers) ──→ END
                    ├─ general    (small talk / out-of-scope)              ──→ END
                    └─ account ⇄ tools  (ReAct loop over banking tools)
                           └─ prepare_transfer succeeded → approval (human-in-the-loop) → END

Input screening, PII tokenization and output redaction wrap the graph (see assistant.py), so
the LLM sees IBAN tokens instead of real IBANs. Names are not masked.
"""

import json
import re
from datetime import date
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from sqlalchemy.orm import Session, sessionmaker

from bankmate.agents import prompts
from bankmate.agents.tools import PREPARE_TRANSFER, build_tools
from bankmate.bank import service
from bankmate.bank.service import BankError
from bankmate.db import session_scope
from bankmate.rag.retriever import Retriever

Route = Literal["account", "knowledge", "general"]
MAX_HISTORY = 20
MAX_TOOL_ROUNDS = 6
TOOL_LIMIT_REPLY = "Bu isteği tamamlayamadım. Lütfen sorunuzu daha kısa adımlarla tekrar sorun."


class BankState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    customer_id: int
    pii_vault: dict[str, str]
    route: Route
    sources: list[str]
    approval: dict | None


def message_text(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in content
    )


def _last_human(messages: list[AnyMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return message_text(msg)
    return ""


def _conversation(messages: list[AnyMessage], limit: int = 6) -> list[BaseMessage]:
    """Plain user/assistant turns only (no tool traffic), for router and RAG prompts."""
    turns: list[BaseMessage] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            turns.append(HumanMessage(message_text(m)))
        elif isinstance(m, AIMessage) and not m.tool_calls and message_text(m):
            turns.append(AIMessage(message_text(m)))
    turns = turns[-limit:]
    while turns and not isinstance(turns[0], HumanMessage):  # chat APIs expect a user turn first
        turns.pop(0)
    return turns


def _recent_history(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Trim history without splitting an assistant tool call from its tool results."""
    recent = list(messages[-MAX_HISTORY:])
    while recent and (isinstance(recent[0], ToolMessage)
                      or (isinstance(recent[0], AIMessage) and recent[0].tool_calls)):
        recent.pop(0)
    return recent


def _tool_rounds(messages: list[AnyMessage]) -> int:
    """Tool-calling rounds since the latest user message."""
    rounds = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and m.tool_calls:
            rounds += 1
    return rounds


def parse_route(text: str) -> Route:
    word = re.findall(r"account|knowledge|general", text.lower())
    return word[0] if word else "general"  # type: ignore[return-value]


def build_graph(
    llm: BaseChatModel,
    retriever: Retriever,
    session_factory: sessionmaker[Session],
    checkpointer: BaseCheckpointSaver | None = None,
):
    tools = build_tools(session_factory)
    account_llm = llm.bind_tools(tools)

    def router(state: BankState) -> dict:
        reply = llm.invoke([SystemMessage(prompts.ROUTER_PROMPT), *_conversation(state["messages"])])
        return {"route": parse_route(message_text(reply)), "sources": [], "approval": None}

    def knowledge(state: BankState) -> dict:
        turns = _conversation(state["messages"])
        question = _last_human(state["messages"])
        # Short follow-ups ("peki şubeden?") need the previous question for good retrieval.
        previous = [message_text(t) for t in turns[:-1] if isinstance(t, HumanMessage)]
        query = f"{previous[-1]} {question}" if previous and len(question) < 40 else question
        hits = retriever.retrieve(query)
        if not hits:
            return {"messages": [AIMessage(prompts.NO_KNOWLEDGE_REPLY)], "sources": []}

        context = "\n\n".join(f"[{i}] ({h.chunk.source})\n{h.chunk.content}" for i, h in enumerate(hits, 1))
        reply = llm.invoke([SystemMessage(prompts.KNOWLEDGE_PROMPT.format(context=context)), *turns])
        answer = message_text(reply)
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(hits)}
        used = [hits[i - 1] for i in sorted(cited)] or hits
        return {"messages": [AIMessage(answer)], "sources": list(dict.fromkeys(h.chunk.source for h in used))}

    def general(state: BankState) -> dict:
        reply = llm.invoke([SystemMessage(prompts.GENERAL_PROMPT), *_conversation(state["messages"])])
        return {"messages": [AIMessage(message_text(reply))]}

    def account(state: BankState) -> dict:
        with session_scope(session_factory) as db:
            profile = service.get_customer_profile(db, state["customer_id"])
        system = prompts.ACCOUNT_PROMPT.format(first_name=profile["first_name"], today=date.today().isoformat())
        reply = account_llm.invoke([SystemMessage(system), *_recent_history(state["messages"])])
        if reply.tool_calls and _tool_rounds(state["messages"]) >= MAX_TOOL_ROUNDS:
            # Never leave an unanswered tool call in history: chat APIs reject it.
            reply = AIMessage(TOOL_LIMIT_REPLY)
        return {"messages": [reply]}

    def approval(state: BankState) -> dict:
        staged = _staged_transfer(state["messages"])
        assert staged is not None
        # Pause the graph. The API surfaces this payload to the app and resumes with True/False.
        approved = interrupt({"type": "transfer_approval", "transfer": staged})
        try:
            with session_scope(session_factory) as db:
                result = service.confirm_transfer(db, state["customer_id"], staged["transfer_id"], bool(approved))
        except BankError as exc:
            return {"messages": [AIMessage(f"Transfer gerçekleştirilemedi: {exc}")], "approval": None}
        if result["status"] == "completed":
            text = (f"{result['amount']:,.2f} TL, {result['recipient_name']} adlı alıcıya "
                    f"({result['to_iban']}) gönderildi. Yeni bakiyeniz: {result['new_balance']:,.2f} TL.")
        else:
            text = "Transfer iptal edildi, hesabınızdan herhangi bir tutar çıkmadı."
        return {"messages": [AIMessage(_tr_number(text))], "approval": None}

    def after_router(state: BankState) -> Route:
        return state["route"]

    def after_account(state: BankState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    def after_tools(state: BankState) -> Literal["approval", "account"]:
        return "approval" if _staged_transfer(state["messages"]) else "account"

    graph = StateGraph(BankState)
    graph.add_node("router", router)
    graph.add_node("knowledge", knowledge)
    graph.add_node("general", general)
    graph.add_node("account", account)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("approval", approval)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", after_router, ["account", "knowledge", "general"])
    graph.add_edge("knowledge", END)
    graph.add_edge("general", END)
    graph.add_conditional_edges("account", after_account, ["tools", END])
    graph.add_conditional_edges("tools", after_tools, ["approval", "account"])
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=checkpointer)


def _staged_transfer(messages: list[AnyMessage]) -> dict | None:
    """The transfer staged in the latest tool round, if any."""
    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage):
            break
        if msg.name == PREPARE_TRANSFER:
            try:
                data = json.loads(message_text(msg))
            except json.JSONDecodeError:
                continue
            if data.get("status") == "awaiting_customer_approval":
                return data
    return None


def _tr_number(text: str) -> str:
    """1,234.56 → 1.234,56 (Turkish formatting) for numbers produced with Python's format."""
    return re.sub(r"\d{1,3}(?:,\d{3})*\.\d{2}",
                  lambda m: m.group(0).replace(",", "X").replace(".", ",").replace("X", "."), text)
