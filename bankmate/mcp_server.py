"""BankMate as a Model Context Protocol (MCP) server.

Exposes the same banking service layer the LangGraph agents use, so any MCP host
(Claude Desktop, Cursor, an internal agent platform, ...) can work with BankMate.

The server acts on behalf of ONE authenticated customer (``MCP_CUSTOMER_ID``), standing in for
a real auth layer: no tool accepts a customer id, so a client cannot reach other customers.
Money movement is two-step: ``prepare_transfer`` stages it, ``confirm_transfer`` (annotated as
destructive, so hosts ask the user first) executes it.

Run:  python -m bankmate.mcp_server            (stdio transport)
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from bankmate import models  # noqa: F401
from bankmate.bank import service
from bankmate.bank.service import BankError
from bankmate.config import get_settings
from bankmate.db import Base, get_engine, make_session_factory, session_scope

INSTRUCTIONS = (
    "BankMate retail-banking tools for the logged-in customer. Amounts are in account currency. "
    "Always call prepare_transfer first and show the summary to the user; call confirm_transfer "
    "only after the user explicitly approves."
)


def create_server(session_factory=None, customer_id: int | None = None, retriever=None) -> MCPServer:
    settings = get_settings()
    if session_factory is None:
        engine = get_engine()
        Base.metadata.create_all(engine)
        session_factory = make_session_factory(engine)
    cid = customer_id if customer_id is not None else settings.mcp_customer_id

    mcp = MCPServer("bankmate", instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False)

    def _run(fn, *args, **kwargs):
        try:
            with session_scope(session_factory) as db:
                return fn(db, cid, *args, **kwargs)
        except BankError as exc:
            return {"error": str(exc)}

    @mcp.tool(annotations=read_only)
    def list_accounts() -> list[dict] | dict:
        """List the customer's accounts with balance, currency and masked IBAN."""
        return _run(service.list_accounts)

    @mcp.tool(annotations=read_only)
    def get_transactions(account_id: int | None = None, days: int = 30,
                         category: str | None = None, limit: int = 20) -> list[dict] | dict:
        """Recent transactions (newest first). Negative amounts are outgoing."""
        return _run(service.list_transactions, account_id, days, category, limit)

    @mcp.tool(annotations=read_only)
    def spending_summary(days: int = 30) -> dict:
        """Spending per category and total income over the last ``days`` days."""
        return _run(service.spending_summary, days)

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False))
    def prepare_transfer(to_iban: str, recipient_name: str, amount: float,
                         from_account_id: int | None = None, description: str = "") -> dict:
        """Validate and stage a TRY transfer. Nothing is sent until confirm_transfer is called."""
        return _run(service.request_transfer, to_iban, recipient_name, amount, from_account_id, description)

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False))
    def confirm_transfer(transfer_id: int, approve: bool) -> dict:
        """Execute (approve=true) or cancel (approve=false) a staged transfer. Moves real money:
        only call after the user explicitly approved the summary from prepare_transfer."""
        return _run(service.confirm_transfer, transfer_id, approve)

    if retriever is not None:
        @mcp.tool(annotations=read_only)
        def search_bank_docs(query: str) -> list[dict]:
            """Search BankMate's product, fee and policy documents."""
            return [{"source": h.chunk.source, "score": round(h.score, 3), "content": h.chunk.content}
                    for h in retriever.retrieve(query)]

    return mcp


def main() -> None:
    from bankmate.app_factory import build_retriever

    create_server(retriever=build_retriever()).run("stdio")


if __name__ == "__main__":
    main()
