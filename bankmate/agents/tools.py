"""LangChain tools for the account agent.

``customer_id`` and the PII vault are injected from graph state (``InjectedState``) and are
invisible to the model, so the LLM cannot choose whose data it reads.
"""

import json
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState
from sqlalchemy.orm import Session, sessionmaker

from bankmate.bank import service
from bankmate.bank.service import BankError
from bankmate.db import session_scope
from bankmate.guardrails.pii import resolve_iban

PREPARE_TRANSFER = "prepare_transfer"


def _ok(data: object) -> str:
    return json.dumps(data, ensure_ascii=False)


def _err(exc: BankError) -> str:
    return json.dumps({"error": str(exc)}, ensure_ascii=False)


def build_tools(session_factory: sessionmaker[Session]) -> list[BaseTool]:
    @tool
    def get_accounts(customer_id: Annotated[int, InjectedState("customer_id")]) -> str:
        """List the customer's accounts with id, name, currency, balance and masked IBAN."""
        with session_scope(session_factory) as db:
            return _ok(service.list_accounts(db, customer_id))

    @tool
    def get_transactions(
        customer_id: Annotated[int, InjectedState("customer_id")],
        account_id: int | None = None,
        days: int = 30,
        category: str | None = None,
        limit: int = 20,
    ) -> str:
        """Recent transactions, newest first. Negative amounts are outgoing.

        Args:
            account_id: restrict to one account (from get_accounts); omit for all accounts.
            days: look-back window in days (1-365).
            category: optional filter, e.g. market, restoran, ulaşım, fatura, eğlence, giyim,
                sağlık, maaş, transfer.
            limit: max number of transactions (1-50).
        """
        try:
            with session_scope(session_factory) as db:
                return _ok(service.list_transactions(db, customer_id, account_id, days, category, limit))
        except BankError as exc:
            return _err(exc)

    @tool
    def get_spending_summary(
        customer_id: Annotated[int, InjectedState("customer_id")], days: int = 30
    ) -> str:
        """Total spending per category and total income over the last ``days`` days."""
        with session_scope(session_factory) as db:
            return _ok(service.spending_summary(db, customer_id, days))

    @tool(PREPARE_TRANSFER)
    def prepare_transfer(
        to_iban: str,
        recipient_name: str,
        amount: float,
        customer_id: Annotated[int, InjectedState("customer_id")],
        pii_vault: Annotated[dict, InjectedState("pii_vault")],
        from_account_id: int | None = None,
        description: str = "",
    ) -> str:
        """Prepare (stage) a TRY money transfer. It is NOT executed until the customer approves.

        Args:
            to_iban: recipient IBAN token such as [IBAN_1], exactly as it appears in the chat.
            recipient_name: recipient's full name.
            amount: amount in TRY.
            from_account_id: source account id from get_accounts; defaults to the main account.
            description: optional payment note.
        """
        iban = resolve_iban(to_iban, pii_vault or {})
        if not iban:
            return _ok({"error": "IBAN bulunamadı. Lütfen alıcı IBAN'ını yazın."})
        try:
            with session_scope(session_factory) as db:
                staged = service.request_transfer(
                    db, customer_id, iban, recipient_name, amount, from_account_id, description
                )
            staged["status"] = "awaiting_customer_approval"
            return _ok(staged)
        except BankError as exc:
            return _err(exc)

    return [get_accounts, get_transactions, get_spending_summary, prepare_transfer]
