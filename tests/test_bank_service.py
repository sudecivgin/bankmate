from datetime import timedelta

import pytest
from sqlalchemy import select

from bankmate.bank import service
from bankmate.bank.seed import make_tr_iban
from bankmate.bank.service import BankError
from bankmate.db import session_scope
from bankmate.models import Account, PendingTransfer
from tests.conftest import NOW

EXTERNAL_IBAN = "TR330006100519786457841326"


def _main_account(db, customer_id=1) -> Account:
    return db.scalars(select(Account).where(Account.customer_id == customer_id).order_by(Account.id)).first()


def test_accounts_are_scoped_to_customer(session_factory):
    with session_scope(session_factory) as db:
        mine = service.list_accounts(db, 1)
        theirs = service.list_accounts(db, 2)
        assert mine and theirs
        assert not {a["account_id"] for a in mine} & {a["account_id"] for a in theirs}
        other_account = theirs[0]["account_id"]
        with pytest.raises(BankError):
            service.list_transactions(db, 1, account_id=other_account)


def test_transfer_requires_confirmation_and_moves_money(session_factory):
    with session_scope(session_factory) as db:
        before = _main_account(db).balance
        staged = service.request_transfer(db, 1, EXTERNAL_IBAN, "Ali Veli", 250, now=NOW)
        assert staged["status"] == "pending"
        assert _main_account(db).balance == before  # nothing moved yet
        done = service.confirm_transfer(db, 1, staged["transfer_id"], approve=True, now=NOW)
        assert done["status"] == "completed"
        assert _main_account(db).balance == before - 250


def test_cancel_and_double_confirm(session_factory):
    with session_scope(session_factory) as db:
        staged = service.request_transfer(db, 1, EXTERNAL_IBAN, "Ali Veli", 100, now=NOW)
        assert service.confirm_transfer(db, 1, staged["transfer_id"], False, now=NOW)["status"] == "cancelled"
        with pytest.raises(BankError):
            service.confirm_transfer(db, 1, staged["transfer_id"], True, now=NOW)


def test_other_customer_cannot_confirm(session_factory):
    with session_scope(session_factory) as db:
        staged = service.request_transfer(db, 1, EXTERNAL_IBAN, "Ali Veli", 100, now=NOW)
        with pytest.raises(BankError):
            service.confirm_transfer(db, 2, staged["transfer_id"], True, now=NOW)


def test_approval_expires(session_factory):
    with session_scope(session_factory) as db:
        staged = service.request_transfer(db, 1, EXTERNAL_IBAN, "Ali Veli", 100, now=NOW)
        with pytest.raises(BankError, match="süresi"):
            service.confirm_transfer(db, 1, staged["transfer_id"], True, now=NOW + timedelta(minutes=10))


@pytest.mark.parametrize("iban,amount,match", [
    ("TR000006100519786457841326", 100, "IBAN"),
    (EXTERNAL_IBAN, -5, "sıfırdan büyük"),
    (EXTERNAL_IBAN, 10_000_000, "Yetersiz bakiye"),
])
def test_transfer_validation(session_factory, iban, amount, match):
    with session_scope(session_factory) as db:
        with pytest.raises(BankError, match=match):
            service.request_transfer(db, 1, iban, "Ali Veli", amount, now=NOW)


def test_daily_limit(session_factory):
    with session_scope(session_factory) as db:
        acc = _main_account(db)
        acc.balance = 200_000
        first = service.request_transfer(db, 1, EXTERNAL_IBAN, "Ali Veli", 45_000, now=NOW)
        service.confirm_transfer(db, 1, first["transfer_id"], True, now=NOW)
        with pytest.raises(BankError, match="limit"):
            service.request_transfer(db, 1, EXTERNAL_IBAN, "Ali Veli", 6_000, now=NOW)


def test_internal_transfer_credits_recipient(session_factory):
    with session_scope(session_factory) as db:
        target = _main_account(db, customer_id=2)
        before = target.balance
        staged = service.request_transfer(db, 1, target.iban, "Alıcı", 300, now=NOW)
        service.confirm_transfer(db, 1, staged["transfer_id"], True, now=NOW)
        assert target.balance == before + 300


def test_seeded_ibans_are_valid():
    from bankmate.guardrails.pii import is_valid_iban
    assert all(is_valid_iban(make_tr_iban(n)) for n in range(1000, 1100))


def test_expired_status_survives_the_error(session_factory):
    with session_scope(session_factory) as db:
        staged = service.request_transfer(db, 1, EXTERNAL_IBAN, "Ali Veli", 100, now=NOW)
    with pytest.raises(BankError), session_scope(session_factory) as db:
        service.confirm_transfer(db, 1, staged["transfer_id"], True, now=NOW + timedelta(minutes=10))
    with session_scope(session_factory) as db:
        assert db.get(PendingTransfer, staged["transfer_id"]).status == "expired"
