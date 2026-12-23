"""Core banking operations.

Every function takes the *authenticated* ``customer_id`` as an argument coming from the
session, never from the LLM. This makes it impossible for the model to read or move money
for a different customer, no matter what the prompt says.
"""

from collections import defaultdict
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bankmate.config import get_settings
from bankmate.guardrails.pii import is_valid_iban, mask_iban, normalize_iban
from bankmate.models import Account, Customer, PendingTransfer, Transaction, TransferStatus

CENT = Decimal("0.01")


class BankError(Exception):
    """A business-rule violation. The message is safe to show to the customer."""


def _money(value: Decimal) -> float:
    return float(value.quantize(CENT, rounding=ROUND_HALF_UP))


def _account_dict(acc: Account) -> dict:
    return {
        "account_id": acc.id,
        "name": acc.name,
        "currency": acc.currency,
        "balance": _money(acc.balance),
        "iban": mask_iban(acc.iban),
    }


def _get_account(db: Session, customer_id: int, account_id: int | None) -> Account:
    query = select(Account).where(Account.customer_id == customer_id).order_by(Account.id)
    if account_id is not None:
        query = query.where(Account.id == account_id)
    account = db.scalars(query).first()
    if account is None:
        raise BankError("Bu numaraya ait bir hesabınız bulunamadı.")
    return account


def _lock_accounts(db: Session, customer_id: int, to_iban: str) -> None:
    """Row-lock every account a transfer touches and reload their balances.

    Concurrent confirmations then run one after another, so balance and daily-limit
    checks see each other's results. Locking in id order avoids deadlocks.
    """
    db.scalars(
        select(Account)
        .where((Account.customer_id == customer_id) | (Account.iban == to_iban))
        .order_by(Account.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).all()


def get_customer_profile(db: Session, customer_id: int) -> dict:
    customer = db.get(Customer, customer_id)
    if customer is None:
        raise BankError("Müşteri bulunamadı.")
    return {"first_name": customer.full_name.split()[0], "segment": customer.segment}


def list_accounts(db: Session, customer_id: int) -> list[dict]:
    accounts = db.scalars(
        select(Account).where(Account.customer_id == customer_id).order_by(Account.id)
    ).all()
    return [_account_dict(a) for a in accounts]


def list_transactions(
    db: Session,
    customer_id: int,
    account_id: int | None = None,
    days: int = 30,
    category: str | None = None,
    limit: int = 20,
    now: datetime | None = None,
) -> list[dict]:
    now = now or datetime.now()
    days = max(1, min(days, 365))
    limit = max(1, min(limit, 50))
    query = (
        select(Transaction)
        .join(Account)
        .where(Account.customer_id == customer_id)
        .where(Transaction.booked_at >= now - timedelta(days=days))
        .order_by(Transaction.booked_at.desc())
        .limit(limit)
    )
    if account_id is not None:
        _get_account(db, customer_id, account_id)  # ownership check
        query = query.where(Transaction.account_id == account_id)
    if category:
        query = query.where(func.lower(Transaction.category) == category.lower())
    return [
        {
            "date": t.booked_at.strftime("%Y-%m-%d"),
            "account_id": t.account_id,
            "amount": _money(t.amount),
            "description": t.description,
            "category": t.category,
        }
        for t in db.scalars(query).all()
    ]


def spending_summary(
    db: Session, customer_id: int, days: int = 30, now: datetime | None = None
) -> dict:
    now = now or datetime.now()
    days = max(1, min(days, 365))
    rows = db.execute(
        select(Transaction.category, Transaction.amount)
        .join(Account)
        .where(Account.customer_id == customer_id)
        .where(Transaction.booked_at >= now - timedelta(days=days))
    ).all()
    spent: dict[str, Decimal] = defaultdict(Decimal)
    income = Decimal(0)
    for category, amount in rows:
        if amount < 0:
            spent[category] += -amount
        else:
            income += amount
    by_category = sorted(spent.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "period_days": days,
        "total_spent": _money(sum(spent.values(), Decimal(0))),
        "total_income": _money(income),
        "by_category": [{"category": c, "amount": _money(a)} for c, a in by_category],
    }


def _transferred_today(db: Session, account_ids: list[int], now: datetime) -> Decimal:
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    total = db.scalar(
        select(func.coalesce(func.sum(Transaction.amount), 0))
        .where(Transaction.account_id.in_(account_ids))
        .where(Transaction.category == "transfer")
        .where(Transaction.amount < 0)
        .where(Transaction.booked_at >= start)
    )
    return -Decimal(total or 0)


def _parse_amount(amount: float | str | Decimal) -> Decimal:
    try:
        value = Decimal(str(amount)).quantize(CENT, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError) as exc:
        raise BankError("Tutar anlaşılamadı.") from exc
    if value <= 0:
        raise BankError("Tutar sıfırdan büyük olmalıdır.")
    return value


def _check_transfer_rules(
    db: Session, customer_id: int, account: Account, to_iban: str, amount: Decimal, now: datetime
) -> None:
    if to_iban == account.iban:
        raise BankError("Bir hesaptan aynı hesaba transfer yapılamaz.")
    target = db.scalars(select(Account).where(Account.iban == to_iban)).first()
    if target is not None and target.currency != account.currency:
        raise BankError("Farklı para birimindeki hesaba doğrudan transfer yapılamaz; döviz alım-satım işlemi kullanın.")
    if amount > account.balance:
        raise BankError(
            f"Yetersiz bakiye. Kullanılabilir bakiye: {_money(account.balance):,.2f} {account.currency}."
        )
    limit = Decimal(str(get_settings().daily_transfer_limit))
    own_ids = [a.id for a in db.scalars(select(Account).where(Account.customer_id == customer_id))]
    if _transferred_today(db, own_ids, now) + amount > limit:
        raise BankError(f"Günlük transfer limitiniz ({_money(limit):,.0f} TL) aşılıyor.")


def request_transfer(
    db: Session,
    customer_id: int,
    to_iban: str,
    recipient_name: str,
    amount: float | str | Decimal,
    from_account_id: int | None = None,
    description: str = "",
    now: datetime | None = None,
) -> dict:
    """Validate and *stage* a transfer. Nothing moves until ``confirm_transfer`` is called."""
    now = now or datetime.now()
    to_iban = normalize_iban(to_iban)
    if not is_valid_iban(to_iban):
        raise BankError("Alıcı IBAN geçersiz. Lütfen IBAN'ı kontrol edin.")
    if not recipient_name.strip():
        raise BankError("Alıcı adı soyadı gereklidir.")
    value = _parse_amount(amount)
    account = _get_account(db, customer_id, from_account_id)
    if account.currency != "TRY":
        raise BankError("Şu an yalnızca TL hesaplardan transfer yapılabilir.")
    _check_transfer_rules(db, customer_id, account, to_iban, value, now)

    pending = PendingTransfer(
        customer_id=customer_id,
        from_account_id=account.id,
        to_iban=to_iban,
        recipient_name=recipient_name.strip()[:120],
        amount=value,
        description=description.strip()[:200],
        status=TransferStatus.PENDING,
        created_at=now,
    )
    db.add(pending)
    db.flush()
    return transfer_summary(pending, account)


def transfer_summary(pending: PendingTransfer, account: Account) -> dict:
    return {
        "transfer_id": pending.id,
        "status": str(pending.status),
        "from_account": f"{account.name} ({mask_iban(account.iban)})",
        "to_iban": mask_iban(pending.to_iban),
        "recipient_name": pending.recipient_name,
        "amount": _money(pending.amount),
        "currency": account.currency,
        "description": pending.description,
    }


def confirm_transfer(
    db: Session, customer_id: int, transfer_id: int, approve: bool, now: datetime | None = None
) -> dict:
    """Execute or cancel a staged transfer. Rules are re-checked at execution time."""
    now = now or datetime.now()
    pending = db.get(PendingTransfer, transfer_id, with_for_update=True)
    if pending is None or pending.customer_id != customer_id:
        raise BankError("Onay bekleyen böyle bir transfer bulunamadı.")
    if pending.status != TransferStatus.PENDING:
        raise BankError("Bu transfer zaten sonuçlanmış.")
    _lock_accounts(db, customer_id, pending.to_iban)
    account = _get_account(db, customer_id, pending.from_account_id)

    ttl = timedelta(seconds=get_settings().transfer_approval_ttl_seconds)
    if now - pending.created_at > ttl:
        pending.status = TransferStatus.EXPIRED
        pending.decided_at = now
        db.commit()  # keep the status: the error below would otherwise roll it back
        raise BankError("Onay süresi doldu, transfer iptal edildi. Lütfen yeniden başlatın.")

    if not approve:
        pending.status = TransferStatus.CANCELLED
        pending.decided_at = now
        return transfer_summary(pending, account)

    _check_transfer_rules(db, customer_id, account, pending.to_iban, pending.amount, now)
    account.balance -= pending.amount
    label = f"Giden transfer - {pending.recipient_name}"
    if pending.description:
        label += f" ({pending.description})"
    db.add(Transaction(account_id=account.id, booked_at=now, amount=-pending.amount,
                       description=label[:200], category="transfer"))

    # Internal transfer: credit the receiving BankMate account as well.
    target = db.scalars(select(Account).where(Account.iban == pending.to_iban)).first()
    if target is not None:
        target.balance += pending.amount
        db.add(Transaction(account_id=target.id, booked_at=now, amount=pending.amount,
                           description="Gelen transfer"[:200], category="transfer_in"))

    pending.status = TransferStatus.COMPLETED
    pending.decided_at = now
    result = transfer_summary(pending, account)
    result["new_balance"] = _money(account.balance)
    return result
