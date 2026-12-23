"""Generate a realistic but entirely fake bank: customers, accounts and 90 days of activity."""

import random
from datetime import datetime, timedelta
from decimal import Decimal

from faker import Faker
from sqlalchemy.orm import Session

from bankmate.models import Account, Customer, Transaction

BANK_CODE = "00099"  # fictional bank code

# Fictional people with common names, so the demo's customer list reads naturally.
CUSTOMER_NAMES = [
    "Elif Yılmaz", "Mehmet Kaya", "Zeynep Demir", "Ahmet Şahin",
    "Ayşe Çelik", "Mustafa Yıldız", "Merve Aydın", "Emre Arslan",
    "Selin Doğan", "Burak Kılıç", "Ece Aslan", "Can Koç",
    "Deniz Kurt", "Murat Özdemir", "İrem Polat", "Kerem Erdoğan",
    "Ceren Güneş", "Oğuz Aksoy", "Buse Çetin", "Onur Taş",
]

SPENDING = {
    "market": (["Migros", "A101", "BİM", "Şok", "CarrefourSA"], (80, 1800)),
    "restoran": (["Yemeksepeti", "Getir Yemek", "Kahve Dünyası", "Starbucks", "Lokanta"], (60, 900)),
    "ulaşım": (["İstanbulkart Dolum", "BiTaksi", "Shell", "Opet", "Pegasus"], (30, 2500)),
    "fatura": (["İGDAŞ Doğalgaz", "CK Enerji", "Turkcell", "Türk Telekom İnternet", "İSKİ Su"], (150, 1600)),
    "eğlence": (["Netflix", "Spotify", "Biletix", "Cinemaximum", "Steam"], (60, 1200)),
    "giyim": (["Zara", "LC Waikiki", "Trendyol", "Koton", "Decathlon"], (200, 3500)),
    "sağlık": (["Eczane", "Acıbadem Hastanesi", "Optik"], (80, 2500)),
}


def make_tr_iban(account_no: int) -> str:
    bban = BANK_CODE + "0" + f"{account_no:016d}"
    numeric = "".join(str(int(c, 36)) for c in bban + "TR00")
    check = 98 - int(numeric) % 97
    return f"TR{check:02d}{bban}"


def make_tckn(rng: random.Random) -> str:
    d = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(8)]
    tenth = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d.append(tenth)
    d.append(sum(d) % 10)
    return "".join(map(str, d))


def seed(db: Session, n_customers: int = 20, random_seed: int = 42, now: datetime | None = None) -> None:
    rng = random.Random(random_seed)
    fake = Faker("tr_TR")
    fake.seed_instance(random_seed)
    now = now or datetime.now()
    account_no = 1000

    for i in range(n_customers):
        name = CUSTOMER_NAMES[i % len(CUSTOMER_NAMES)]
        customer = Customer(
            full_name=name,
            national_id=make_tckn(rng),
            email=fake.email(),
            segment=rng.choice(["bireysel", "bireysel", "bireysel", "premium"]),
        )
        db.add(customer)
        db.flush()

        account_specs = [("Vadesiz TL Hesabı", "TRY")]
        if rng.random() < 0.5:
            account_specs.append(("Birikim Hesabı", "TRY"))
        if rng.random() < 0.3:
            account_specs.append(("Döviz Hesabı", "USD"))

        for acc_name, currency in account_specs:
            account_no += 1
            balance = Decimal(rng.randint(2_000, 150_000)) if currency == "TRY" else Decimal(rng.randint(100, 8_000))
            account = Account(customer_id=customer.id, iban=make_tr_iban(account_no), name=acc_name,
                              currency=currency, balance=balance)
            db.add(account)
            db.flush()
            if acc_name == "Vadesiz TL Hesabı":
                _add_activity(db, rng, account, now)
    db.flush()


def _add_activity(db: Session, rng: random.Random, account: Account, now: datetime) -> None:
    salary = Decimal(rng.randint(28_000, 95_000))
    for months_ago in range(3):
        pay_day = (now - timedelta(days=30 * months_ago)).replace(day=15, hour=9, minute=0, second=0, microsecond=0)
        if pay_day <= now:
            db.add(Transaction(account_id=account.id, booked_at=pay_day, amount=salary,
                               description="Maaş ödemesi", category="maaş"))
    for _ in range(rng.randint(45, 80)):
        category = rng.choice(list(SPENDING))
        merchants, (low, high) = SPENDING[category]
        booked = now - timedelta(days=rng.uniform(0, 90), hours=rng.uniform(0, 12))
        db.add(Transaction(account_id=account.id, booked_at=booked.replace(microsecond=0),
                           amount=-Decimal(rng.randint(low * 100, high * 100)) / 100,
                           description=rng.choice(merchants), category=category))
