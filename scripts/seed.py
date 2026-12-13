"""Create tables and fill the database with fake customers.

Usage: python -m scripts.seed [--customers 20] [--reset]
"""

import argparse

from bankmate.bank.seed import seed
from bankmate.db import Base, get_engine, make_session_factory, session_scope
from bankmate import models  # noqa: F401  (registers tables)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=20)
    parser.add_argument("--reset", action="store_true", help="drop and recreate banking tables")
    args = parser.parse_args()

    engine = get_engine()
    if args.reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with session_scope(make_session_factory(engine)) as db:
        if db.query(models.Customer).count() and not args.reset:
            print("Database already seeded; use --reset to start over.")
            return
        seed(db, n_customers=args.customers)
    print(f"Seeded {args.customers} customers.")


if __name__ == "__main__":
    main()
