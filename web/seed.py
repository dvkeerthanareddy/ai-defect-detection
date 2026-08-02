"""Create the database schema and the initial accounts.

    python -m web.seed                 # create demo accounts if absent
    python -m web.seed --reset         # wipe and recreate (destructive)
    python -m web.seed --admin-password '...'

Demo passwords are printed, not hidden: this is a portfolio system and a
reviewer needs to be able to sign in as each role to see the access separation.
For any real deployment, pass ``--admin-password`` and create the other accounts
through the admin UI instead.
"""

from __future__ import annotations

import argparse
import sys

from sqlalchemy import select

from web.config import settings
from web.database import SessionLocal, engine, init_database
from web.models import Base, Role, User
from web.security import hash_password

DEMO_ACCOUNTS = [
    {
        "username": "admin",
        "full_name": "Keerthana Reddy",
        "email": "admin@ferroscan.example",
        "role": Role.ADMIN,
        "password": "Admin!2345",
    },
    {
        "username": "qa.manager",
        "full_name": "Ravi Menon",
        "email": "qa@ferroscan.example",
        "role": Role.QA_MANAGER,
        "password": "Review!2345",
    },
    {
        "username": "operator",
        "full_name": "Anita Sharma",
        "email": "operator@ferroscan.example",
        "role": Role.OPERATOR,
        "password": "Operate!2345",
    },
]


def seed(reset: bool = False, admin_password: str | None = None) -> None:
    if reset:
        print("Dropping every table (--reset) ...")
        Base.metadata.drop_all(bind=engine)

    init_database()

    created, skipped = [], []
    with SessionLocal() as session:
        for spec in DEMO_ACCOUNTS:
            existing = session.scalar(
                select(User).where(User.username == spec["username"])
            )
            if existing is not None:
                skipped.append(spec["username"])
                continue

            password = spec["password"]
            if spec["role"] is Role.ADMIN and admin_password:
                password = admin_password

            session.add(
                User(
                    username=spec["username"],
                    full_name=spec["full_name"],
                    email=spec["email"],
                    role=spec["role"],
                    password_hash=hash_password(password),
                )
            )
            created.append((spec["username"], spec["role"], password))

        session.commit()

    print(f"\nDatabase: {settings.database_url}")
    if created:
        print(f"\nCreated {len(created)} account(s):\n")
        print(f"  {'username':<14}{'role':<16}password")
        print("  " + "-" * 46)
        for username, role, password in created:
            shown = password if admin_password is None or role is not Role.ADMIN else "(as provided)"
            print(f"  {username:<14}{role.label:<16}{shown}")
    if skipped:
        print(f"\nAlready present, left untouched: {', '.join(skipped)}")

    if created and admin_password is None:
        print(
            "\nThese are demo credentials for a portfolio deployment.\n"
            "Before exposing this app publicly: set SECRET_KEY, run with\n"
            "APP_ENV=production, and replace these passwords."
        )
    print("\nStart the server with:\n  uvicorn web.main:app --reload")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="drop all tables first — destroys every inspection and audit record",
    )
    parser.add_argument(
        "--admin-password",
        default=None,
        help="set the admin password instead of using the demo default",
    )
    args = parser.parse_args()

    if args.reset:
        confirmation = input(
            "This deletes all users, inspections and audit history. Type 'yes': "
        )
        if confirmation.strip().lower() != "yes":
            print("Aborted.")
            sys.exit(1)

    seed(reset=args.reset, admin_password=args.admin_password)


if __name__ == "__main__":
    main()
