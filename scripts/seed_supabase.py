"""Verify Supabase connectivity and seed synthetic demo records into PostgreSQL.

Usage:
    python scripts/seed_supabase.py
    python scripts/seed_supabase.py --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ideve.registry import seed_registry_from_csv
from ideve.supabase_client import check_supabase_connection


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seed IDeve synthetic student/staff records into Supabase PostgreSQL."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing student/issued_id rows before seeding from data/demo_registry.csv.",
    )
    args = parser.parse_args()

    ok, msg = check_supabase_connection()
    if not ok:
        print(f"ERROR: {msg}", file=sys.stderr)
        print(
            "Next steps:\n"
            "  1. Add SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY to .env\n"
            "  2. Run supabase/schema.sql in your Supabase SQL Editor\n"
            "  3. Re-run: python scripts/seed_supabase.py",
            file=sys.stderr,
        )
        return 1

    count = seed_registry_from_csv(force_reset=args.reset)
    print(f"Successfully upserted {count} synthetic records into Supabase (`students` + `issued_ids`).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
