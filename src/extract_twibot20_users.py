"""TwiBot-20-Format22 stores users and tweets together in one 5.8 GB node.json.
Loading it whole needs far more RAM than a laptop has, so we stream it and keep
only user nodes (ids starting with "u"), writing them to user.json so that
build_features.py can treat TwiBot-20 exactly like TwiBot-22.

Usage: python src/extract_twibot20_users.py
"""
import json
from decimal import Decimal
from pathlib import Path

import ijson

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "TwiBot-20"


def _plain(o):
    if isinstance(o, Decimal):
        return int(o) if o == int(o) else float(o)
    raise TypeError(type(o))


def main() -> None:
    n = 0
    with open(RAW / "node.json", "rb") as f, open(RAW / "user.json", "w") as out:
        out.write("[")
        for node in ijson.items(f, "item"):
            if not str(node.get("id", "")).startswith("u"):
                continue
            out.write(("," if n else "") + json.dumps(node, default=_plain))
            n += 1
        out.write("]")
    print(f"wrote {n:,} users to {RAW / 'user.json'}")


if __name__ == "__main__":
    main()
