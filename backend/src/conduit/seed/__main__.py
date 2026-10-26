"""Generate and load the approved relational snapshot from WSL."""

from pathlib import Path
import json
import sys

import psycopg

from conduit.db.connection import connect
from .artifacts import write_dataset
from .generate import generate
from .load import load_dataset


def main():
    directory = Path(__file__).resolve().parents[4] / 'data' / 'seeded' / 'relational'
    try:
        write_dataset(directory, generate())
        with connect() as connection:
            print(json.dumps(load_dataset(connection, directory), sort_keys=True))
    except (RuntimeError, ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except psycopg.Error as error:
        print(
            f'Dataset load failed (SQLSTATE {error.sqlstate or "unavailable"}). No partial load was committed.',
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
