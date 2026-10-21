"""Generate, verify, and load the approved document corpus from WSL."""

import hashlib
import json
from pathlib import Path
import sys

import psycopg

from conduit.db.connection import connect
from conduit.seed.artifacts import encode, read_dataset, write_dataset
from .generate import COLUMNS, MAX_CHARACTERS, VERSIONS, generate_corpus
from .load import load_corpus
from .validate import validate_corpus


def main():
    root = Path(__file__).resolve().parents[4] / 'data' / 'seeded'
    try:
        source, manifest = read_dataset(root / 'relational')
        records = generate_corpus(source)
        validate_corpus(records, source)
        metadata = {
            'relational_dataset_id': hashlib.sha256(encode(manifest)).hexdigest(),
            'covered_accounts': 200,
            'accounts_without_documents': len(source['accounts']) - 200,
            'max_document_characters': MAX_CHARACTERS,
        }
        write_dataset(root / 'documents', records, columns=COLUMNS, versions=VERSIONS, metadata=metadata)
        with connect() as connection:
            result = load_corpus(connection, root / 'documents', root / 'relational')
        print(json.dumps(dict(result, **metadata), sort_keys=True))
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
        print(f'Corpus load failed: {error}', file=sys.stderr)
        return 1
    except psycopg.Error as error:
        print(f'Corpus load failed (SQLSTATE {error.sqlstate or "unavailable"}). No partial load was committed.',
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
