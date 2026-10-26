"""Read and write the fixed source records and small snapshot metadata."""

import json
from pathlib import Path

from .generate import DATASET_VERSION, REFERENCE_DATE, TIMEZONE

COLUMNS = {
    'accounts': ('account_id', 'name', 'industry'),
    'contracts': ('contract_id', 'account_id', 'annual_value_usd', 'start_date', 'end_date', 'renewal_date'),
    'support_tickets': ('ticket_id', 'account_id', 'subject', 'opened_on', 'closed_on'),
}
VERSIONS = {'dataset_version': DATASET_VERSION}


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def write_dataset(directory, records, seed=42, *, columns=COLUMNS, versions=VERSIONS, metadata=None):
    directory = Path(directory)
    manifest = dict(versions, seed=seed, reference_date=REFERENCE_DATE.isoformat(), timezone=TIMEZONE,
                    counts={name: len(records[name]) for name in columns})
    manifest.update(metadata or {})
    names = {name + '.jsonl' for name in columns} | {'manifest.json'}
    if directory.exists():
        if not directory.is_dir() or {p.name for p in directory.iterdir()} != names:
            raise ValueError('Refusing an existing artifact path with different files.')
        existing, saved = read_dataset(directory, columns=columns, versions=versions)
        if existing != records or any(saved.get(key) != value for key, value in manifest.items()):
            raise ValueError('Refusing existing artifacts with different contents.')
        return
    directory.mkdir(parents=True)
    for name in columns:
        with (directory / (name + '.jsonl')).open('xb') as output:
            for row in records[name]:
                output.write(encode(row))
    (directory / 'manifest.json').write_bytes(encode(manifest))


def read_dataset(directory, *, columns=COLUMNS, versions=VERSIONS):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if any(manifest.get(key) != value for key, value in versions.items()):
        raise ValueError('Unsupported dataset version.')
    if manifest.get('reference_date') != REFERENCE_DATE.isoformat() or manifest.get('timezone') != TIMEZONE:
        raise ValueError('The dataset reference date or timezone differs from the snapshot.')
    records = {}
    for name, fields in columns.items():
        rows = [json.loads(line) for line in (directory / (name + '.jsonl')).read_text(encoding='utf-8').splitlines()]
        if len(rows) != manifest['counts'][name] or any(not isinstance(row, dict) or set(row) != set(fields)
                                                     for row in rows):
            raise ValueError(f'Dataset count or fields mismatch for {name}.')
        records[name] = rows
    return records, manifest
