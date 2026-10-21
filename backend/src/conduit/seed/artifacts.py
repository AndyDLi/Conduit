"""Store and verify records without overwriting existing datasets."""

import hashlib
import json
from pathlib import Path

from .generate import DATASET_VERSION, REFERENCE_DATE, TIMEZONE

COLUMNS = {
    'accounts': ('account_id', 'name', 'industry'),
    'contracts': ('contract_id', 'account_id', 'annual_value_usd', 'start_date', 'end_date', 'renewal_date'),
    'support_tickets': ('ticket_id', 'account_id', 'subject', 'opened_on', 'closed_on'),
}
VERSIONS = {'dataset_version': DATASET_VERSION, 'schema_version': 'schema-v1', 'definitions_version': 'definitions-v1'}


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def write_dataset(directory, records, seed=42, *, columns=COLUMNS, versions=VERSIONS, metadata=None):
    directory = Path(directory)
    files = {name + '.jsonl': b''.join(encode(row) for row in records[name]) for name in columns}
    manifest = dict(
        versions,
        seed=seed,
        reference_date=REFERENCE_DATE.isoformat(),
        timezone=TIMEZONE,
        counts={name: len(records[name]) for name in columns},
        hashes={name: hashlib.sha256(files[name + '.jsonl']).hexdigest() for name in columns},
    )
    manifest.update(metadata or {})
    files['manifest.json'] = encode(manifest)

    # Accept a repeat only when every artifact is identical.
    if directory.exists():
        if not directory.is_dir() or {p.name for p in directory.iterdir()} != set(files):
            raise ValueError('Refusing an existing artifact path with different files.')
        if any((directory / name).read_bytes() != content for name, content in files.items()):
            raise ValueError('Refusing existing artifacts with different contents.')
        return
    directory.mkdir(parents=True)
    for name, content in files.items():
        with (directory / name).open('xb') as output:
            output.write(content)


def read_dataset(directory, *, columns=COLUMNS, versions=VERSIONS):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if any(manifest.get(key) != value for key, value in versions.items()):
        raise ValueError('Unsupported dataset, schema, or definitions version.')
    if manifest.get('reference_date') != REFERENCE_DATE.isoformat() or manifest.get('timezone') != TIMEZONE:
        raise ValueError('The dataset reference date or timezone differs from the approved snapshot.')
    records = {}
    for name, fields in columns.items():
        content = (directory / (name + '.jsonl')).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest['hashes'][name]:
            raise ValueError(f'Dataset hash mismatch for {name}.')
        rows = [json.loads(line) for line in content.decode('utf-8').splitlines()]
        if len(rows) != manifest['counts'][name] or any(set(row) != set(fields) for row in rows):
            raise ValueError(f'Dataset count or fields mismatch for {name}.')
        records[name] = rows
    return records, manifest
