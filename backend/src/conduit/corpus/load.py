"""Validate source identity and load the corpus against locked relational rows."""

import hashlib

from conduit.seed.artifacts import encode, read_dataset
from conduit.seed.load import load_records
from .generate import COLUMNS, VERSIONS
from .validate import validate_corpus


def load_corpus(connection, directory, relational_directory):
    parents, source = read_dataset(relational_directory)
    records, manifest = read_dataset(directory, columns=COLUMNS, versions=VERSIONS)
    if manifest.get('relational_dataset_id') != hashlib.sha256(encode(source)).hexdigest():
        raise ValueError('Corpus source identity differs from the relational manifest.')
    validate_corpus(records, parents, manifest['seed'])
    result = load_records(connection, records, manifest, columns=COLUMNS, parents=parents)
    return dict(result, corpus_version=manifest['corpus_version'])
