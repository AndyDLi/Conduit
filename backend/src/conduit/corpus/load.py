"""Load stored documents against the matching relational snapshot."""

from conduit.seed.artifacts import read_dataset
from conduit.seed.load import load_records
from .generate import COLUMNS, VERSIONS
from .validate import validate_corpus


def load_corpus(connection, directory, relational_directory):
    parents, source = read_dataset(relational_directory)
    records, manifest = read_dataset(directory, columns=COLUMNS, versions=VERSIONS)
    if any(manifest.get(key) != source.get(key) for key in ('dataset_version', 'seed', 'reference_date', 'timezone')):
        raise ValueError('Corpus snapshot differs from the relational source.')
    validate_corpus(records, parents)
    result = load_records(connection, records, manifest, columns=COLUMNS, parents=parents)
    return dict(result, corpus_version=manifest['corpus_version'])
