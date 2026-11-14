CREATE TABLE {table} (
    document_id text NOT NULL,
    passage_number integer NOT NULL,
    embedding public.vector(1536) NOT NULL CHECK (public.vector_norm(embedding) > 0),
    model_tag text NOT NULL,
    input_format text NOT NULL,
    source_snapshot text NOT NULL,
    corpus_version text NOT NULL,
    PRIMARY KEY (document_id, passage_number),
    FOREIGN KEY (document_id, passage_number) REFERENCES public.document_passages (document_id, passage_number)
);
