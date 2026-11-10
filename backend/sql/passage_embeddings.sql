CREATE TABLE public.passage_embeddings (
    document_id text NOT NULL,
    passage_number integer NOT NULL,
    embedding public.vector(384) NOT NULL CHECK (public.vector_norm(embedding) > 0),
    model_tag text NOT NULL,
    model_digest text NOT NULL,
    corpus_version text NOT NULL,
    PRIMARY KEY (document_id, passage_number),
    FOREIGN KEY (document_id, passage_number) REFERENCES public.document_passages (document_id, passage_number)
);
