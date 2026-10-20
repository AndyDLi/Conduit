"""Open setup connections while keeping generated SQL on its later restricted role."""

import psycopg


def connect():
    """Read standard PG environment settings without logging credentials."""
    try:
        return psycopg.connect(connect_timeout=5, application_name='conduit_setup')
    except psycopg.OperationalError:
        # Keep credentials out of the error message.
        raise RuntimeError('Database connection failed. Check PG settings and service availability.') from None
