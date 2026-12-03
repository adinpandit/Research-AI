from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

from app.config import settings


def create_db_pool() -> ConnectionPool:

    pool = ConnectionPool(
        conninfo=settings.DATABASE_URL,
        min_size=1,
        max_size=10,
        kwargs={
            "row_factory": dict_row,
        },
        open=False,
    )

    return pool
