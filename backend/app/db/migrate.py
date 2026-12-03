from pathlib import Path
import psycopg
from app.config import settings

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

def run_migrations():

    with psycopg.connect(settings.DATABASE_URL) as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(255) PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )

            migration_files = sorted(
                MIGRATIONS_DIR.glob("*.sql")
            )

            for migration_file in migration_files:

                version = migration_file.name

                cur.execute(
                    """
                    SELECT version
                    FROM schema_migrations
                    WHERE version = %s
                    """,
                    (version,)
                )

                if cur.fetchone():
                    print(f"Already applied: {version}")
                    continue

                print(f"Applying migration: {version}")

                sql = migration_file.read_text(
                    encoding="utf-8"
                )

                with conn.transaction():

                    cur.execute(sql, prepare=False)

                    cur.execute(
                        """
                        INSERT INTO schema_migrations (version)
                        VALUES (%s)
                        """,
                        (version,)
                    )

                print(f"Successfully applied: {version}")

    print("All migrations completed.")


if __name__ == "__main__":
    run_migrations()
