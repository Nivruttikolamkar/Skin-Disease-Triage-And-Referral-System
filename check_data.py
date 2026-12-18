import os
import sqlite3
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

# Purana SQLite backup
sq = sqlite3.connect("instance/database_backup.db")
tables = [r[0] for r in sq.execute("SELECT name FROM sqlite_master WHERE type='table'")]
print("SQLite backup me tables:", tables)
for t in tables:
    n = sq.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
    print("  SQLite", t, "->", n, "rows")

# Naya PostgreSQL
pg = create_engine(os.getenv("DATABASE_URL"))
with pg.connect() as c:
    pg_tables = [r[0] for r in c.execute(text(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='public'"))]
    print("PostgreSQL me tables:", pg_tables)
    for t in pg_tables:
        n = c.execute(text(f'SELECT COUNT(*) FROM "{t}"')).scalar()
        print("  PostgreSQL", t, "->", n, "rows")