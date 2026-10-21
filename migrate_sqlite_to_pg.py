import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, MetaData, text

load_dotenv()

# Purana (SQLite) data wali asli file
src = create_engine(
    "sqlite:///C:/Users/VICTUS/Videos/Final_year_project/instance/database_backup.db"
)
# Naya PostgreSQL database
dst = create_engine(os.getenv("DATABASE_URL"))

src_meta = MetaData()
src_meta.reflect(bind=src)

dst_meta = MetaData()
dst_meta.reflect(bind=dst)

print("SQLite me tables:", [t.name for t in src_meta.sorted_tables])
print("PostgreSQL me tables:", [t.name for t in dst_meta.sorted_tables])

# sorted_tables: pehle parent (user), phir child (case)
for table in src_meta.sorted_tables:
    if table.name not in dst_meta.tables:
        print("Skip (PostgreSQL me nahi hai):", table.name)
        continue

    with src.connect() as s:
        rows = [dict(r._mapping) for r in s.execute(table.select())]

    if rows:
        with dst.begin() as d:
            d.execute(dst_meta.tables[table.name].insert(), rows)

    print(table.name, "->", len(rows), "rows copy hui")

# Auto-increment counter ko aage badhao
with dst.begin() as d:
    for t in dst_meta.sorted_tables:
        if "id" in t.columns:
            d.execute(text(
                f"SELECT setval(pg_get_serial_sequence('\"{t.name}\"', 'id'), "
                f"COALESCE((SELECT MAX(id) FROM \"{t.name}\"), 1))"
            ))

print("Migration complete")