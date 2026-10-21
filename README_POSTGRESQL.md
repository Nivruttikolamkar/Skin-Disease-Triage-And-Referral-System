# 🐘 PostgreSQL Migration Guide: DermAI Triage

This document describes how **DermAI Triage** was migrated from **SQLite** to **PostgreSQL**, what changed in the project, and how to set it up from scratch on a new machine.

---

## 📌 Table of Contents

- [Why PostgreSQL](#-why-postgresql)
- [Summary of Changes](#-summary-of-changes)
- [Prerequisites](#-prerequisites)
- [Setup Guide](#-setup-guide)
- [Environment Variables](#-environment-variables)
- [Migrating Existing SQLite Data](#-migrating-existing-sqlite-data-optional)
- [Verifying the Setup](#-verifying-the-setup)
- [Security Notes](#-security-notes)
- [Troubleshooting](#-troubleshooting)
- [Working in a Team](#-working-in-a-team)

---

## 🎯 Why PostgreSQL

| | SQLite (before) | PostgreSQL (now) |
| :--- | :--- | :--- |
| Type | Single local file | Database server |
| Concurrent users | Limited | Handles many users at once |
| Data integrity | Basic | Strict types and constraints |
| Deployment | Hard to host online | Works with Render, Railway, Neon, Supabase |
| Production use | Not recommended | Industry standard |

The Flask code uses **Flask-SQLAlchemy**, so the models stayed almost unchanged. Only the connection configuration and setup scripts changed.

---

## 🔄 Summary of Changes

### New files

| File | Purpose |
| :--- | :--- |
| `.env` | Stores real secrets locally (**never committed to Git**) |
| `.env.example` | Template of required variables with dummy values (committed) |
| `create_tables.py` | Creates all tables in PostgreSQL using `db.create_all()` |
| `migrate_sqlite_to_pg.py` | One-time script to copy old SQLite data into PostgreSQL |
| `requirements.txt` | Pinned list of all Python dependencies |
| `README_POSTGRESQL.md` | This document |

### Modified files

| File | Change |
| :--- | :--- |
| `app.py` | Database URI now read from the `DATABASE_URL` environment variable instead of a SQLite path. `load_dotenv()` added. |
| `models.py` | Long text fields reviewed and set to `db.Text` where needed (PostgreSQL enforces `String(n)` limits, SQLite does not). |
| `.gitignore` | Now ignores `.env`, `venv/`, `*.db`, `instance/`, and uploaded patient files. |
| `README.md` | Setup section updated to use PostgreSQL. |

### No longer used

| File | Note |
| :--- | :--- |
| `migrate_db.py` | SQLite-specific schema utility. Not needed with PostgreSQL. Kept only as legacy. |
| `instance/database.db` | Old SQLite database. Not read by the app anymore. |

### New dependencies

| Package | Why |
| :--- | :--- |
| `psycopg[binary]` | PostgreSQL driver used by SQLAlchemy |
| `python-dotenv` | Loads variables from the `.env` file |
| `inference-sdk` | Required by `roboflow_api.py` (was missing from the old install command) |

---

## ✅ Prerequisites

- Python 3.10 or higher
- PostgreSQL (tested with version 18) and pgAdmin 4
- Git

---

## ⚙️ Setup Guide

### 1. Install PostgreSQL

Download from https://www.postgresql.org/download/ and install with the defaults (port `5432`). Set a password for the `postgres` superuser and keep it safe.

### 2. Create the database and user

Open **pgAdmin 4 → Servers → PostgreSQL → Query Tool** and run these one at a time:

```sql
CREATE USER dermai_user WITH PASSWORD 'your_strong_password';
```

```sql
CREATE DATABASE dermai_db OWNER dermai_user;
```

Then right-click **`dermai_db` → Query Tool** (the tab title must show `dermai_db`) and run:

```sql
GRANT ALL ON SCHEMA public TO dermai_user;
```

> Use a simple password (letters and numbers). Special characters such as `@`, `#`, `/` must be URL-encoded inside `DATABASE_URL`.

### 3. Create a virtual environment and install dependencies

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### 4. Configure environment variables

```powershell
copy .env.example .env
```

Open `.env` and fill in your real values (see [Environment Variables](#-environment-variables)).

### 5. Create the tables

```powershell
python create_tables.py
```

Ignore the long TensorFlow info messages. Only the last lines matter. Then refresh **`dermai_db → Schemas → public → Tables`** in pgAdmin to see the tables.

### 6. Run the application

```powershell
python app.py
```

Open `http://127.0.0.1:5000/`.

> Always run the app from the terminal where `(venv)` is active. Running it with the VS Code ▶ button can use the global Python instead and cause `ModuleNotFoundError`. Fix this once via `Ctrl+Shift+P → Python: Select Interpreter → venv`.

---

## 🔑 Environment Variables

All secrets live in one `.env` file in the project root. Add as many as you need, one per line, in `NAME=value` format with **no spaces around `=`** and **no quotes**.

```env
# Database
DATABASE_URL=postgresql+psycopg://dermai_user:your_password@localhost:5432/dermai_db

# Flask
SECRET_KEY=change-me

# Google Maps Places API
GOOGLE_MAPS_API_KEY=your_key_here

# Roboflow
ROBOFLOW_API_KEY=your_key_here
```

### Connection string format

```
postgresql+psycopg://  dermai_user  :  your_password  @  localhost  :  5432  /  dermai_db
        ↑                  ↑               ↑               ↑            ↑         ↑
     driver           username         password          host         port    database
```

### Generate a strong `SECRET_KEY`

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

### How `app.py` reads them

```python
import os
from dotenv import load_dotenv

load_dotenv()

app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY')
```

`load_dotenv()` must run **before** any `os.getenv()` call.

---

## 📦 Migrating Existing SQLite Data (optional)

Skip this section if the old database only had test data.

1. Locate the old SQLite file (for example `instance/database_backup.db`).
2. Make sure PostgreSQL tables already exist (`python create_tables.py`) and are empty. If test rows exist, delete the child table first:

   ```sql
   DELETE FROM "case";
   DELETE FROM "user";
   ```

3. Set the correct SQLite path inside `migrate_sqlite_to_pg.py`:

   ```python
   src = create_engine("sqlite:///C:/path/to/instance/database_backup.db")
   ```

4. Run the script **once**:

   ```powershell
   python migrate_sqlite_to_pg.py
   ```

   Expected output:

   ```
   SQLite me tables: ['user', 'case']
   PostgreSQL me tables: ['user', 'case']
   user -> N rows copy hui
   case -> N rows copy hui
   Migration complete
   ```

   If it says `0 rows`, the SQLite path is wrong (SQLite silently creates an empty file when the path does not exist).

The script also resets the auto-increment sequences so new records do not collide with the copied IDs.

Uploaded images and PDFs stay in `static/uploads` and `static/reports`. Only their file paths are stored in the database.

---

## 🔍 Verifying the Setup

1. Start the app and **register a new patient**.
2. In pgAdmin, right-click the users table → **View/Edit Data → All Rows**. The new user should appear.
3. Test the full flow: login, image upload, Grad-CAM result, PDF download, doctor review, admin dashboard.
4. Check no SQLite files are being created:

   ```powershell
   Get-ChildItem -Recurse -Include *.db | Select-Object FullName, Length
   ```

   Only your backup file (if you kept one) should be listed.

---

## 🔐 Security Notes

- **Never commit `.env`.** Confirm with `git ls-files .env` (it should print nothing).
- If a secret was ever pushed to GitHub, treat it as leaked: revoke or restrict it in the provider's dashboard. Removing it from the file does not remove it from Git history.
- Restrict the Google Maps key to the **Places API** only, set a daily quota, and add a billing budget alert.
- `static/uploads/` contains patient images. It is excluded from Git for privacy.
- Never commit real patient data or database dumps containing user records.

Recommended `.gitignore`:

```
.env
venv/
__pycache__/
*.pyc
*.db
instance/
static/uploads/*
static/reports/*
!static/uploads/.gitkeep
!static/reports/.gitkeep
```

---

## 🛠️ Troubleshooting

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `password authentication failed for user "postgres"` | Wrong superuser password | Reset via `pg_hba.conf` (set `trust`, restart service, `ALTER USER`, then revert to `scram-sha-256`) |
| `password authentication failed for user "dermai_user"` | `.env` password differs from the one set in PostgreSQL, or the user does not exist | Run `ALTER USER dermai_user WITH PASSWORD '...'` and match `.env` |
| `role "dermai_user" does not exist` | User was never created | Run `CREATE USER dermai_user WITH PASSWORD '...'` |
| `database "dermai_db" does not exist` | Database not created | `CREATE DATABASE dermai_db OWNER dermai_user;` |
| `permission denied for schema public` | Missing schema grant | Run `GRANT ALL ON SCHEMA public TO dermai_user;` inside `dermai_db` |
| `relation "user" does not exist` | Tables not created | `python create_tables.py` |
| `ModuleNotFoundError: No module named 'psycopg'` | Driver missing | `pip install "psycopg[binary]"` |
| `ModuleNotFoundError: No module named 'psycopg2'` | App launched with global Python | Activate `venv` or select the venv interpreter in VS Code |
| `ModuleNotFoundError: No module named 'inference_sdk'` | Package missing | `pip install inference-sdk` |
| `connection refused` | PostgreSQL service stopped | Start `postgresql-x64-18` in Windows Services |
| `Could not parse SQLAlchemy URL` | `.env` not loaded or malformed | Check `load_dotenv()` order and the `DATABASE_URL` line |
| `duplicate key value violates unique constraint` | Sequences out of sync or script run twice | Re-run the sequence reset (`setval`) or clear the tables and migrate once |
| `venv\Scripts\activate` not recognised | PowerShell needs a path prefix | Use `.\venv\Scripts\Activate.ps1` |

---

## 👥 Working in a Team

- Each teammate runs **their own local PostgreSQL**, so data is **not shared** between laptops.
- Every teammate must: install PostgreSQL → create `dermai_user` and `dermai_db` → copy `.env.example` to `.env` → `pip install -r requirements.txt` → `python create_tables.py`.
- To share one database for demos or final submission, use a free hosted PostgreSQL (Neon or Supabase) and put the same `DATABASE_URL` in everyone's `.env`. No code changes are required.
- If a new column is added to a model later, `db.create_all()` will **not** alter existing tables. Use **Flask-Migrate** (Alembic) for schema changes.

---

## 📎 Quick Command Reference

```powershell
# Activate environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Create tables
python create_tables.py

# (Optional) migrate old data, run only once
python migrate_sqlite_to_pg.py

# Run the app
python app.py

# Refresh dependency list after installing new packages
pip freeze > requirements.txt
```
