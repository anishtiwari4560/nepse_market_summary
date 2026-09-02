"""
Email configuration for the NEPSE report mailer.

Credentials are resolved in this order:
  1. MAIL_SECRETS environment variable — a single secret whose value
     is the .env-format text itself, e.g.:
         EMAIL_USER=replyno271@gmail.com
         EMAIL_PASSWORD=tixxxxxxxxxxxxxsn
     This is how it's supplied in GitHub Actions (see the workflow
     yaml) — one repo secret holds both lines, so nothing is ever
     written to disk in CI.
  2. A local .env file at the project root — used for local runs on
     your own machine, e.g. Task Scheduler.

If MAIL_SECRETS is set, it always takes priority over the local .env
file, so a CI run never accidentally picks up a developer's local
values.
"""

import os
from io import StringIO
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

# email_config.py lives at src\email\email_config.py, so the project
# root .env is two levels up. Pointing at it explicitly (instead of a
# bare load_dotenv(), which only searches upward from the current
# working directory) means the .env is found no matter where this
# script is run from — a Task Scheduler job's working directory is
# often not the project root, which silently leaves EMAIL_USER /
# EMAIL_PASSWORD unset.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

_mail_secrets_raw = os.getenv("MAIL_SECRETS")

if _mail_secrets_raw:
    # Running in CI (e.g. GitHub Actions) — parse the secret's text
    # as if it were the contents of a .env file, without touching disk.
    _parsed = dotenv_values(stream=StringIO(_mail_secrets_raw))
    EMAIL_USER = _parsed.get("EMAIL_USER")
    EMAIL_PASSWORD = _parsed.get("EMAIL_PASSWORD")
else:
    # Local run — fall back to the .env file on disk.
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    EMAIL_USER = os.getenv("EMAIL_USER")
    EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")

# ==========================================
# RECIPIENTS
# ==========================================

RECIPIENTS = [
    "anitiw43@gmail.com","roshanach1@gmail.com"
]

# ==========================================
# SMTP SETTINGS
# ==========================================

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
