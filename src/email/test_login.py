# ==========================================
# STANDALONE LOGIN TEST
# ==========================================
"""
Tests Gmail SMTP login with a hardcoded App Password, bypassing
.env / email_config.py entirely. This isolates whether the problem is:
  - the App Password itself (Google-side), or
  - something in how .env is being loaded/parsed.

USAGE:
  1. Paste your App Password below (no spaces).
  2. Run: python test_login.py
  3. Delete this file (or at least clear the password) once done —
     do not commit it or leave the password sitting in plain text.
"""

import smtplib

EMAIL_USER = "replyno271@gmail.com"
EMAIL_PASSWORD = "tihslpjizuubposn"  # <-- paste fresh from Google here

if EMAIL_PASSWORD == "PASTE_APP_PASSWORD_HERE_NO_SPACES":
    raise SystemExit("Edit this file and paste your actual App Password first.")

print(f"Testing login as: {EMAIL_USER}")
print(f"Password length: {len(EMAIL_PASSWORD)} (should be 16)")

try:
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(EMAIL_USER, EMAIL_PASSWORD)
    print("Login OK")
except smtplib.SMTPAuthenticationError as exc:
    print("Login FAILED")
    print(exc)