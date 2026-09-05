# ==========================================
# EMAIL SENDER
# ==========================================
"""
Sends the NEPSE daily report (PDF and HTML) to the recipients
configured in email_config.py.

Run directly to email today's report:
    python email_sender.py
"""

import smtplib
from datetime import date
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path

from email_config import (
    RECIPIENTS,
    EMAIL_USER,
    EMAIL_PASSWORD,
    SMTP_HOST,
    SMTP_PORT,
    ENV_PATH,
)

# Display name shown in recipients' inboxes instead of a bare address
# (e.g. "NEPSE Daily Report <replyno271@gmail.com>"). A named sender
# reads as far less spammy than a raw email address alone.
SENDER_NAME = "NEPSE Daily Report"

# This file lives at: E:\nepse-market-report\src\email\email_sender.py
# so the project root is two levels up from here.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"

# ------------------------------------------
# Sanitize credentials
# ------------------------------------------
# Gmail App Passwords are often copy-pasted with a leading/trailing
# space or with the internal spaces Google displays them with
# (e.g. "abcd efgh ijkl mnop"). Both will cause a 535 authentication
# error, so strip whitespace defensively here rather than relying on
# the .env file being perfectly formatted.
_EMAIL_USER = (EMAIL_USER or "").strip()
_EMAIL_PASSWORD = (EMAIL_PASSWORD or "").strip().replace(" ", "")

# File-extension -> (maintype, subtype) used when attaching files, so
# the PDF and HTML reports each get sent with a correct MIME type
# instead of both being forced to application/pdf.
_ATTACHMENT_MIME_TYPES = {
    ".pdf": ("application", "pdf"),
    ".html": ("text", "html"),
    ".htm": ("text", "html"),
}


# ==========================================
# SEND EMAIL FUNCTION
# ==========================================

def send_report(subject, body, html_body=None, attachment_paths=None):
    """
    Send an email to all configured recipients.

    Parameters
    ----------
    subject : str
        Email subject.

    body : str
        Plain-text email body (used as a fallback for clients that
        don't render HTML, and by spam filters that check both parts
        are present and consistent).

    html_body : str, optional
        HTML version of the email body. If provided, the email is
        sent as multipart/alternative with both plain text and HTML.

    attachment_paths : str, Path, or iterable of str/Path, optional
        One file, or a list of files (e.g. the PDF and HTML reports),
        to attach. The MIME type of each attachment is inferred from
        its file extension (.pdf -> application/pdf, .html/.htm ->
        text/html, anything else -> application/octet-stream).
    """

    # ------------------------------------------
    # Validate credentials / recipients
    # ------------------------------------------

    if not _EMAIL_USER or not _EMAIL_PASSWORD:
        raise ValueError(
            "EMAIL_USER or EMAIL_PASSWORD is missing or empty.\n"
            f"Checked: {ENV_PATH}\n"
            "Make sure the file has both values set, with no blank line "
            "after the key, e.g.:\n"
            "  EMAIL_USER=replyno@gmail.com\n"
            "  EMAIL_PASSWORD=abcdabcdabcdabcd\n"
            "Note: Gmail requires a 16-character App Password here, not "
            "your normal account password. Generate one at "
            "https://myaccount.google.com/apppasswords "
            "(2-Step Verification must be turned on first). Remove any "
            "spaces Google shows in the password before pasting it in."
        )

    if len(_EMAIL_PASSWORD) != 16:
        raise ValueError(
            f"EMAIL_PASSWORD is {len(_EMAIL_PASSWORD)} characters after "
            "stripping whitespace, but a Gmail App Password should be "
            "exactly 16 characters. Regenerate one at "
            "https://myaccount.google.com/apppasswords and paste it in "
            "with no spaces."
        )

    if not RECIPIENTS:
        raise ValueError(
            "No email recipients configured."
        )

    # ------------------------------------------
    # Create email
    # ------------------------------------------

    message = EmailMessage()
    message["From"] = formataddr((SENDER_NAME, _EMAIL_USER))
    message["Reply-To"] = _EMAIL_USER
    message["To"] = ", ".join(RECIPIENTS)
    message["Subject"] = subject
    message.set_content(body)

    if html_body:
        message.add_alternative(html_body, subtype="html")

    # ------------------------------------------
    # Add attachment(s)
    # ------------------------------------------

    if attachment_paths:
        # Accept either a single path or a list/tuple of paths, so
        # callers can attach just the PDF, just the HTML, or both.
        if isinstance(attachment_paths, (str, Path)):
            attachment_paths = [attachment_paths]

        for attachment_path in attachment_paths:
            attachment_path = Path(attachment_path)

            if not attachment_path.exists():
                raise FileNotFoundError(
                    f"Attachment not found: {attachment_path}"
                )

            with open(attachment_path, "rb") as file:
                file_data = file.read()

            maintype, subtype = _ATTACHMENT_MIME_TYPES.get(
                attachment_path.suffix.lower(),
                ("application", "octet-stream"),
            )

            message.add_attachment(
                file_data,
                maintype=maintype,
                subtype=subtype,
                filename=attachment_path.name,
            )

    # ------------------------------------------
    # Connect to Gmail SMTP
    # ------------------------------------------

    try:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as smtp:
            smtp.login(_EMAIL_USER, _EMAIL_PASSWORD)
            smtp.send_message(message)
    except smtplib.SMTPAuthenticationError as exc:
        raise smtplib.SMTPAuthenticationError(
            exc.smtp_code,
            (
                exc.smtp_error
                + b"\n\nGmail rejected these credentials. Checklist:\n"
                b"1. 2-Step Verification is ON for this Google account.\n"
                b"2. You're using a 16-char App Password, not the normal "
                b"account password.\n"
                b"3. The App Password has no spaces in the .env file.\n"
                b"4. The App Password hasn't been revoked/regenerated "
                b"since you copied it.\n"
                b"Regenerate at https://myaccount.google.com/apppasswords"
            ),
        ) from exc

    print("Email sent successfully.")


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":
    today = date.today()

    # E:\nepse-market-report\reports\2026-09-02-nepse_summary.pdf
    # E:\nepse-market-report\reports\2026-09-02-nepse_summary.html
    pdf_path = REPORTS_DIR / f"{today:%Y-%m-%d}-nepse_summary.pdf"
    html_path = REPORTS_DIR / f"{today:%Y-%m-%d}-nepse_summary.html"

    # Attach whichever of the two report files were actually
    # generated today, rather than failing outright if one of them
    # (e.g. the PDF) wasn't produced for some reason.
    attachment_paths = [p for p in (pdf_path, html_path) if p.exists()]
    missing = [p for p in (pdf_path, html_path) if not p.exists()]
    if missing:
        print(
            "Warning: the following report file(s) were not found and "
            "will not be attached:\n  " + "\n  ".join(str(p) for p in missing)
        )
    if not attachment_paths:
        raise FileNotFoundError(
            f"Neither report file was found for {today:%Y-%m-%d} in "
            f"{REPORTS_DIR}. Run the report generator first."
        )

    display_date = f"{today:%B %d, %Y}"  # e.g. "September 02, 2026"

    subject = f"NEPSE Market Summary — {display_date}"

    plain_body = (
        f"Hi,\n\n"
        f"Please find attached today's NEPSE market summary for "
        f"{display_date} (PDF and interactive HTML report).\n\n"
        f"This report includes the day's index movement, top gainers "
        f"and losers, and overall trading volume.\n\n"
        f"Best regards,\n"
        f"{SENDER_NAME}"
    )

    html_body = f"""\
<html>
  <body style="font-family: Arial, sans-serif; color: #222; line-height: 1.5;">
    <p>Hi,</p>
    <p>
      Please find attached today's <strong>NEPSE market summary</strong>
      for <strong>{display_date}</strong> (PDF and interactive HTML
      report).
    </p>
    <p>
      This report includes the day's index movement, top gainers and
      losers, and overall trading volume.
    </p>
    <p>
      Best regards,<br>
      {SENDER_NAME}
    </p>
    <hr style="border: none; border-top: 1px solid #ddd; margin: 24px 0;">
    <p style="font-size: 12px; color: #888;">
      You're receiving this because you're subscribed to the NEPSE
      daily market report. This is an automated message — replies to
      this address may not be monitored.
    </p>
  </body>
</html>
"""

    send_report(
        subject=subject,
        body=plain_body,
        html_body=html_body,
        attachment_paths=attachment_paths,
    )