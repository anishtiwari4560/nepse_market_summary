
# ==========================================
# EMAIL SENDER
# ==========================================

"""
Sends the NEPSE daily report HTML files to the
recipients configured in email_config.py.

Attachments:
1. Today's NEPSE summary HTML
2. Latest broker analysis HTML

Online report:
https://anish00ti.github.io/nepse_data_scrapping/

Run:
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


# ==========================================
# EMAIL SETTINGS
# ==========================================

SENDER_NAME = "NEPSE Daily Report"

REPORT_WEBSITE = (
    "https://anish00ti.github.io/nepse_data_scrapping/"
)


# ==========================================
# PROJECT PATHS
# ==========================================

# This file:
# E:\nepse-market-report\src\email\email_sender.py

# Project root:
# E:\nepse-market-report

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORTS_DIR = PROJECT_ROOT / "reports"

# Broker reports:
# E:\nepse-market-report\reports\html_report

BROKER_REPORT_DIR = REPORTS_DIR / "html_report"


# ==========================================
# EMAIL CREDENTIALS
# ==========================================

_EMAIL_USER = (EMAIL_USER or "").strip()

_EMAIL_PASSWORD = (
    (EMAIL_PASSWORD or "")
    .strip()
    .replace(" ", "")
)


# ==========================================
# ATTACHMENT MIME TYPES
# ==========================================

_ATTACHMENT_MIME_TYPES = {
    ".html": ("text", "html"),
    ".htm": ("text", "html"),
}


# ==========================================
# SEND EMAIL FUNCTION
# ==========================================

def send_report(
    subject,
    body,
    html_body=None,
    attachment_paths=None,
):
    """
    Send email to all configured recipients.
    """

    # ------------------------------------------
    # Validate credentials
    # ------------------------------------------

    if not _EMAIL_USER or not _EMAIL_PASSWORD:
        raise ValueError(
            "EMAIL_USER or EMAIL_PASSWORD is missing.\n"
            f"Checked: {ENV_PATH}"
        )

    if len(_EMAIL_PASSWORD) != 16:
        raise ValueError(
            f"EMAIL_PASSWORD is "
            f"{len(_EMAIL_PASSWORD)} characters after "
            f"removing spaces.\n"
            "Gmail App Password should be 16 characters."
        )

    if not RECIPIENTS:
        raise ValueError(
            "No email recipients configured."
        )


    # ------------------------------------------
    # Create email
    # ------------------------------------------

    message = EmailMessage()

    message["From"] = formataddr(
        (
            SENDER_NAME,
            _EMAIL_USER,
        )
    )

    message["Reply-To"] = _EMAIL_USER

    message["To"] = ", ".join(RECIPIENTS)

    message["Subject"] = subject

    message.set_content(body)


    # ------------------------------------------
    # Add HTML email body
    # ------------------------------------------

    if html_body:

        message.add_alternative(
            html_body,
            subtype="html",
        )


    # ------------------------------------------
    # Add attachments
    # ------------------------------------------

    if attachment_paths:

        if isinstance(
            attachment_paths,
            (str, Path),
        ):
            attachment_paths = [
                attachment_paths
            ]

        for attachment_path in attachment_paths:

            attachment_path = Path(
                attachment_path
            )

            if not attachment_path.exists():

                raise FileNotFoundError(
                    f"Attachment not found: "
                    f"{attachment_path}"
                )

            with open(
                attachment_path,
                "rb",
            ) as file:

                file_data = file.read()


            maintype, subtype = (
                _ATTACHMENT_MIME_TYPES.get(
                    attachment_path.suffix.lower(),
                    (
                        "application",
                        "octet-stream",
                    ),
                )
            )


            message.add_attachment(
                file_data,
                maintype=maintype,
                subtype=subtype,
                filename=attachment_path.name,
            )


    # ------------------------------------------
    # Send through Gmail SMTP
    # ------------------------------------------

    try:

        with smtplib.SMTP_SSL(
            SMTP_HOST,
            SMTP_PORT,
        ) as smtp:

            smtp.login(
                _EMAIL_USER,
                _EMAIL_PASSWORD,
            )

            smtp.send_message(
                message
            )


    except smtplib.SMTPAuthenticationError as exc:

        raise smtplib.SMTPAuthenticationError(
            exc.smtp_code,
            (
                exc.smtp_error
                + b"\n\n"
                + b"Gmail authentication failed.\n"
                + b"Make sure you are using a valid "
                + b"16-character Gmail App Password."
            ),
        ) from exc


    print()
    print("Email sent successfully.")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    # ==========================================
    # TODAY
    # ==========================================

    today = date.today()

    display_date = (
        f"{today:%B %d, %Y}"
    )


    # ==========================================
    # TODAY'S SUMMARY HTML
    # ==========================================

    summary_html = (
        REPORTS_DIR
        / f"{today:%Y-%m-%d}-nepse_summary.html"
    )


    # ==========================================
    # CHECK BROKER DIRECTORY
    # ==========================================

    if not BROKER_REPORT_DIR.exists():

        raise FileNotFoundError(
            "Broker report directory does not exist:\n"
            f"{BROKER_REPORT_DIR}"
        )


    # ==========================================
    # FIND BROKER HTML FILES
    # ==========================================

    broker_html_files = [
        file
        for file in BROKER_REPORT_DIR.glob("*.html")
        if file.is_file()
    ]


    if not broker_html_files:

        raise FileNotFoundError(
            "No broker analysis HTML report found in:\n"
            f"{BROKER_REPORT_DIR}"
        )


    # ==========================================
    # FIND MOST RECENT BROKER REPORT
    # ==========================================

    latest_broker_report = max(
        broker_html_files,
        key=lambda file: file.stat().st_mtime,
    )


    print()
    print("Latest broker report:")
    print(
        f"  {latest_broker_report}"
    )


    # ==========================================
    # BUILD ATTACHMENT LIST
    # ==========================================

    attachment_paths = []


    # ------------------------------------------
    # Add today's summary HTML
    # ------------------------------------------

    if summary_html.exists():

        attachment_paths.append(
            summary_html
        )

    else:

        print()
        print(
            "Warning: Today's summary HTML "
            "was not found:"
        )

        print(
            f"  {summary_html}"
        )


    # ------------------------------------------
    # Add latest broker HTML
    # ------------------------------------------

    attachment_paths.append(
        latest_broker_report
    )


    # ==========================================
    # DISPLAY ATTACHMENTS
    # ==========================================

    print()
    print("Attachments:")

    for attachment in attachment_paths:

        print(
            f"  - {attachment.name}"
        )


    # ==========================================
    # EMAIL SUBJECT
    # ==========================================

    subject = (
        f"NEPSE Market Summary — "
        f"{display_date} | "
        f"{REPORT_WEBSITE}"
    )


    # ==========================================
    # PLAIN TEXT BODY
    # ==========================================

    plain_body = (
        f"Hi,\n\n"
        f"Please find attached today's "
        f"NEPSE market reports for "
        f"{display_date}.\n\n"
        f"View the latest NEPSE reports online:\n"
        f"{REPORT_WEBSITE}\n\n"
        f"The attachments include:\n"
        f"- Today's NEPSE market summary HTML "
        f"(if available)\n"
        f"- Latest broker analysis HTML report\n\n"
        f"Best regards,\n"
        f"{SENDER_NAME}"
    )


    # ==========================================
    # HTML BODY
    # ==========================================

    html_body = f"""
<html>

<head>
    <meta charset="UTF-8">
    <title>NEPSE Daily Report</title>
</head>

<body
    style="
        font-family: Arial, sans-serif;
        color: #222;
        line-height: 1.5;
        margin: 0;
        padding: 20px;
    "
>

    <p>Hi,</p>

    <p>
        Please find attached today's
        <strong>NEPSE market reports</strong>
        for
        <strong>{display_date}</strong>.
    </p>


    <p>
        The attachments include:
    </p>


    <ul>

        <li>
            Today's NEPSE market summary HTML
            (if available)
        </li>

        <li>
            Latest broker analysis HTML report
        </li>

    </ul>


    <p>
        You can also view the latest reports
        online:
    </p>


    <p>

        <a
            href="{REPORT_WEBSITE}"
            style="
                display: inline-block;
                padding: 11px 20px;
                background-color: #0066cc;
                color: #ffffff;
                text-decoration: none;
                border-radius: 5px;
                font-weight: bold;
            "
        >
            View NEPSE Reports
        </a>

    </p>


    <p>

        <a href="{REPORT_WEBSITE}">
            {REPORT_WEBSITE}
        </a>

    </p>


    <p>
        Best regards,<br>
        <strong>{SENDER_NAME}</strong>
    </p>


    <hr
        style="
            border: none;
            border-top: 1px solid #ddd;
            margin: 24px 0;
        "
    >


    <p
        style="
            font-size: 12px;
            color: #888;
        "
    >
        You're receiving this because you're
        subscribed to the NEPSE daily market
        report. This is an automated message —
        replies to this address may not be
        monitored.
    </p>

</body>

</html>
"""


    # ==========================================
    # SEND EMAIL
    # ==========================================

    send_report(
        subject=subject,
        body=plain_body,
        html_body=html_body,
        attachment_paths=attachment_paths,
    )






