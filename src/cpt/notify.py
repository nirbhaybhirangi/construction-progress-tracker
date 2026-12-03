"""Notifications for the "no progress detected" branch of the paper's flow.

``LogNotifier`` writes to the log (and therefore the console when logging is configured).
``EmailNotifier`` sends through SMTP using settings from environment variables; the SMTP client
is injectable so it can be tested with a fake.
"""

from __future__ import annotations

import logging
import os
import smtplib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Notifier(Protocol):
    def send(self, subject: str, body: str) -> None: ...


class LogNotifier:
    """Writes notifications to the ``cpt.notify`` logger."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, subject: str, body: str) -> None:
        self.sent.append((subject, body))
        logger.warning("NOTIFICATION: %s\n%s", subject, body)


@dataclass
class SmtpSettings:
    host: str
    port: int = 587
    username: str | None = None
    password: str | None = None
    sender: str = "cpt@localhost"
    recipients: list[str] = field(default_factory=list)
    starttls: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SmtpSettings | None:
        """Read ``CPT_SMTP_*`` and ``CPT_NOTIFY_EMAILS``; ``None`` when e-mail is not set up."""
        env = os.environ if env is None else env
        host = env.get("CPT_SMTP_HOST", "").strip()
        recipients = [r.strip() for r in env.get("CPT_NOTIFY_EMAILS", "").split(",") if r.strip()]
        if not host or not recipients:
            return None
        return cls(
            host=host,
            port=int(env.get("CPT_SMTP_PORT", "587")),
            username=env.get("CPT_SMTP_USER") or None,
            password=env.get("CPT_SMTP_PASSWORD") or None,
            sender=env.get("CPT_SMTP_FROM", "cpt@localhost"),
            recipients=recipients,
            starttls=env.get("CPT_SMTP_STARTTLS", "true").lower() in {"1", "true", "yes"},
        )


class EmailNotifier:
    """Sends a plain-text e-mail per notification."""

    def __init__(
        self,
        settings: SmtpSettings,
        smtp_factory: Callable[..., Any] = smtplib.SMTP,
    ) -> None:
        self.settings = settings
        self.smtp_factory = smtp_factory

    def build_message(self, subject: str, body: str) -> EmailMessage:
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = self.settings.sender
        message["To"] = ", ".join(self.settings.recipients)
        message.set_content(body)
        return message

    def send(self, subject: str, body: str) -> None:
        s = self.settings
        message = self.build_message(subject, body)
        with self.smtp_factory(s.host, s.port, timeout=10) as smtp:
            if s.starttls:
                smtp.starttls()
            if s.username and s.password:
                smtp.login(s.username, s.password)
            smtp.send_message(message)
        logger.info("Sent notification e-mail to %s", ", ".join(s.recipients))


class MultiNotifier:
    """Fans a notification out to several notifiers; one failure does not stop the others."""

    def __init__(self, notifiers: Sequence[Notifier]) -> None:
        self.notifiers = list(notifiers)

    def send(self, subject: str, body: str) -> None:
        for notifier in self.notifiers:
            try:
                notifier.send(subject, body)
            except (OSError, smtplib.SMTPException) as exc:
                logger.error("Notifier %s failed: %s", type(notifier).__name__, exc)


def notifier_from_env(env: Mapping[str, str] | None = None) -> Notifier:
    """Log notifier always; e-mail as well when ``CPT_SMTP_HOST`` and recipients are set."""
    notifiers: list[Notifier] = [LogNotifier()]
    settings = SmtpSettings.from_env(env)
    if settings is not None:
        notifiers.append(EmailNotifier(settings))
    return MultiNotifier(notifiers)


def no_progress_message(
    site_id: str,
    captured_at: str,
    percent: float | None,
    ssim: float | None,
    change_ratio: float | None,
    previous_report: str | None,
) -> tuple[str, str]:
    """Subject and body for the "no progress detected" notification."""
    subject = f"[cpt] No progress detected at site {site_id}"
    lines = [
        f"The capture of {captured_at} for site {site_id} shows no significant change compared "
        "with the previous capture.",
        "",
    ]
    if percent is not None:
        lines.append(f"Estimated completion stays at {percent:.1f}%.")
    if ssim is not None and change_ratio is not None:
        lines.append(f"SSIM {ssim:.3f}, changed area {change_ratio:.1%}.")
    lines.append(f"Latest report: {previous_report}" if previous_report else "No report yet.")
    return subject, "\n".join(lines)
