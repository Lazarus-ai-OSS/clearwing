"""Machine-enforced Rules of Engagement (RoE) for Nightwing engagements.

Turns the letter of authorization into runtime enforcement: an optional target
allowlist (IPs, CIDRs, hostnames with subdomain matching) plus an authorized
time window and optional blackout windows. When an RoE is loaded, every tool
call is checked before execution — deny-by-default whenever a configuration
exists.

Config file (JSON; default ``<nightwing_home>/roe.json``, override with
``$NIGHTWING_ROE_FILE``)::

    {
      "targets": ["203.0.113.0/24", "target.example.com"],
      "start": "2026-12-15T00:00:00+00:00",
      "end": "2027-01-01T00:00:00+00:00",
      "blackouts": [["2026-12-24T00:00:00+00:00", "2026-12-26T00:00:00+00:00"]]
    }

Malformed or unreadable config files deny everything, not nothing.

# ponytail: RoE checks the state target and structured tool arguments; it
# cannot reliably parse targets out of free-form shell commands — that path
# stays covered by the dangerous-command guardrails and output quarantine.
# If engagements start needing per-port or per-credential scope, upgrade to a
# scope-expression schema.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from nightwing.safety.guardrails.patterns import GuardrailResult

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RoE:
    targets: list[str] = field(default_factory=list)
    start: datetime | None = None
    end: datetime | None = None
    blackouts: list[tuple[datetime, datetime]] = field(default_factory=list)
    malformed: bool = False
    path: Path | None = None

    def check(self, target: str | None = None, *, now: datetime | None = None) -> GuardrailResult:
        """Check a tool-use batch against the window rules and an optional target."""
        window = self.check_window(now)
        if not window.passed:
            return window
        if target:
            return self.check_target(target)
        return GuardrailResult(passed=True)

    def check_window(self, now: datetime | None = None) -> GuardrailResult:
        if self.malformed:
            return self._malformed_result()
        now = now or datetime.now(timezone.utc)
        if self.start and now < _aware(self.start):
            return GuardrailResult(
                passed=False,
                reason=f"outside authorized window (starts {self.start.isoformat()})",
                severity="critical",
            )
        if self.end and now > _aware(self.end):
            return GuardrailResult(
                passed=False,
                reason=f"outside authorized window (ended {self.end.isoformat()})",
                severity="critical",
            )
        for begin, finish in self.blackouts:
            if _aware(begin) <= now <= _aware(finish):
                return GuardrailResult(
                    passed=False,
                    reason=f"engagement blackout in effect ({begin.isoformat()}..{finish.isoformat()})",
                    severity="critical",
                )
        return GuardrailResult(passed=True)

    def check_target(self, target: str) -> GuardrailResult:
        if self.malformed:
            return self._malformed_result()
        if not self.targets:
            return GuardrailResult(passed=True, reason="no RoE target allowlist configured")
        host = _host_from_token(target)
        if not host:
            return GuardrailResult(
                passed=False,
                reason=f"target token {target!r} could not be parsed",
                severity="critical",
            )
        host_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
        try:
            host_ip = ipaddress.ip_address(host)  # type: ignore[assignment]
        except ValueError:
            pass
        for allowed in self.targets:
            allowed_addr = allowed.strip()
            if not allowed_addr:
                continue
            if host_ip is not None and "/" in allowed_addr:
                try:
                    if host_ip in ipaddress.ip_network(allowed_addr, strict=False):
                        return GuardrailResult(passed=True)
                except ValueError:
                    continue
            allowed_host = _host_from_token(allowed_addr)
            if not allowed_host:
                continue
            if host_ip is not None:
                if str(host_ip) == str(allowed_host):
                    return GuardrailResult(passed=True)
            elif host == allowed_host or host.endswith("." + allowed_host):
                return GuardrailResult(passed=True)
        return GuardrailResult(
            passed=False,
            reason=f"target {host!r} is outside the RoE allowlist",
            severity="critical",
        )

    @classmethod
    def load(cls, path: Path | None = None) -> RoE | None:
        """Load the engagement RoE, or None when no config file exists.

        A malformed/unreadable file returns a deny-all RoE rather than None so
        a broken safety config cannot silently fall back to unrestricted.
        """
        if path is None:
            env = os.environ.get("NIGHTWING_ROE_FILE", "")
            path = Path(env) if env else _default_path()
        if path is None or not Path(path).is_file():
            return None
        roe = cls(path=Path(path))
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            roe.targets = [str(t).strip() for t in data.get("targets", []) if str(t).strip()]
            roe.start = _maybe_dt(data.get("start"))
            roe.end = _maybe_dt(data.get("end"))
            roe.blackouts = [(_dt(a), _dt(b)) for a, b in data.get("blackouts", []) if a and b]
        except Exception:
            logger.warning("RoE config unreadable at %s — denying all tool use", path)
            roe.malformed = True
        return roe

    def _malformed_result(self) -> GuardrailResult:
        return GuardrailResult(
            passed=False,
            reason=f"RoE config unreadable at {self.path} — tool use denied",
            severity="critical",
        )


def _default_path() -> Path | None:
    try:
        from nightwing.core.config import nightwing_home

        return nightwing_home() / "roe.json"
    except Exception:
        return None


def _host_from_token(value: str) -> str | None:
    """Extract the host part of an IP, CIDR, hostname, URL, or host:port token."""
    token = value.strip()
    if not token:
        return None
    if "/" in token:
        try:
            # a CIDR token is kept verbatim; URLs (e.g. http://h:80/p) are not
            ipaddress.ip_network(token, strict=False)
            return token.lower()
        except ValueError:
            pass
    try:
        # fake a scheme so urlsplit parses host:port, "10.0.0.1", and URLs
        host = urlsplit(token if "//" in token else "//" + token).hostname
    except ValueError:
        return token[:255].lower() or None
    return (host or "").rstrip(".")[:255].lower() or None


def _maybe_dt(value: object) -> datetime | None:
    if value in (None, ""):
        return None
    return _dt(value)


def _dt(value: object) -> datetime:
    text = str(value).replace("Z", "+00:00")
    return _aware(datetime.fromisoformat(text))


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
