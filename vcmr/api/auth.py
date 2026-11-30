from __future__ import annotations

import re

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_security = HTTPBearer(auto_error=False)
_UUID_RE = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
    re.IGNORECASE,
)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_security),
) -> str:
    """Accept any UUID Bearer token as the user_id.

    Each browser generates a random UUID stored in localStorage and sends it
    here. The backend scopes all Qdrant queries to that UUID, giving each
    visitor an isolated corpus without requiring a login.

    The admin's pre-ingested corpus (tagged with the admin UUID) is never
    visible to guest sessions because their UUIDs will never match.
    """
    if credentials is None:
        return "guest"
    token = credentials.credentials
    if _UUID_RE.match(token):
        return token
    return "guest"

