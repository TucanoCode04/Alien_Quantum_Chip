"""API keys: one per team, stored hashed. Admin endpoints use a separate key."""

import hashlib
import hmac
import secrets


def new_api_key() -> str:
    return "qh_" + secrets.token_urlsafe(24)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def is_admin(given: str | None, admin_key: str | None) -> bool:
    if admin_key is None or given is None:
        return False
    # As bytes (on str, compare_digest raises TypeError for any non-ASCII letter: a 500, not a 403). The header's
    # own bytes: it arrives decoded as latin-1, so encoding it back gives them exactly; a key with letters outside
    # ASCII is sent as UTF-8 (curl in a UTF-8 terminal), as the environment holds it. surrogateescape: a value in
    # the environment that isn't valid UTF-8 keeps its bytes, instead of an error on every admin request.
    return hmac.compare_digest(
        given.encode("latin-1"), admin_key.encode("utf-8", "surrogateescape")
    )
