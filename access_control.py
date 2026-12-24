"""Session, audit and request controls for the clinical application."""
import hashlib
import hmac
import os
import time
from collections import OrderedDict, deque
from datetime import timedelta
from threading import Lock

from flask.sessions import SecureCookieSessionInterface
from flask import current_app, abort, redirect, request, session, url_for
from werkzeug.middleware.proxy_fix import ProxyFix

import config
import database


class ClinicalSessions(SecureCookieSessionInterface):
    def get_cookie_secure(self, app):
        return request.is_secure or super().get_cookie_secure(app)


def configure(app):
    app.session_interface = ClinicalSessions()
    production = bool(os.getenv("RENDER")) or os.getenv("APP_ENV") == "production"
    secure = production or os.getenv("SESSION_COOKIE_SECURE") == "1"
    key = config.SECRET_KEY
    if config.SECRET_KEY_IS_DEFAULT or len(key.strip()) < 32 or key.startswith("change-me"):
        raise RuntimeError("Set SECRET_KEY to a private random value of at least 32 characters.")
    app.config.update(SECRET_KEY=key, SESSION_COOKIE_SECURE=secure,
                      SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                      PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
                      SESSION_REFRESH_EACH_REQUEST=False)
    if os.getenv("RENDER") or os.getenv("TRUST_PROXY") == "1":
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)


def audit(action, patient_id=None, report_id=None, subject_id=None, record_ids=None):
    database._get_sb().table("audit_events").insert({
        "user_id": session.get("user_id"), "org_id": session.get("org_id"),
        "record_ids": record_ids,
        "action": action, "patient_id": patient_id, "report_id": report_id,
        "subject_id": subject_id, "ip": request.remote_addr,
        "user_agent": request.user_agent.string[:300],
    }).execute()


def start_session(member):
    session.clear()
    session.permanent = True
    for field in ("user_id", "username", "role", "org_id", "session_version"):
        session[field] = member[field]
    audit("login")


def end_session():
    version = session["session_version"]
    (database._get_sb().table("user_roles")
        .update({"session_version": version + 1})
        .eq("user_id", session["user_id"]).eq("org_id", session["org_id"])
        .eq("session_version", version).execute())
    audit("logout")


def refresh_access():
    if not session.get("user_id"):
        return
    member = database.active_member(session["user_id"])
    if not member or any(session.get(k) != member[k] for k in ("org_id", "role", "session_version")):
        session.clear()
        return redirect(url_for("signin"))


# Use local rolling windows for development without a Postgres service.
_windows = OrderedDict()
_lock = Lock()


def limit(key, attempts, seconds=60):
    if os.getenv("RENDER") or os.getenv("APP_ENV") == "production":
        bucket = hmac.new(current_app.secret_key.encode(), repr(key).encode(), hashlib.sha256).hexdigest()
        allowed = database._get_sb().rpc("consume_limit", {
            "bucket_key": bucket, "lifetime": seconds, "maximum": attempts
        }).execute().data
        if allowed is not True:
            abort(429, description="Too many attempts. Please try again later.")
        return
    now = time.monotonic()
    with _lock:
        window = _windows.setdefault(key, deque())
        _windows.move_to_end(key)
        if len(_windows) > 4096:
            _windows.popitem(last=False)
        while window and window[0] <= now - seconds:
            window.popleft()
        if len(window) >= attempts:
            abort(429, description="Too many attempts. Please try again later.")
        window.append(now)


def check_request():
    if request.endpoint in {"static", "landing_assets", "health", "landing", "favicon", "privacy_policy"}:
        return
    if request.endpoint in {"login", "signin"} and request.method == "POST":
        limit(("login", request.remote_addr), 15)
        limit(("account", request.form.get("email", "").strip().casefold()[:254]), 6, 300)
    if request.endpoint in {"auth_google", "auth_callback"}:
        limit((request.endpoint, request.remote_addr), 20)
    if request.endpoint == "logout":
        return
    response = refresh_access()
    if response is not None:
        return response
    if session.get("user_id") and request.endpoint in {"generate_lime", "upload", "regenerate_report"}:
        limit((request.endpoint, session["user_id"]), 5 if request.endpoint == "generate_lime" else 15)


def team():
    return database._fetch_all(database._get_sb().table("user_roles")
        .select("user_id,username,email,role,active,approval_status")
        .eq("org_id", session["org_id"]).order("user_id"))


def manage_access():
    target = request.form.get("member")
    members = {row["user_id"]: row for row in team()}
    action = request.form.get("action")
    org = session["org_id"]
    sb = database._get_sb()
    if action == "assign":
        pid = request.form.get("patient_id", type=int)
        if not pid or not database.get_patient(pid):
            abort(404)
        if target and (target not in members or not members[target]["active"] or members[target]["role"] != "doctor"):
            abort(400)
        audit("assign", patient_id=pid, subject_id=target or None)
        sb.table("patients").update({"assigned_doctor_id": target or None}).eq("org_id", org).eq("patient_id", pid).execute()
        return
    if target not in members or target == session["user_id"]:
        abort(403)
    member = members[target]
    status = member.get("approval_status", "approved")
    changes = {
        "approve": {"active": True, "approval_status": "approved"},
        "reject": {"active": False, "approval_status": "rejected"},
        "activate": {"active": True},
        "deactivate": {"active": False},
        "doctor": {"role": "doctor"}, "admin": {"role": "admin"},
    }
    if action not in changes:
        abort(400)
    if action in {"doctor", "admin", "deactivate"} and not member["active"]:
        abort(403)
    if action == "approve" and (member["active"] or status not in {"pending", "rejected"}):
        abort(409)
    if action == "reject" and (member["active"] or status != "pending"):
        abort(409)
    if action == "activate" and (member["active"] or status != "approved"):
        abort(409)
    query = (sb.table("user_roles").update(changes[action])
             .eq("org_id", org).eq("user_id", target)
             .eq("active", member["active"]).eq("approval_status", status))
    if not query.execute().data:
        abort(409)
    audit(action, subject_id=target)
