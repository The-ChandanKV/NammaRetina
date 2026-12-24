"""Exercise real Flask guards with isolated Supabase responses."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flask import Flask

import config
import database
import access_control as access

with patch.dict(os.environ, SKIP_BOOTSTRAP="1"), patch.object(config, "SECRET_KEY", "offline-test-only-" * 3), patch.object(config, "SECRET_KEY_IS_DEFAULT", False):
    import app as web


class ClinicalAccessTests(unittest.TestCase):
    def setUp(self):
        self.member = dict(user_id="doctor", username="Doc", org_id=2, role="doctor", session_version=4)
        self.client = web.app.test_client()
        self.sb = self.enterContext(patch.object(database, "_get_sb")).return_value
        self.lookup = self.enterContext(patch.object(database, "active_member", return_value=self.member))
        self.enterContext(patch.object(access, "_windows", access.OrderedDict()))
        with self.client.session_transaction() as cookie:
            cookie.update(self.member, csrf_token="token")

    def test_removed_member_cannot_read_or_download(self):
        self.lookup.return_value = None
        self.assertEqual(self.client.get("/download/123").location, "/signin")
        self.sb.table.assert_not_called()
        with self.client.session_transaction() as cookie:
            self.assertNotIn("user_id", cookie)

    def test_revoked_session_after_reactivation(self):
        self.lookup.return_value = dict(self.member, session_version=6)
        self.assertEqual(self.client.get("/patients").location, "/signin")

    def test_non_admin_cannot_assign_or_create_users(self):
        for path in ["/admin/access", "/register"]:
            response = self.client.post(path, data={"csrf_token": "token", "action": "activate"})
            self.assertEqual(response.location, "/dashboard")
        self.sb.table.assert_not_called()

    def test_scoped_report_endpoints_deny_missing_assignment(self):
        query = Mock()
        self.sb.table.return_value.select.return_value = query
        query.eq.return_value = query
        query.limit.return_value.execute.return_value.data = []
        for path in ["/download/7", "/result/7", "/xai/7", "/files/uploads/image.png?report_id=7"]:
            self.assertEqual(self.client.get(path).status_code, 404)
            self.sb.table.assert_called_with("visible_reports")
            query.eq.assert_any_call("viewer_id", "doctor")
            query.eq.assert_any_call("org_id", 2)
            query.eq.assert_any_call("report_id", 7)
        self.sb.storage.from_.assert_not_called()

    def test_file_must_match_authorized_report(self):
        with patch.object(web, "get_report", return_value={"patient_id": 5, "image_path": "uploads/allowed.png"}):
            for path in ["uploads/other.png", "reports/lime_8.png", "reports/report_7_v3.pdf", "heatmaps/allowed.png"]:
                self.assertEqual(self.client.get("/files/" + path + "?report_id=7").status_code, 404)
        self.sb.table.assert_not_called()

    def test_admin_team_page_and_assignment(self):
        self.member.update(role="admin")
        with self.client.session_transaction() as cookie:
            cookie.update(self.member)
        doctor = dict(user_id="other", role="doctor", username="Approved", active=True)
        with patch.object(access, "team", return_value=[doctor]), patch.object(database, "get_patient", return_value={"patient_id": 3}):
            self.assertIn(b"Approved", self.client.get("/admin/access").data)
            form = dict(csrf_token="token", patient_id=3, action="assign", member="outside")
            self.assertEqual(self.client.post("/admin/access", data=form).status_code, 400)
            self.sb.table.return_value.update.assert_not_called()
            form["member"] = "other"
            self.assertEqual(self.client.post("/admin/access", data=form).status_code, 302)
            self.sb.table.return_value.update.assert_called_once_with({"assigned_doctor_id": "other"})
            self.sb.table.return_value.update.return_value.eq.assert_called_once_with("org_id", 2)

    def test_inactive_member_cannot_be_promoted(self):
        self.member.update(role="admin")
        with self.client.session_transaction() as cookie:
            cookie.update(self.member)
        member = dict(user_id="other", role="doctor", username="Inactive doctor", active=False)
        with patch.object(access, "team", return_value=[member]):
            self.assertNotIn(b"Make admin", self.client.get("/admin/access").data)
            response = self.client.post("/admin/access", data=dict(
                csrf_token="token", action="admin", member="other"))
            self.assertEqual(response.status_code, 403)
            self.sb.table.return_value.update.assert_not_called()

    def test_audit_contains_ids_and_no_form_contents(self):
        with web.app.test_request_context("/upload", method="POST", data={"patient_name": "Private"}):
            web.session.update(self.member)
            access.audit("upload", 8, 12)
        self.sb.table.assert_called_once_with("audit_events")
        event = self.sb.table.return_value.insert.call_args.args[0]
        self.assertEqual((event["org_id"], event["user_id"], event["patient_id"], event["report_id"]), (2, "doctor", 8, 12))
        self.assertNotIn("Private", str(event))

    def test_logout_revokes_previous_version(self):
        self.client.post("/logout", data={"csrf_token": "token"})
        self.sb.table.return_value.update.assert_called_once_with({"session_version": 5})

    def test_unapproved_google_user_receives_no_session(self):
        with self.client.session_transaction() as cookie:
            cookie.clear()
            cookie["oauth_code_verifier"] = "v"
        self.lookup.return_value = None
        identity = SimpleNamespace(id="unknown", email="new@example.org", email_confirmed_at="today")
        with patch.object(web, "exchange_oauth_code", return_value=identity), patch.object(
                database, "request_google_access", return_value="pending") as request_access:
            self.assertEqual(self.client.get("/auth/callback?code=test").location, "/signin")
            request_access.assert_called_once_with(identity)
        self.assertIn(b"awaiting administrator approval", self.client.get("/signin").data)
        self.sb.table.assert_called_once_with("audit_events")
        with self.client.session_transaction() as cookie:
            self.assertNotIn("user_id", cookie)

    def test_new_google_request_is_persisted_once_and_denied_until_approved(self):
        identity = SimpleNamespace(id="new", email="New@example.org", email_confirmed_at="today")
        table = self.sb.table.return_value
        response = table.select.return_value.eq.return_value.limit.return_value.execute
        response.side_effect = [SimpleNamespace(data=[]),
                                SimpleNamespace(data=[{"active": False, "approval_status": "pending"}]),
                                SimpleNamespace(data=[{"active": False, "approval_status": "pending"}]),
                                SimpleNamespace(data=[{"active": False, "approval_status": "rejected"}])]
        with patch.dict(os.environ, NAMMA_SIGNUP_ORG_ID="2"):
            self.assertEqual(database.request_google_access(identity), "pending")
            self.assertEqual(database.request_google_access(identity), "pending")
            self.assertEqual(database.request_google_access(identity), "rejected")
        table.insert.assert_called_once_with({
            "user_id": "new", "email": "new@example.org", "username": "new@example.org",
            "org_id": 2, "role": "doctor", "active": False, "approval_status": "pending"})

    def test_unverified_google_identity_cannot_create_request(self):
        identity = SimpleNamespace(id="new", email="new@example.org", email_confirmed_at=None)
        self.assertIsNone(database.request_google_access(identity))
        self.sb.table.assert_not_called()

    def test_admin_can_approve_and_reject_pending_request(self):
        self.member.update(role="admin")
        with self.client.session_transaction() as cookie:
            cookie.update(self.member)
        member = dict(user_id="new", role="doctor", username="New", email="new@example.org",
                      active=False, approval_status="pending")
        table = self.sb.table.return_value
        query = table.update.return_value
        query.eq.return_value = query
        query.execute.return_value.data = [member]
        with patch.object(access, "team", return_value=[member]):
            page = self.client.get("/admin/access").data
            self.assertIn(b"new@example.org", page)
            self.assertIn(b'value="approve"', page)
            self.assertIn(b'value="reject"', page)
            for action, changes in (
                ("approve", {"active": True, "approval_status": "approved"}),
                ("reject", {"active": False, "approval_status": "rejected"}),
            ):
                self.assertEqual(self.client.post("/admin/access", data={
                    "csrf_token": "token", "member": "new", "action": action
                }).status_code, 302)
                table.update.assert_called_with(changes)
            query.eq.assert_any_call("org_id", 2)
            query.eq.assert_any_call("user_id", "new")
            query.eq.assert_any_call("approval_status", "pending")
            response = self.client.post("/admin/access", data={
                "csrf_token": "token", "member": "new", "action": "activate"})
            self.assertEqual(response.status_code, 409)

    def test_approved_google_users_and_admins_land_on_respective_pages(self):
        identity = SimpleNamespace(id="doctor", email="doctor@example.org", email_confirmed_at="today")
        for role, destination in (("doctor", "/dashboard"), ("admin", "/admin/access")):
            for _ in range(2):
                with self.client.session_transaction() as cookie:
                    cookie.clear()
                    cookie["oauth_code_verifier"] = "v"
                self.lookup.return_value = dict(self.member, role=role)
                with patch.object(web, "exchange_oauth_code", return_value=identity), patch.object(
                        database, "request_google_access") as request_access:
                    self.assertEqual(self.client.get("/auth/callback?code=test").location, destination)
                    request_access.assert_not_called()
                with self.client.session_transaction() as cookie:
                    self.assertEqual(cookie["role"], role)

    def test_rejected_google_user_stays_blocked(self):
        with self.client.session_transaction() as cookie:
            cookie.clear()
            cookie["oauth_code_verifier"] = "v"
        self.lookup.return_value = None
        identity = SimpleNamespace(id="new", email="new@example.org", email_confirmed_at="today")
        with patch.object(web, "exchange_oauth_code", return_value=identity), patch.object(
                database, "request_google_access", return_value="rejected"):
            self.assertEqual(self.client.get("/auth/callback?code=test").location, "/signin")
        self.assertIn(b"access request was rejected", self.client.get("/signin").data)
        with self.client.session_transaction() as cookie:
            self.assertNotIn("user_id", cookie)

    def test_login_limit_shared_by_aliases(self):
        form = dict(csrf_token="token", email="doc@example.org", password="invalid")
        with patch.object(web, "verify_user", return_value=None) as verify:
            for _ in range(6):
                self.assertEqual(self.client.post("/login", data=form).status_code, 302)
            self.assertEqual(self.client.post("/signin", data=form).status_code, 429)
            self.assertEqual(verify.call_count, 6)

    def test_fonts_limited_to_public_landing_page(self):
        for path in ["/", "/login"]:
            with self.client.get(path) as response:
                policy = response.headers["Content-Security-Policy"]
            for domain in ["https://fonts.googleapis.com", "https://fonts.gstatic.com"]:
                self.assertEqual(domain in policy, path == "/")

    def test_https_headers_and_cookie(self):
        response = web.app.test_client().get("/login", base_url="https://localhost")
        self.assertIn("Secure", response.headers["Set-Cookie"])
        policy = response.headers["Content-Security-Policy"]
        nonce = policy.split("'nonce-")[1].split("'")[0]
        self.assertIn(f'nonce="{nonce}"', response.get_data(as_text=True))
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertIn("max-age", response.headers["Strict-Transport-Security"])

    def test_server_limit_does_not_send_plaintext_email(self):
        self.sb.rpc.return_value.execute.return_value.data = False
        with patch.dict(os.environ, APP_ENV="production"):
            response = self.client.post("/login", data={"csrf_token": "token", "email": "test@example.org"})
        self.assertEqual(response.status_code, 429)
        self.assertNotIn("test@example.org", str(self.sb.rpc.call_args))

    def test_weak_key_fails_at_startup(self):
        with patch.object(config, "SECRET_KEY", "short"), self.assertRaises(RuntimeError):
            access.configure(Flask(__name__))
