"""Offline regression checks. No Supabase or LLM requests are permitted."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from html.parser import HTMLParser
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["SKIP_BOOTSTRAP"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/nammaretina-test-mpl")

import cv2
import numpy as np
from PIL import Image

import config
with patch.object(config, "SECRET_KEY", "offline-test-only-" * 3), patch.object(config, "SECRET_KEY_IS_DEFAULT", False):
    import app as web
import database
import gradcam
import model_loader
import preprocess_local
import progression
import xai_engine
import httpx
from reporting import REPORT_SECTIONS, pdf_filename


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.network = patch.object(database, "_get_sb", side_effect=AssertionError("Unexpected live DB call"))
        self.network.start()
        self.patch(web.access, "audit")
        self.patch(web.access, "limit")
        refresh = patch("access_control.refresh_access", return_value=None)
        refresh.start()
        self.addCleanup(refresh.stop)
        self.addCleanup(self.network.stop)
        self.tmp = tempfile.TemporaryDirectory(dir=web.BASE_DIR)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("UPLOAD_DIR", "HEATMAP_DIR", "REPORT_DIR", "SIMULATION_DIR"):
            target = self.root / name
            target.mkdir()
            self.patch(web, name, target)
        web.app.config.update(TESTING=True)
        self.client = web.app.test_client()
        self.patient = {"patient_id": 5, "name": "Test Patient", "age": 50,
                        "gender": "Female", "diabetes_history": "Test"}
        self.report = {"report_id": 7, "patient_id": 5, "severity": 2, "confidence": 0.8,
                       "date": "2026-01-01", "image_path": "retinal-images/uploads/scan.png",
                       "heatmap_path": "", "recommendation": "Consult specialist", "llm_summary": "Test summary"}

    def patch(self, target, name, value=None, **kwargs):
        p = patch.object(target, name, value, **kwargs) if value is not None else patch.object(target, name, **kwargs)
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def login(self, role="doctor"):
        with self.client.session_transaction() as session:
            session.update(user_id="offline-user", role=role, csrf_token="test-csrf")

    def image(self):
        output = io.BytesIO()
        Image.new("RGB", (80, 80), (150, 60, 20)).save(output, format="PNG")
        output.seek(0)
        return output

    def form(self):
        return {"csrf_token": "test-csrf", "patient_name": "Test Patient", "patient_age": "50",
                "patient_gender": "Female", "retinal_image": (self.image(), "scan.png")}

    def test_dicom_scoped_roundtrip(self):
        import pydicom
        self.assertEqual(self.client.get("/report/7/dicom").status_code, 302)
        self.login()
        report = self.patch(web, "get_report", return_value=None)
        self.assertEqual(self.client.get("/report/7/dicom").status_code, 404)
        report.return_value = dict(self.report, eye="Right")
        self.patch(web, "get_patient", return_value=self.patient)
        (web.UPLOAD_DIR / "scan.png").write_bytes(self.image().read())
        response = self.client.get("/report/7/dicom")
        self.assertEqual(response.mimetype, "application/dicom")
        ds = pydicom.dcmread(io.BytesIO(response.data))
        self.assertEqual((ds.PatientID, ds.Laterality, ds.PatientName), ("NR-5", "R", ""))
        self.assertEqual(ds.pixel_array[0, 0].tolist(), [150, 60, 20])

    def test_large_scan_pdf_uses_bounded_preview(self):
        from report_generator import generate_pdf
        path = self.root / "large.png"
        Image.effect_noise((2048, 2048), 80).save(path)
        pdf = generate_pdf(7, self.patient, 2, "Moderate", .8, "Review", "Test",
                           image_path=str(path), output_dir=str(self.root))
        data = Path(pdf).read_bytes()
        self.assertIn(b"/Width 1024", data)
        self.assertLess(len(data), 2_000_000)

    def test_strip_metadata(self):
        source = io.BytesIO()
        exif = Image.Exif()
        exif[315] = "sensitive"
        Image.new("RGB", (40, 30)).save(source, format="JPEG", exif=exif)
        dest = self.root / "clean.png"
        web.save_scan(source, dest)
        with Image.open(dest) as result:
            self.assertFalse(result.getexif())
            self.assertEqual(result.size, (40, 30))

    def test_lime_restore_checks_integrity(self):
        web.save_lime_artifact({"overlay_rgb": np.zeros((8, 8, 3), dtype=np.uint8),
                                "method": "lime_superpixel_ridge"}, self.root, 7)
        self.patch(web, "storage_object_exists", return_value=True)
        def restore(key, dest):
            dest.write_bytes((self.root / Path(key).name).read_bytes())
        self.patch(web, "download_storage_file", side_effect=restore)
        self.assertIsNotNone(web.restore_lime(7))
        for folder in (self.root, web.REPORT_DIR):
            (folder / "lime_7.png").write_bytes(b"corrupt")
        self.assertIsNone(web.restore_lime(7))

    def test_default_explanation_never_calls_provider(self):
        import llm_agent
        with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy", "ALLOW_EXTERNAL_LLM": "0"}):
            provider = self.patch(llm_agent, "_call_gemini")
            self.assertTrue(llm_agent.explain_report(2, .5, "Initial"))
            provider.assert_not_called()

    def test_all_templates_compile(self):
        for name in web.app.jinja_env.list_templates():
            web.app.jinja_env.get_template(name)

    def test_private_static_files_are_blocked(self):
        for path in ["uploads/scan.png", "heatmaps/map.png", "reports/report_7.pdf", "simulations/scan.png", "css/../uploads/scan.png"]:
            self.assertEqual(self.client.get("/static/" + path).status_code, 404)
        with self.client.get("/static/css/app.css") as response:
            self.assertEqual(response.status_code, 200)

    def test_anonymous_routes_require_login(self):
        for path in ["/scan", "/dashboard", "/patients", "/reports", "/result/7", "/xai/7", "/download/7", "/files/uploads/scan.png"]:
            self.assertEqual(self.client.get(path).status_code, 302)

    def test_csrf_rejects_missing_and_invalid_token(self):
        self.login()
        for data in ({}, {"csrf_token": "wrong"}):
            self.assertEqual(self.client.post("/upload", data=data).status_code, 400)

    def test_login_form_contains_session_csrf(self):
        response = self.client.get("/login")
        with self.client.session_transaction() as session:
            token = session["csrf_token"]
        self.assertIn(token.encode(), response.data)

    def test_public_registration_blocked_after_bootstrap(self):
        self.assertEqual(self.client.get("/register").status_code, 302)

    def test_backend_outage_shows_service_message(self):
        self.login()
        self.patch(web.access, "refresh_access", side_effect=httpx.ConnectError("offline"))
        response = self.client.get("/register")
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Service temporarily unavailable", response.data)

    def test_health_reports_backend_and_model_outage(self):
        self.patch(web, "init_db", side_effect=httpx.ConnectError("offline"))
        self.patch(model_loader, "is_model_available", return_value=False)
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json["database_available"])
        self.assertFalse(response.json["model_available"])

    def test_health_reports_ready_only_with_database_and_model(self):
        self.patch(web, "init_db", return_value="supabase")
        self.patch(model_loader, "is_model_available", return_value=True)
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")

    def test_new_oauth_accounts_require_approval(self):
        user = SimpleNamespace(id="new", email="new@example.com", email_confirmed_at="today")
        lookup = self.patch(database, "active_member", return_value=None)
        self.assertIsNone(database.approved_sso_user(user))
        lookup.assert_called_once_with("new")

    def test_oauth_requires_confirmed_identity(self):
        user = SimpleNamespace(id="existing", email="friend@example.com", email_confirmed_at=None)
        lookup = self.patch(database, "active_member", return_value={"role": "doctor"})
        self.assertIsNone(database.approved_sso_user(user))
        lookup.assert_not_called()
        user.email_confirmed_at = "today"
        self.assertEqual(database.approved_sso_user(user)["role"], "doctor")
        lookup.assert_called_once_with("existing")

    def test_oauth_retains_requested_destination(self):
        self.patch(web, "exchange_oauth_code", return_value=SimpleNamespace(id="u", email="u@example.com", user_metadata={}))
        self.patch(web, "approved_sso_user", return_value={"org_id": 1, "session_version": 1, "user_id": "u", "username": "Doctor", "role": "doctor", "email": "u@example.com"})
        with self.client.session_transaction() as session:
            session["next_url"] = "/dashboard"
            session["oauth_code_verifier"] = "test-verifier"
        self.assertEqual(self.client.get("/auth/callback?code=test").location, "/dashboard")

    def test_oauth_uses_separate_client(self):
        auth_client = Mock()
        self.patch(database, "_auth_client", return_value=auth_client)
        database.exchange_oauth_code("test-code", "test-verifier")
        auth_client.auth.exchange_code_for_session.assert_called_once_with({"auth_code": "test-code", "code_verifier": "test-verifier"})

    def test_login_preserves_report_destination_for_google_and_password(self):
        response = self.client.get("/signin?next=/result/7")
        self.assertIn(b'name="next" value="/result/7"', response.data)
        self.assertIn(b'/auth/google?next=/result/7', response.data)
        self.patch(web, "verify_user", return_value=None)
        response = self.client.post("/signin", data={"csrf_token": "invalid"})
        # Invalid CSRF is rejected rather than silently losing the requested page.
        self.assertEqual(response.status_code, 400)
        with self.client.session_transaction() as session: token = session["csrf_token"]
        response = self.client.post("/signin", data={"csrf_token": token, "next": "/result/7"})
        self.assertIn("next=/result/7", response.location)

    def test_oauth_rejects_bearer_urls_and_codes_without_browser_verifier(self):
        exchange = self.patch(web, "exchange_oauth_code")
        lookup = self.patch(web, "get_user_from_access_token")
        for path in ["/auth/callback?access_token=untrusted", "/auth/callback?code=unbound"]:
            self.assertEqual(self.client.get(path).location, "/signin")
        exchange.assert_not_called()
        lookup.assert_not_called()

    def test_signin_destination_rejects_external_and_auth_urls(self):
        self.login()
        for target in ["//external.example", "/\\external.example", "/%2fexternal.example", "/signin?next=/dashboard", "/auth/google"]:
            response = self.client.get("/signin", query_string={"next": target})
            self.assertEqual(response.location, "/dashboard")

    def test_local_media_survives_signing_outage_and_stays_in_category(self):
        self.login()
        self.patch(web, "get_signed_url", return_value=None)
        self.patch(web, "get_report", return_value=dict(self.report, image_path="retinal-images/uploads/restored.png"))
        path = web.UPLOAD_DIR / "restored.png"
        Image.new("RGB", (8, 8), "red").save(path)
        with web.app.test_request_context():
            url = web.db_path_to_url("retinal-images/uploads/restored.png", 7)
        self.assertEqual(url, "/files/uploads/restored.png?report_id=7")
        with self.client.get(url) as response:
            self.assertEqual(response.data, path.read_bytes())
        # Another category must never resolve a file from the uploads directory.
        self.assertEqual(self.client.get("/files/heatmaps/restored.png?report_id=7").status_code, 404)

    def test_legacy_simulation_regenerates_real_scalar_attention(self):
        self.report["heatmap_path"] = "heatmaps/heatmaps/scan_gradcam.png"
        image = web.UPLOAD_DIR / "scan.png"
        heat = web.HEATMAP_DIR / "scan_gradcam.png"
        Image.new("RGB", (80, 80), "red").save(image)
        Image.new("RGB", (80, 80), "blue").save(heat)
        self.patch(web.config, "SIMULATION_DIR", str(web.SIMULATION_DIR))
        self.patch(web, "get_signed_url", return_value=None)
        self.patch(web, "resolve_artifact", side_effect=lambda path, directory: str(image) if str(path) == self.report["image_path"] else str(heat) if str(path) == self.report["heatmap_path"] else None)
        self.patch(web, "load_model", return_value=object())
        def regenerate(*args):
            Image.new("L", (80, 80), 200).save(web.attention_path_for_heatmap(heat))
            return str(heat)
        regenerate = self.patch(web, "generate_gradcam", side_effect=regenerate)
        self.patch(web, "upload_file")
        with web.app.test_request_context():
            self.assertIsNone(web.ensure_simulation_for_report(self.report, [{"status": "Initial"}]))
            regenerate.assert_not_called()
            url = web.ensure_simulation_for_report(self.report, [{"status": "Initial"}], regenerate_missing_attention=True)
        self.assertIn("scan_simulation_v2.png", url)
        self.assertTrue((web.SIMULATION_DIR / "scan_simulation_v2.png").is_file())
        regenerate.assert_called_once()
        (web.SIMULATION_DIR / "scan_simulation_v2.png").unlink()
        regenerate.side_effect = RuntimeError("Attention computation unavailable")
        with web.app.test_request_context():
            self.assertIsNone(web.ensure_simulation_for_report(self.report, [{"status": "Initial"}], regenerate_missing_attention=True))

    def test_oversized_decoded_image_is_rejected_before_inference(self):
        self.login()
        predict = self.patch(web, "predict_severity")
        header = Mock(width=8000, height=8000)
        context = Mock()
        context.__enter__ = Mock(return_value=header)
        context.__exit__ = Mock(return_value=False)
        form = self.form()
        with patch.object(web.Image, "open", return_value=context):
            response = self.client.post("/upload", data=form)
        self.assertEqual(response.location, "/scan")
        predict.assert_not_called()
        header.verify.assert_not_called()

    def test_administrator_keeps_session_when_creating_account(self):
        self.login("admin")
        self.patch(web, "create_user", return_value="new-doctor")
        response = self.client.post("/register", data={"csrf_token": "test-csrf", "username": "New Doctor", "email": "new@example.com", "password": "test-password", "confirm_password": "test-password"})
        self.assertEqual(response.location, "/dashboard")
        with self.client.session_transaction() as session:
            self.assertEqual(session["user_id"], "offline-user")
            self.assertEqual(session["role"], "admin")

    def test_logout_requires_csrf_protected_post(self):
        self.login()
        self.assertEqual(self.client.get("/logout").status_code, 405)
        self.assertEqual(self.client.post("/logout").status_code, 400)
        self.assertEqual(self.client.post("/logout", data={"csrf_token": "test-csrf"}).status_code, 302)
        with self.client.session_transaction() as session:
            self.assertNotIn("user_id", session)

    def test_benchmark_requires_matching_classifier(self):
        self.login(role="admin")
        self.patch(web, "model_fingerprint", return_value=config.PRODUCTION_MODEL_SHA256)
        response = self.client.get("/evaluation")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"IDRiD", response.data)
        self.assertIn(b"Severe 0/19", response.data)
        self.assertIn(b"Proliferative 4/13", response.data)
        self.patch(web, "model_fingerprint", return_value="different-model")
        self.assertNotIn(b"IDRiD", self.client.get("/evaluation").data)

    def test_low_quality_rejected_before_prediction_and_storage(self):
        self.login()
        predict = self.patch(web, "predict_severity")
        upload = self.patch(web, "upload_file")
        save = self.patch(web.clinical, "save_screening")
        self.assertEqual(self.client.post("/upload", data=self.form()).status_code, 302)
        predict.assert_not_called()
        upload.assert_not_called()
        save.assert_not_called()
        self.assertEqual(list(web.UPLOAD_DIR.iterdir()), [])

    def test_missing_model_does_not_create_records(self):
        self.login()
        self.patch(web, "quality_issue", return_value=None)
        self.patch(web, "predict_severity", return_value={"model_used": False})
        create = self.patch(database, "add_patient")
        save = self.patch(web.clinical, "save_screening")
        response = self.client.post("/upload", data=self.form())
        self.assertEqual(response.status_code, 302)
        create.assert_not_called()
        save.assert_not_called()
        self.assertEqual(list(web.UPLOAD_DIR.iterdir()), [])

    def test_invalid_demographics_do_not_run_model(self):
        self.login()
        predict = self.patch(web, "predict_severity")
        form = self.form()
        form["patient_age"] = "-4"
        self.client.post("/upload", data=form)
        predict.assert_not_called()

    def test_followup_preserves_id_and_actual_model_scores(self):
        self.login()
        self.patch(web, "quality_issue", return_value=None)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "get_report", return_value=self.report)
        create = self.patch(database, "add_patient")
        scores = [0.02, 0.03, 0.8, 0.1, 0.05]
        self.patch(web, "predict_severity", return_value={"model_used": True, "severity": 2, "confidence": 0.8, "severity_label": "Moderate", "probabilities": scores})
        self.patch(web, "load_model", return_value=object())
        self.patch(web, "generate_gradcam", return_value=None)
        upload = self.patch(web, "upload_file")
        save = self.patch(web.clinical, "save_screening", return_value={"report_id": 7, "patient_id": 5, "replayed": False})
        self.patch(web, "explain_report", return_value="Summary")
        self.patch(web, "update_report_llm_summary")
        self.patch(web, "generate_pdf", return_value=str(web.REPORT_DIR / pdf_filename(7)))
        form = self.form()
        form["patient_id"] = "5"
        response = self.client.post("/upload", data=form)
        self.assertEqual(response.location, "/result/7")
        create.assert_not_called()
        self.assertEqual(save.call_args.args[0], 5)
        self.assertEqual(save.call_args.args[2]["heatmap_path"], "")
        self.assertEqual(json.loads((web.REPORT_DIR / "probabilities_7.json").read_text()), scores)
        image_call = upload.call_args_list[0]
        self.assertEqual(Path(image_call.args[0]).name, Path(image_call.args[2]).name)

    def test_signed_report_uses_immutable_storage_and_checks_digest(self):
        self.login()
        report = dict(self.report, patient_revision=1, org_id=1)
        self.patch(web, "get_report", return_value=report)
        self.patch(web, "get_patient", return_value=dict(self.patient, revision=1))
        self.patch(web, "get_reports_for_patient", return_value=[report])
        self.patch(web, "resolve_artifact", return_value=None)
        sb = self.patch(database, "_get_sb")
        upload = self.patch(database, "upload_file")
        with self.client.session_transaction() as cookie:
            cookie.update(org_id=1, username="Test Reviewer")
        response = self.client.post("/report/7/reviews", data={
            "csrf_token": "test-csrf", "attest": "yes", "revision": 1, "note": "Test only"})
        self.assertEqual(response.status_code, 302)
        self.assertFalse(upload.call_args.kwargs["overwrite"])
        version = sb.return_value.table.return_value.insert.call_args.args[0]
        self.assertEqual(version["snapshot"]["reviewer"], "Test Reviewer")
        query = sb.return_value.table.return_value.select.return_value
        query.eq.return_value = query
        query.execute.return_value.data = [version]
        sb.return_value.storage.from_.return_value.download.return_value = b"corrupt"
        self.assertEqual(self.client.get("/report/7/reviews/1").status_code, 503)

    def test_fhir_export_scopes_reports(self):
        self.login()
        self.patch(web, "get_patient", return_value=self.patient)
        history = self.patch(web, "get_reports_for_patient", return_value=[self.report])
        response = self.client.get("/patient/5/fhir")
        history.assert_called_once_with(5)
        self.assertEqual(response.mimetype, "application/fhir+json")
        patient, report = response.json["entry"]
        self.assertEqual(report["resource"]["subject"]["reference"], patient["fullUrl"])
        self.assertEqual(report["resource"]["status"], "preliminary")

    def test_pdf_restored_after_restart(self):
        self.login()
        self.patch(web, "restore_lime", return_value=None)
        self.patch(web, "get_report", return_value=self.report)
        def download(storage, destination):
            self.assertEqual(storage, "reports/pdfs/report_7_v6.pdf")
            Path(destination).write_bytes(b"%PDF-offline-test")
            return str(destination)
        self.patch(web, "download_storage_file", side_effect=download)
        response = self.client.get("/download/7")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, b"%PDF-offline-test")
        response.close()

    def test_storage_download_writes_complete_file(self):
        sb = Mock()
        sb.storage.from_.return_value.download.return_value = b"artifact"
        self.patch(database, "_get_sb", return_value=sb)
        destination = self.root / "scan.png"
        database.download_storage_file("retinal-images/uploads/scan.png", destination)
        self.assertEqual(destination.read_bytes(), b"artifact")
        sb.storage.from_.assert_called_once_with("retinal-images")

    def test_regenerated_pdf_is_uploaded(self):
        self.login()
        self.patch(web, "restore_lime", return_value=None)
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "ensure_simulation_for_report", return_value=None)
        self.patch(web, "simulation_filename_for_image", return_value=None)
        self.patch(web, "resolve_artifact", return_value=None)
        pdf = str(web.REPORT_DIR / pdf_filename(7))
        self.patch(web, "generate_pdf", return_value=pdf)
        upload = self.patch(web, "upload_file")
        response = self.client.post("/report/7/regenerate", data={"csrf_token": "test-csrf"})
        self.assertEqual(response.location, "/result/7")
        upload.assert_called_once_with(pdf, "reports", "pdfs/report_7_v6.pdf")

    def test_missing_pdf_is_rebuilt_on_download(self):
        self.login()
        self.patch(web, "restore_lime", return_value=None)
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "ensure_simulation_for_report", return_value=None)
        self.patch(web, "simulation_filename_for_image", return_value=None)
        self.patch(web, "resolve_artifact", return_value=None)
        pdf = web.REPORT_DIR / pdf_filename(7)
        self.patch(web, "generate_pdf", side_effect=lambda **kwargs: (pdf.write_bytes(b"%PDF-rebuilt"), str(pdf))[1])
        upload = self.patch(web, "upload_file")
        response = self.client.get("/download/7")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, b"%PDF-rebuilt")
        upload.assert_called_once_with(str(pdf), "reports", "pdfs/report_7_v6.pdf")
        response.close()

    def test_legacy_placeholder_pdf_and_xai_are_blocked(self):
        self.login()
        self.report["confidence"] = 0
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.assertEqual(self.client.get("/download/7").location, "/result/7")
        self.assertEqual(self.client.get("/xai/7").location, "/result/7")

    def test_historical_result_uses_visit_status(self):
        self.login()
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report, dict(self.report, report_id=8, severity=4, date="2026-02-01")])
        response = self.client.get("/result/7")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"status-Initial", response.data)
        self.assertNotIn(b"2026-02-01", response.data)
        self.assertNotIn(b"/result/8", response.data)

    def test_report_sections_stay_identical_for_every_grade_and_missing_content(self):
        self.login()
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "resolve_artifact", return_value=None)
        self.patch(web, "storage_object_exists", return_value=False)

        class Sections(HTMLParser):
            def __init__(self):
                super().__init__()
                self.sections = []

            def handle_starttag(self, tag, attrs):
                section = dict(attrs).get("data-report-section")
                if section:
                    self.sections.append(section)

        for severity, confidence, summary in [
            (0, .9, ""), (1, .6, "(pending)"), (2, .8, "Stored explanation"),
            (3, .7, "placeholder"), (4, .95, "None"), (0, 0, ""), (None, None, ""),
        ]:
            with self.subTest(severity=severity, confidence=confidence):
                self.report.update(severity=severity, confidence=confidence, llm_summary=summary)
                response = self.client.get("/result/7")
                self.assertEqual(response.status_code, 200)
                parser = Sections()
                parser.feed(response.get_data(as_text=True))
                self.assertEqual(parser.sections, [key for key, _ in REPORT_SECTIONS])
                if confidence:
                    self.assertIn(b'id="btn-pdf"', response.data)
                else:
                    self.assertNotIn(b'id="btn-pdf"', response.data)
                    self.assertNotIn(b"appears normal", response.data)

    def test_complete_report_keeps_images_overlay_and_safe_supplementary_text(self):
        self.login()
        self.report.update(heatmap_path="heatmaps/heatmaps/heat.png", llm_summary="<script>alert('test')</script>")
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "resolve_artifact", return_value=None)
        self.patch(web, "storage_object_exists", return_value=True)
        sim = self.patch(web, "ensure_simulation_for_report", return_value="/test/simulation.png")
        response = self.client.get("/result/7")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'data-gradcam-overlay', response.data)
        self.assertIn(b'/files/uploads/scan.png?report_id=7', response.data)
        self.assertIn(b'/files/heatmaps/heat.png?report_id=7', response.data)
        self.assertIn(b'/test/simulation.png', response.data)
        self.assertIn(b'class="scan-key simulation-key"', response.data)
        self.assertIn(b'Illustrative simulation only.', response.data)
        self.assertNotIn(b'class="scan-key lime-key"', response.data)
        self.assertIn(b'&lt;script&gt;', response.data)
        self.assertNotIn(b"<script>alert", response.data)
        self.assertEqual(sim.call_args.args[1][0]["status"], "Initial")

    def test_lime_key_requires_a_saved_image(self):
        self.login()
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "resolve_artifact", side_effect=lambda path, folder: None if folder == web.REPORT_DIR else path)
        self.patch(web, "explain_prediction", return_value={
            "prob_chart": [], "saliency": {}, "lesions": {}, "channel": {},
        })
        overlay = web.REPORT_DIR / "lime_7.png"
        Image.new("RGB", (224, 224)).save(overlay)
        cache = self.patch(web, "restore_lime", return_value={"overlay_path": str(overlay), "n_samples": 64})
        page = self.client.get("/xai/7")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'/files/reports/lime_7.png?report_id=7', page.data)
        self.assertIn(b'class="scan-key lime-key"', page.data)
        self.assertNotIn(b'class="scan-key simulation-key"', page.data)
        cache.return_value = None
        pending = self.client.get("/xai/7")
        self.assertIn(b'Generate LIME', pending.data)
        self.assertNotIn(b'class="scan-key lime-key"', pending.data)

    def test_gradcam_presentation_matches_in_report_and_explanation(self):
        self.login()
        self.report.update(heatmap_path="heatmaps/heatmaps/heat.png")
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "resolve_artifact", side_effect=lambda path, folder: None if folder == web.REPORT_DIR else path)
        self.patch(web, "ensure_simulation_for_report", return_value=None)
        self.patch(web, "restore_lime", return_value=None)
        self.patch(web, "explain_prediction", return_value={
            "prob_chart": [], "saliency": {}, "lesions": {}, "channel": {},
        })
        for route in ("/result/7", "/xai/7"):
            with self.subTest(route=route):
                page = self.client.get(route)
                self.assertEqual(page.status_code, 200)
                self.assertIn(b'/files/heatmaps/heat.png?report_id=7', page.data)
                self.assertIn(b'type="range" min="0" max="100" value="100"', page.data)
                self.assertIn(b'>100%</output>', page.data)
                self.assertEqual(page.data.count(b'Weaker response'), 1)
                self.assertEqual(page.data.count(b'Stronger response'), 1)
                self.assertNotIn(b'class="scan-key simulation-key"', page.data)

    def test_patient_and_examination_share_latest_result_and_status(self):
        self.login()
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[
            dict(self.report, report_id=6, severity=4, date="2025-12-01"), self.report,
        ])
        # No separate Progression table is needed to produce a consistent view.
        response = self.client.get("/patient/5")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"status-Improved", response.data)
        self.assertIn(b"80.0%", response.data)
        self.assertIn(b"Model confidence", response.data)
        self.assertIn(b"/download/7", response.data)

    def test_old_pdf_cache_is_rebuilt_using_current_format(self):
        self.login()
        self.patch(web, "restore_lime", return_value=None)
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "resolve_artifact", return_value=None)
        (web.REPORT_DIR / "report_7.pdf").write_bytes(b"%PDF-old-format")
        destination = web.REPORT_DIR / pdf_filename(7)
        def rebuild(report, *, lime_png=None):
            destination.write_bytes(b"%PDF-standardized")
            return str(destination)
        build = self.patch(web, "_build_report_pdf", side_effect=rebuild)
        with self.client.get("/download/7") as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.data, b"%PDF-standardized")
        build.assert_called_once()

    def test_pdf_builder_uses_selected_examination_history_without_images(self):
        self.login()
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[
            dict(self.report, report_id=8, severity=4, date="2026-02-01"), self.report,
        ])
        self.patch(web, "resolve_artifact", return_value=None)
        render = self.patch(web, "generate_pdf", return_value="/test/report.pdf")
        self.patch(web, "upload_file", side_effect=RuntimeError("Storage unavailable"))
        self.assertEqual(web._build_report_pdf(self.report), "/test/report.pdf")
        context = render.call_args.kwargs["report_context"]
        self.assertEqual(context["longitudinal"]["n_examinations"], 1)
        self.assertEqual(context["progression_status"], "Initial")
        self.assertIsNone(render.call_args.kwargs["image_path"])
        self.assertNotIn("progression_graph_path", render.call_args.kwargs)

    def test_pdf_tracks_saved_lime_without_rerunning_analysis(self):
        self.login()
        self.report.update(patient_revision=3, heatmap_path="heatmaps/heatmaps/heat.png")
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "storage_object_exists", return_value=False)
        self.patch(web, "download_storage_file", side_effect=FileNotFoundError)
        upload = self.patch(web, "upload_file")
        inference = self.patch(web, "explain_with_loaded_model")
        with self.client.get("/download/7") as response:
            self.assertEqual(response.status_code, 200)
            initial = response.data
        self.assertEqual(upload.call_args.args[2], "pdfs/report_7_v6_r3.pdf")
        overlay = web.REPORT_DIR / "lime_7.png"
        for colour in ("teal", "red"):
            Image.new("RGB", (224, 224), colour).save(overlay)
            png = overlay.read_bytes()
            metadata = {"method": "lime_superpixel_ridge", "overlay_sha256": hashlib.sha256(png).hexdigest()}
            overlay.with_suffix(".json").write_text(json.dumps(metadata))
            with self.client.get("/download/7") as response:
                self.assertEqual(response.status_code, 200)
                self.assertNotEqual(response.data, initial)
                self.assertIn(b"/Width 224", response.data)
                saved = response.data
            self.assertEqual(upload.call_args.args[2], "pdfs/" + pdf_filename(7, 3, png))
            with self.client.get("/download/7") as repeat:
                self.assertEqual(repeat.data, saved)
        self.assertEqual(upload.call_count, 3)
        overlay.write_bytes(b"changed")
        with self.client.get("/download/7") as response:
            self.assertEqual(response.data, initial)
        inference.assert_not_called()

    def test_real_pdf_download_rebuild_and_cache(self):
        self.login()
        self.patch(web, "restore_lime", return_value=None)
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "resolve_artifact", return_value=None)
        upload = self.patch(web, "upload_file")
        # A truncated local cache must be rebuilt too.
        (web.REPORT_DIR / pdf_filename(7)).write_bytes(b"")
        with self.client.get("/download/7") as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "application/pdf")
            self.assertTrue(response.data.startswith(b"%PDF-"))
            self.assertTrue(response.data.rstrip().endswith(b"%%EOF"))
            content = response.data
        upload.assert_called_once()
        with self.client.get("/download/7") as response:
            self.assertEqual(response.data, content)
        upload.assert_called_once()

    def test_saved_upload_survives_optional_llm_and_pdf_failures(self):
        self.login()
        self.patch(web, "quality_issue", return_value=None)
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        self.patch(web, "get_report", return_value=self.report)
        self.patch(web, "predict_severity", return_value={
            "model_used": True, "severity": 2, "confidence": .8,
            "severity_label": "Moderate", "probabilities": [.02, .03, .8, .1, .05],
        })
        self.patch(web, "load_model", return_value=object())
        self.patch(web, "generate_gradcam", return_value=None)
        self.patch(web, "upload_file")
        save = self.patch(web.clinical, "save_screening", return_value={"report_id": 7, "patient_id": 5, "replayed": False})
        self.patch(web, "explain_report", side_effect=RuntimeError("LLM unavailable"))
        self.patch(web, "_build_report_pdf", side_effect=RuntimeError("PDF unavailable"))
        form = self.form()
        form["patient_id"] = "5"
        response = self.client.post("/upload", data=form)
        self.assertEqual(response.location, "/result/7")
        save.assert_called_once()
        with self.client.session_transaction() as session:
            messages = " ".join(message for _, message in session.get("_flashes", []))
        self.assertIn("scan was saved", messages)
        self.assertNotIn("Analysis failed", messages)

    def test_directory_status_agrees_with_report_without_progression_rows(self):
        previous = dict(self.report, report_id=6, severity=3, date="2025-12-01")
        self.patch(database, "reports_for_page", return_value=[self.report, previous])
        directory = web._build_patient_directory([self.patient])
        self.assertEqual(directory[0]["latest_status"], "Improved")
        self.assertEqual(directory[0]["latest_severity"], 2)

    def test_reports_list_shows_all_reports(self):
        self.login()
        self.patch(database, "directory_page", return_value=([self.report], False))
        self.patch(database, "patients_for_page", return_value={5: self.patient})
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        response = self.client.get("/reports")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Reports", response.data)
        self.assertIn(b"#7", response.data)
        self.assertIn(b"Test Patient", response.data)

    def test_patients_list_includes_status_summary(self):
        self.login()
        directory = [{
            "patient": self.patient,
            "reports": [self.report],
            "progression": [{"status": "Worsened"}],
            "latest_status": "Worsened",
            "latest_severity": 2,
            "latest_severity_label": "Moderate",
            "summary": "Moderate DR — worsening",
        }]
        self.patch(database, "directory_page", return_value=([self.patient], False))
        self.patch(web, "_build_patient_directory", return_value=directory)
        response = self.client.get("/patients")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Patients", response.data)
        self.assertIn(b"Test Patient", response.data)
        self.assertIn(b"Moderate DR \xe2\x80\x94 worsening", response.data)

    def test_patient_status_summary_wording(self):
        self.assertEqual(web._patient_status_summary(None, "No scans", 0), "Awaiting first scan")
        self.assertEqual(web._patient_status_summary(2, "Worsened", 2), "Moderate DR — worsening")
        self.assertEqual(web._patient_status_summary(0, "Stable", 3), "No DR — stable")

    def test_followup_form_contains_patient_id(self):
        self.login()
        self.patch(web, "get_patient", return_value=self.patient)
        self.patch(web, "get_reports_for_patient", return_value=[self.report])
        response = self.client.get("/scan?patient_id=5")
        self.assertIn(b'name="patient_id" value="5"', response.data)

    def test_public_landing_and_scan_auth(self):
        landing = self.client.get("/")
        self.assertEqual(landing.status_code, 200)
        self.assertIn(b"NammaRetina", landing.data)
        self.assertEqual(self.client.get("/scan").status_code, 302)
        self.login()
        scan = self.client.get("/scan")
        self.assertEqual(scan.status_code, 200)
        self.assertIn(b"uploadForm", scan.data)
        # Private artifacts must not be reachable via /landing/
        self.assertEqual(self.client.get("/landing/../uploads/scan.png").status_code, 404)
        self.assertEqual(self.client.get("/static/landing/index.html").status_code, 404)

    def test_retina_mark_is_shared_across_public_and_clinical_pages(self):
        mark = "/landing/favicon.png"
        with self.client.get(mark) as image:
            self.assertEqual(image.status_code, 200)
            self.assertEqual(image.mimetype, "image/png")
        for path in ("/signin", "/privacy"):
            self.assertIn(f'<img src="{mark}"', self.client.get(path).get_data(as_text=True))
        self.login()
        html = self.client.get("/scan").get_data(as_text=True)
        self.assertEqual(html.count(f'<img src="{mark}"'), 2)  # sidebar and mobile header

    def test_descending_progression_and_ties(self):
        query = Mock()
        for method in ("select", "eq", "order", "range"):
            getattr(query, method).return_value = query
        query.execute.return_value.data = []
        sb = SimpleNamespace(table=lambda _: query)
        self.patch(database, "_get_sb", return_value=sb)
        database.get_progression_history(5, descending=True)
        self.assertEqual(query.order.call_args_list[0].kwargs, {"desc": True})
        self.assertEqual(query.order.call_args_list[1].args, ("progression_id",))

    def test_temporary_sqlite_path_never_calls_supabase(self):
        for call in [lambda: database.init_db(db_path="test.db"),
                     lambda: database.add_patient("Test", 50, "Female", "Test", db_path="test.db"),
                     lambda: database.get_reports_for_patient(5, db_path="test.db")]:
            with self.assertRaises(ValueError):
                call()

    def test_storage_failure_propagates(self):
        path = self.root / "scan.png"
        path.write_bytes(b"test")
        sb = Mock()
        sb.storage.from_.return_value.upload.side_effect = RuntimeError("Storage unavailable")
        self.patch(database, "_get_sb", return_value=sb)
        with self.assertRaises(RuntimeError):
            database.upload_file(str(path), "retinal-images", "uploads/scan.png")

    def test_training_and_inference_pixels_match(self):
        path = self.root / "scan.png"
        image = np.zeros((120, 160, 3), np.uint8)
        cv2.circle(image, (80, 60), 55, (60, 90, 170), -1)
        cv2.imwrite(str(path), image)
        offline, reason = preprocess_local.preprocess_single(str(path))
        expected = cv2.cvtColor(offline, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1
        np.testing.assert_array_equal(model_loader.preprocess_image(str(path))[0], expected)
        self.assertEqual(reason, "ok")

    def test_gradcam_failure_is_unavailable(self):
        path = self.root / "scan.png"
        Image.new("RGB", (80, 80), "red").save(path)
        self.patch(gradcam, "_compute_gradcam", side_effect=RuntimeError("Disconnected graph"))
        self.assertIsNone(gradcam.generate_gradcam(object(), str(path), 2, str(self.root)))
        self.assertFalse((self.root / "scan_gradcam.png").exists())

    def test_xai_does_not_invent_probabilities(self):
        self.patch(xai_engine, "compute_superpixel_saliency", return_value={})
        self.patch(xai_engine, "detect_lesions", return_value={})
        self.patch(xai_engine, "analyse_channel_features", return_value={})
        result = xai_engine.explain_prediction("unused", None, 2, 0.8)
        self.assertEqual(result["prob_chart"], [])
        self.assertEqual(result["decomposition"], [])
        self.assertEqual(result["counterfactuals"], [])
        scores = [0.02, 0.03, 0.8, 0.1, 0.05]
        result = xai_engine.explain_prediction("unused", None, 2, 0.8, scores)
        self.assertEqual([item["prob"] for item in result["prob_chart"]], [2, 3, 80, 10, 5])

    def test_progression_compares_explicit_prior_report(self):
        self.patch(progression, "get_patient", return_value=self.patient)
        self.patch(progression, "get_reports_for_patient", return_value=[
            dict(self.report, report_id=6, severity=3, date="2025-12-01"),
            self.report,
            dict(self.report, report_id=8, severity=4, date="2026-02-01"),
        ])
        self.patch(progression, "add_progression_record")
        result = progression.track_progression(5, 2, "2026-01-01", report_id=7)
        self.assertEqual(result["status"], "Improved")
        self.assertEqual(result["previous_severity"], 3)


if __name__ == "__main__":
    unittest.main()
