"""Validated clinical input, transactional operations and scoped exports."""
from datetime import datetime, timezone
import hashlib
import io
import logging
import uuid

from flask import abort, jsonify, request, send_file, session
from postgrest.exceptions import APIError

import access_control as access
import database
from reporting import normalize_report


def clinical_fields(form, age):
    mrn = form.get("mrn", "").strip()
    diabetes = form.get("diabetes_type", "")
    years = form.get("diabetes_years", "").strip()
    a1c = form.get("hba1c", "").strip()
    if len(mrn) > 64 or diabetes not in {"", "Type 1", "Type 2", "Gestational", "Other"}:
        abort(400, "Invalid medical record number or diabetes type.")
    try:
        years = int(years) if years else None
        a1c = float(a1c) if a1c else None
    except ValueError:
        abort(400, "Invalid duration or HbA1c.")
    if years is not None and not 0 <= years <= age:
        abort(400, "Diabetes duration must fall within the patient's age.")
    if a1c is not None and not 0 <= a1c <= 100:
        abort(400, "HbA1c must be a percentage.")
    return dict(mrn=mrn or None, diabetes_type=diabetes or None, diabetes_years=years, hba1c=a1c)


def discard_staged(objects):
    """Only discard request-owned objects on a known rollback or a replay."""
    for bucket, path in objects:
        try:
            database._get_sb().storage.from_(bucket).remove([path])
        except Exception:
            logging.getLogger(__name__).warning("Staged artifact cleanup failed: %s", path)


def save_screening(patient_id, demographics, exam, submission):
    exam.update(ip=request.remote_addr, agent=request.user_agent.string[:300])
    return database._get_sb().rpc("save_screening", {
        "actor": session["user_id"], "existing_id": patient_id,
        "demographics": demographics, "exam": exam, "submission": submission,
    }).execute().data


def change_patient(patient_id, operation, fields, target_id=None):
    revision = request.form.get("revision", type=int)
    if not revision:
        abort(400)
    try:
        database._get_sb().rpc("change_patient", {
            "actor": session["user_id"], "source_id": patient_id,
            "expected_revision": revision, "operation": operation,
            "fields": fields, "target_id": target_id,
        }).execute()
    except APIError as error:
        if error.code == "23505":
            abort(409, "This medical record number already exists. Check the patient directory.")
        if error.code in {"P0001", "P0002"}:
            abort(409, "The record changed or became unavailable. Refresh and review it again.")
        raise


def archived_patients():
    query = (database._get_sb().table("patients").select("patient_id,name,revision,archived_at")
             .eq("org_id", session["org_id"]).not_.is_("archived_at", "null")
             .is_("merged_into", "null").order("patient_id", desc=True))
    return database._fetch_all(query)


def versions(report_id):
    query = (database._get_sb().table("report_versions")
             .select("version_id,signed_at,snapshot->>reviewer,snapshot->>note")
             .eq("org_id", session["org_id"]).eq("report_id", report_id)
             .order("version_id", desc=True))
    return database._fetch_all(query)


def sign_report(report, context, render):
    note = request.form.get("note", "").strip()
    if not note or len(note) > 2000 or request.form.get("attest") != "yes":
        abort(400, "Enter a review note and confirm the attestation.")
    if request.form.get("revision", type=int) != report["patient_revision"]:
        abort(409, "Patient details changed. Refresh before signing.")
    signed_at = datetime.now(timezone.utc).isoformat()
    review = dict(reviewer=session["username"], note=note, signed_at=signed_at)
    context["review"] = review
    key = f"versions/{uuid.uuid4().hex}.pdf"
    pdf = render(context)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    database.upload_file(str(pdf), database.BUCKET_REPORTS, key, overwrite=False)
    try:
        database._get_sb().table("report_versions").insert({
            "org_id": session["org_id"], "report_id": report["report_id"],
            "signed_by": session["user_id"], "signed_at": signed_at,
            "snapshot": dict(review, report=context["report"], patient=context["patient"],
                             progression=context["progression"], recommendation=context["recommendation"],
                             interpretation=context["interpretation"], format_version=context["format_version"]),
            "pdf_key": key, "pdf_sha256": digest,
        }).execute()
    except APIError as error:
        if error.code in {"P0001", "23503"}:
            discard_staged([(database.BUCKET_REPORTS, key)])
            abort(409, "The patient record changed. Review the latest screening before signing.")
        raise


def download_version(report, version_id):
    sb = database._get_sb()
    rows = (sb.table("report_versions").select("pdf_key,pdf_sha256")
            .eq("org_id", session["org_id"]).eq("report_id", report["report_id"])
            .eq("version_id", version_id).execute().data)
    if not rows:
        abort(404)
    access.audit("signed_pdf", report["patient_id"], report["report_id"], record_ids=[version_id])
    data = sb.storage.from_(database.BUCKET_REPORTS).download(rows[0]["pdf_key"])
    if hashlib.sha256(data).hexdigest() != rows[0]["pdf_sha256"]:
        abort(503, "Signed file verification failed.")
    return send_file(io.BytesIO(data), mimetype="application/pdf", as_attachment=True,
                     download_name=f"Report-{report['report_id']}-signed-{version_id}.pdf")


def fhir_bundle(patient, reports):
    patient_ref = f"urn:uuid:{uuid.uuid4()}"
    record = {"resourceType": "Patient", "id": str(patient["patient_id"]),
              "name": [{"text": patient["name"]}], "gender": (patient.get("gender") or "unknown").lower()}
    if record["gender"] not in {"male", "female", "other"}:
        record["gender"] = "unknown"
    if patient.get("mrn"):
        record["identifier"] = [{"value": patient["mrn"]}]
    entries = [{"fullUrl": patient_ref, "resource": record}]
    for row in reports:
        report = normalize_report(row)
        if not report["model_used"]:
            continue
        resource = {"resourceType": "DiagnosticReport", "id": str(report["report_id"]),
                    "status": "preliminary", "subject": {"reference": patient_ref},
                    "code": {"text": "AI-assisted diabetic retinopathy screening"},
                    "conclusion": f"{report['severity_label']} | Model score {report['confidence_pct']}% | "
                                  f"Eye: {report.get('eye') or 'unspecified'}"}
        if report.get("date"):
            resource["effectiveDateTime"] = str(report["date"])[:10]
        entries.append({"fullUrl": f"urn:uuid:{uuid.uuid4()}", "resource": resource})
    response = jsonify(resourceType="Bundle", type="collection", entry=entries)
    response.mimetype = "application/fhir+json"
    response.headers["Content-Disposition"] = f'attachment; filename="patient-{patient["patient_id"]}.json"'
    return response
