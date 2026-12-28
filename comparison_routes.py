"""Short-lived jobs in the single free worker. No patient data in the demo."""
from pathlib import Path
from threading import Lock, Thread, Timer

from flask import abort, redirect, render_template, request, session, url_for

import access_control as access
import config
from comparison import compare
from reporting import normalize_report

_jobs = {}
_lock = Lock()
_SAMPLE = ("fixed-example",)


def register(app, login_required, slot, get_report, resolve, upload_dir):
    def run(key, path, report_id):
        try:
            result = compare(str(path), report_id)
        except Exception:
            app.logger.exception("Comparison unavailable")
            result = False
        with _lock:
            _jobs[key] = result
        slot.release()
        if report_id is not None or not result:
            def expire():
                with _lock:
                    if _jobs.get(key) is result:
                        _jobs.pop(key, None)
            timer = Timer(300, expire)
            timer.daemon = True
            timer.start()

    def page(key, report_id):
        status = "ready"
        payload = {}
        with _lock:
            if key in _jobs:
                result = _jobs[key]
                if result is None:
                    status = "running"
                elif result is False:
                    status = "failed"
                else:
                    status = "complete"
                    payload = result
        return render_template("comparison.html", report_id=report_id, status=status, **payload)

    def start(key, report_id, path):
        access.limit(("comparison",session.get("user_id") or request.remote_addr), 4, 300)
        with _lock:
            if key in _jobs and _jobs[key] is not False:
                return
            if not slot.acquire(blocking=False):
                abort(429, "A scan is being processed. Please retry shortly.")
            try:
                if report_id is not None:
                    path = resolve(path, upload_dir)
                    if not path:
                        abort(404)
                _jobs[key] = None
                Thread(target=run, args=(key,path,report_id), daemon=True).start()
            except BaseException:
                _jobs.pop(key,None)
                slot.release()
                raise

    @app.route("/report/<int:report_id>/compare", methods=["GET","POST"])
    @login_required
    def compare_report(report_id):
        row = get_report(report_id)
        if not row or not normalize_report(dict(row))["model_used"] or not row.get("image_path"):
            abort(404)
        # Re-check organization, assignment and session on every page load.
        key = (session["org_id"],session["user_id"],session["session_version"],report_id,row["image_path"])
        if request.method == "POST":
            access.audit(request.endpoint,row["patient_id"],report_id)
            start(key,report_id,row["image_path"])
            return redirect(url_for("compare_report",report_id=report_id),code=303)
        return page(key,report_id)

    @app.route("/research/example", methods=["GET","POST"])
    def comparison_example():
        # Only a fixed, credited public photograph. No input path or patient lookup.
        if request.method == "POST":
            if request.files or set(request.form)-{"csrf_token"}:
                abort(400)
            start(_SAMPLE,None,Path(config.BASE_DIR)/"examples"/"IDRiD_006.jpg")
            return redirect(url_for("comparison_example"),code=303)
        return page(_SAMPLE,None)
