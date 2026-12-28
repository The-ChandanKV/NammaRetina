"""Public fixed-image example using the same inference and PDF pipeline as visits."""
from base64 import b64encode
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread, Lock

import cv2
from flask import abort, redirect, render_template, request, url_for
from PIL import Image

import access_control as access
import config
from gradcam import generate_gradcam, attention_path_for_heatmap
from lime_explainer import explain_with_loaded_model
from model_loader import load_model, model_fingerprint, predict_severity
from report_generator import generate_pdf
from reporting import build_report_context
from scan_exchange import save_scan
from scan_quality import quality_issue
from simulation import simulate_progression
from treatment import get_treatment_recommendation


def example():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        source = folder/"example.png"
        with (Path(config.BASE_DIR)/"examples"/"IDRiD_006.jpg").open("rb") as stream:
            save_scan(stream,source)
        if quality_issue(str(source)):
            raise ValueError("Example did not pass image checks")
        result = predict_severity(str(source))
        if not result["model_used"]:
            raise ValueError("Model unavailable")
        grade = result["severity"]
        heat = generate_gradcam(load_model(),str(source),grade,tmp)
        if not heat:
            raise ValueError("Grad-CAM unavailable")
        today = date.today().isoformat()
        patient = dict(patient_id=0,name="Public research example - IDRiD 006",age=None,
                       gender=None,diabetes_history="Not supplied")
        advice = get_treatment_recommendation(grade)
        report = dict(report_id=0,patient_id=0,date=today,severity=grade,confidence=result["confidence"],
                      recommendation=advice,model_sha256=model_fingerprint())
        context = build_report_context(report,patient,[])
        sim = simulate_progression(str(source),str(attention_path_for_heatmap(heat)),
                                   context["progression"],output_dir=tmp)
        lime = explain_with_loaded_model(str(source),grade,n_samples=40,n_segments=25,
                                         seed=42,use_grid=True,batch_size=1)
        png = cv2.imencode(".png",lime["overlay_rgb"][:,:,::-1])[1].tobytes()
        pdf = generate_pdf(0,patient,grade,result["severity_label"],result["confidence"],advice,"",
                           heatmap_path=heat,simulation_path=sim,report_date=today,output_dir=tmp,
                           report_context=context,image_path=str(source),lime_png=png)
        def preview(path):
            from io import BytesIO
            with Image.open(path) as image:
                image.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                stream = BytesIO()
                image.convert("RGB").save(stream,format="JPEG",quality=93)
                return b64encode(stream.getvalue()).decode()
        return dict(grade=grade,label=result["severity_label"],photo=preview(source),heat=preview(heat),
                    lime=b64encode(png).decode(),sim=preview(sim),pdf=b64encode(Path(pdf).read_bytes()).decode())


def register(app,slot):
    lock = Lock()
    state = {"status":"ready"}

    def run():
        try:
            result = example()
            with lock:
                state.update(status="complete",**result)
        except Exception:
            app.logger.exception("Public example unavailable")
            with lock:
                state.update(status="failed")
        finally:
            slot.release()

    @app.route("/research/example",methods=["GET","POST"])
    def research_example():
        # This endpoint cannot select a patient, report, upload or file path.
        if request.method=="POST":
            if request.files or set(request.form)-{"csrf_token"}:
                abort(400)
            access.limit(("example",request.remote_addr),4,300)
            with lock:
                if state["status"] in ("ready","failed"):
                    if not slot.acquire(blocking=False):
                        abort(429)
                    state.update(status="running")
                    try:
                        Thread(target=run,daemon=True).start()
                    except RuntimeError:
                        state.update(status="failed")
                        slot.release()
                        raise
            return redirect(url_for("research_example"),code=303)
        with lock:
            snapshot = state.copy()
        return render_template("research_example.html",**snapshot)
