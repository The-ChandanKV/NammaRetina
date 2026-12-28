"""Keep legacy Render services isolated from clinical data and authentication."""
import os

from flask import Flask, redirect, request

PRIMARY = "https://nammaretina.onrender.com"
REDIRECT_SERVICES = {"srv-dbat8kvbtjjs738hbang", "srv-dbatbdu7bikc73ata1b0"}


def redirect_site():
    site = Flask(__name__, static_folder=None)

    @site.before_request
    def primary_site():
        # Never forward POST bodies, OAuth codes, tokens or arbitrary query strings.
        path = request.path if request.method in {"GET", "HEAD"} else "/"
        if path.startswith("/auth/"):
            path = "/signin"
        response = redirect(PRIMARY + path, code=303 if request.method not in {"GET", "HEAD"} else 302)
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    return site


if os.getenv("RENDER_SERVICE_ID") in REDIRECT_SERVICES:
    app = redirect_site()
else:
    from pathlib import Path
    import cv2
    cv2.setNumThreads(1)

    # Serving uses the calibrated decision rule. Historical explanations retain
    # the verified checkpoint that produced that visit's grade.
    os.environ.setdefault("RETINA_CLASSIFIER", "calibrated448")

    lite_path = os.getenv("MODEL_LITE_PATH")
    if lite_path and not Path(lite_path).is_file():
        raise RuntimeError("Missing clinical weights. Rebuild with MODEL_URL or the weights build context.")
    from app import app
