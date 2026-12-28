"""Generate independent, ephemeral comparison views. No visits or chart updates."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

import config
from gradcam import _apply_colormap, project_attention
from lime_explainer import explain_image_lime
from model_loader import inference_lock, load_model
from report_generator import _ScanPair
from research_model import ResearchModel, SIZE, SOURCE, DIGEST, bundle
from retinal_preprocessing import prepare_retina
from simulation import simulate_progression


def encode(data):
    return b64encode(data).decode("ascii")


def view(source, original, directory, size, model):
    rgb = prepare_retina(cv2.imread(str(source)), size)[:, :, ::-1].astype(np.float32)/127.5-1
    if size == SIZE:
        grade, advanced, cam = model.explain(rgb)
        review = model.params["review_floor"] <= advanced < model.params["threshold"]
        predict = model
        title = "Two-stage 448"
        pin = SOURCE
    else:
        def predict(batch):
            with inference_lock:
                return np.asarray(model(batch, training=False))
        grade = int(predict(rgb[None])[0].argmax())
        with inference_lock:
            cam = model.attention(rgb[None], grade, config.GRADCAM_LAYER_NAME)
        review = False
        title = "Original 224"
        pin = model.source_sha256
    if not np.isfinite(cam).all() or cam.max() <= 0:
        raise ValueError(f"{title} has no positive Grad-CAM signal")
    heat = project_attention(cam, original)
    alpha = .4*heat[:, :, None]
    overlay = np.clip(original*(1-alpha) + _apply_colormap(heat,config.GRADCAM_COLORMAP)*alpha,0,255)
    attention = directory/"attention.png"
    if not cv2.imwrite(str(attention), np.uint8(255*heat)):
        raise OSError("Cannot write attention")
    sim = simulate_progression(str(directory/"scan.png"), str(attention),
                               [{"status":"Initial"}], output_dir=directory)
    lime = explain_image_lime(str(source), predict, grade, n_samples=40,
                              n_segments=25, image_size=size, batch_size=1, seed=42, use_grid=True)
    images = [cv2.imencode(".jpg", overlay.astype(np.uint8))[1].tobytes(),
              cv2.imencode(".png", lime["overlay_rgb"][:,:,::-1])[1].tobytes(),
              Path(sim).read_bytes()]
    return dict(title=title, grade=grade, label=config.DR_CLASSES[grade], review=bool(review),
                pin=pin, images=images, fidelity=lime["fidelity_r2"])


def pdf(results, source, original, example):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen.canvas import Canvas
    stream = BytesIO()
    c = Canvas(stream, pagesize=A4)
    c.setTitle("NammaRetina research comparison")
    for result in results:
        c.setFillColorRGB(.03,.32,.30)
        c.setFont("Helvetica-Bold",11)
        c.drawString(38,798,"NAMMARETINA    /    RESEARCH COMPARISON")
        c.drawRightString(557,798,source)
        c.setFillColorRGB(.08,.19,.21)
        c.setFont("Helvetica-Bold",20)
        c.drawString(38,762,f"{result['title']}     {result['label']}  ({result['grade']}/4)")
        c.setFont("Helvetica",10)
        c.drawString(38,741,"   |   ".join(f"{r['title']}  {r['label']}" for r in results))
        c.drawString(38,721,"Research only. Both models can miss advanced disease. Review independently.")
        if result["review"]:
            c.drawString(38,705,"The two-stage detector also flagged this image for review.")
        grad, lime, sim = (BytesIO(data) for data in result["images"])
        pairs = [
            _ScanPair(("Original scan",BytesIO(original),"The same photograph was used for both predictions."),
                      ("Grad-CAM",grad,"Warm colors show stronger activation for the selected grade.")),
            _ScanPair(("LIME",lime,f"40 masked views. Local fit R-squared {result['fidelity']:.2f}."),
                      ("Simulation",sim,"Illustrative attention only. This does not predict future damage."))]
        for y,pair in zip((431,165),pairs):
            pair.wrap(519,248)
            pair.drawOn(c,38,y)
        c.setFont("Helvetica",9)
        c.drawString(38,138,"The 448 model missed 4/32 advanced cases and all 5 mild grades on the IDRiD test.")
        c.drawString(38,124,"The 224 model missed 23/32 advanced cases. Neither model is clinically validated.")
        c.setFont("Helvetica",8)
        c.drawString(38,99,"Checkpoint SHA-256  "+result["pin"])
        if result["pin"] == SOURCE:
            c.drawString(38,86,"Calibrated bundle  "+DIGEST)
        if example:
            c.drawString(38,64,"IDRiD 006, severe. Porwal et al. (2018), doi:10.5281/zenodo.17219542. Resized with overlays.")
            c.drawString(38,51,"CC BY 4.0   https://creativecommons.org/licenses/by/4.0/")
        c.showPage()
    c.save()
    return stream.getvalue()


def compare(path, report_id=None):
    # Run from the exact source. Only display images are downsampled.
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        with Image.open(path) as image:
            image.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            image.convert("RGB").save(directory/"scan.png")
        original = cv2.imread(str(directory/"scan.png"))
        photo = cv2.imencode(".jpg", original)[1].tobytes()
        results = [view(path, original, directory, 224, load_model()),
                   view(path, original, directory, SIZE, ResearchModel(bundle()))]
        caption = f"Report #{report_id}" if report_id else "IDRiD 006"
        document = pdf(results,caption,photo,report_id is None)
        for row in results:
            row["images"] = [encode(img) for img in row["images"]]
        return dict(results=results, original=encode(photo), document=encode(document))
