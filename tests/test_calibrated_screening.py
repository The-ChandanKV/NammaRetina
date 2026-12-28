import os
import unittest
from unittest.mock import patch

import numpy as np

import config
import database
from research_model import calibrate, ResearchModel

with patch.dict(os.environ, SKIP_BOOTSTRAP="1"), patch.object(config, "SECRET_KEY", "offline-test-only-" * 3), patch.object(config, "SECRET_KEY_IS_DEFAULT", False):
    import app as web


class CalibratedScreeningTests(unittest.TestCase):
    def test_artifact_rejected_before_loading(self):
        with self.assertRaises(ValueError):
            ResearchModel(__file__)

    def test_hierarchical_grade_and_derivative(self):
        rng = np.random.default_rng(12)
        def head(n):
            return dict(coef=rng.normal(size=(n,6)),intercept=np.zeros(n))
        params = dict(gate=head(1),lower=head(3),upper=head(1),threshold=.5)
        params["gate"]["coef"] *= 0
        params["gate"]["intercept"] += .01
        params["lower"]["intercept"][0] = 10
        params["upper"]["coef"] *= 0
        x = np.array([.42,.1,.2,.3,.2,.2])
        grade,q,jac,_ = calibrate(x,params)
        self.assertEqual(grade,3)
        self.assertEqual(q.argmax(),0)
        for k,delta in enumerate(np.eye(6)*1e-6):
            diff = np.log(calibrate(x+delta,params)[1])-np.log(calibrate(x-delta,params)[1])
            np.testing.assert_allclose(diff/2e-6,jac[:,k],atol=1e-6)

    def test_example_rejects_patient_data_and_comparison_is_removed(self):
        client = web.app.test_client()
        self.assertEqual(client.get("/report/10/compare").status_code,404)
        self.assertEqual(client.post("/research/example").status_code,400)
        with client.session_transaction() as s:
            s["csrf_token"]="csrf"
        self.assertEqual(client.post("/research/example",data=dict(csrf_token="csrf",report_id=10)).status_code,400)
        self.assertEqual(client.get("/research/example").status_code,200)

    def test_only_the_selected_grade_is_used(self):
        import model_loader
        model = object.__new__(ResearchModel)
        model.classify = lambda image: (3,np.array([[.4,.03,.06,.28,.23]]))
        with patch.object(model_loader,"load_model",return_value=model), patch.object(
                model_loader,"preprocess_image",return_value=np.zeros((1,448,448,3))) as prep:
            result = model_loader.predict_severity("scan.png")
        prep.assert_called_once_with("scan.png",448)
        self.assertEqual(result["severity"],3)
        self.assertEqual(result["confidence"],.28)

    def test_evaluation_matches_release_pin(self):
        from research_model import DIGEST
        member = dict(user_id="admin",username="Tester",org_id=1,role="admin",session_version=1)
        client = web.app.test_client()
        with client.session_transaction() as s:
            s.update(member,csrf_token="csrf")
        with patch.object(database,"active_member",return_value=member), patch.object(web,"model_fingerprint",return_value=DIGEST):
            page = client.get("/evaluation")
            scan = client.get("/scan")
        self.assertEqual(scan.status_code,200)
        self.assertNotIn(b"correctly graded",scan.data)
        self.assertIn(b"A low grade cannot rule out advanced disease",scan.data)
        self.assertEqual(page.status_code,200)
        self.assertNotIn(b"accuracy",page.data.lower())
        self.assertNotIn(b"64.08%",page.data)
        self.assertNotIn(b"66/103",page.data)
        self.assertNotIn(b"acc=",page.data)
        self.assertNotIn(b"0.641",page.data)
        self.assertIn(b"Severe 13/19",page.data)
        self.assertIn(b"Proliferative 7/13",page.data)
        self.assertNotIn(b"46.60%",page.data)

    def test_unknown_report_never_gets_a_new_explanation(self):
        import model_loader
        with patch.dict(os.environ,RETINA_CLASSIFIER="calibrated448"):
            self.assertIsNone(model_loader.report_model("unverified"))
            self.assertIsNone(model_loader.report_model(None))
