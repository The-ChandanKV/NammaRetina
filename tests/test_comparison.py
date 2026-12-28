import os
import unittest
from unittest.mock import patch

import numpy as np

import config
import database
from research_model import calibrate, ResearchModel

with patch.dict(os.environ, SKIP_BOOTSTRAP="1"), patch.object(config, "SECRET_KEY", "offline-test-only-" * 3), patch.object(config, "SECRET_KEY_IS_DEFAULT", False):
    import app as web
    import comparison_routes as routes


class ComparisonTests(unittest.TestCase):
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

    def test_guest_cannot_access_a_report(self):
        client = web.app.test_client()
        self.assertEqual(client.get("/report/10/compare").status_code,302)
        self.assertEqual(client.post("/research/example").status_code,400)
        with client.session_transaction() as s:
            s["csrf_token"]="csrf"
        self.assertEqual(client.post("/research/example",data=dict(csrf_token="csrf",report_id=10)).status_code,400)
        self.assertEqual(client.get("/research/example").status_code,200)

    def test_assignment_rechecked_before_showing_cached_results(self):
        member = dict(user_id="doctor",username="Doc",org_id=2,role="doctor",session_version=7)
        client = web.app.test_client()
        with client.session_transaction() as s:
            s.update(member,csrf_token="csrf")
        with patch.object(database,"active_member",return_value=member), patch.object(web,"get_report",return_value=None):
            self.assertEqual(client.get("/report/10/compare").status_code,404)
