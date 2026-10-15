import sys
import unittest
from pathlib import Path

ROOT = Path("d:/CKD_Digital_twin").resolve()
sys.path.insert(0, str(ROOT))

from services.inference_service import predict_patient

class TestRenovaInferenceRegression(unittest.TestCase):
    
    def setUp(self):
        self.cases = {
            "low_risk": {
                'bp': 100, 'sg': 1.025, 'al': 0, 'su': 0,
                'rbc': 1, 'bu': 10, 'sc': 0.6,
                'sod': 142, 'pot': 4.1,
                'hemo': 15.5, 'wbcc': 6000,
                'rbcc': 5.2, 'htn': 0
            },
            "moderate_risk": {
                'bp': 120, 'sg': 1.020, 'al': 0, 'su': 0,
                'rbc': 1, 'bu': 20, 'sc': 1.0,
                'sod': 140, 'pot': 4.2,
                'hemo': 14.0, 'wbcc': 8000,
                'rbcc': 5.0, 'htn': 0
            },
            "elevated_risk": {
                'bp': 190, 'sg': 1.005, 'al': 5, 'su': 4,
                'rbc': 1, 'bu': 100, 'sc': 8.0,
                'sod': 125, 'pot': 6.0,
                'hemo': 7.0, 'wbcc': 15000,
                'rbcc': 2.8, 'htn': 1
            }
        }

    def test_low_risk_classification(self):
        res = predict_patient(self.cases["low_risk"])
        self.assertEqual(res["prediction"], 0)
        self.assertLess(res["risk_score"], 0.40)
        self.assertEqual(res["risk_category"], "Lower CKD Risk")
        self.assertAlmostEqual(res["risk_score"], 0.02965006, places=6)

    def test_moderate_risk_classification(self):
        res = predict_patient(self.cases["moderate_risk"])
        self.assertEqual(res["prediction"], 0)
        self.assertLess(res["risk_score"], 0.40)
        self.assertEqual(res["risk_category"], "Lower CKD Risk")
        self.assertAlmostEqual(res["risk_score"], 0.03161615, places=6)
        self.assertEqual(len(res["model_features"]), 13)

    def test_elevated_risk_classification(self):
        res = predict_patient(self.cases["elevated_risk"])
        self.assertEqual(res["prediction"], 1)
        self.assertGreater(res["risk_score"], 0.40)
        self.assertEqual(res["risk_category"], "Higher CKD Risk")
        self.assertAlmostEqual(res["risk_score"], 0.68092931, places=6)

    def test_deterministic_output(self):
        """Ensure repeated executions return identical outputs down to float precision."""
        res1 = predict_patient(self.cases["moderate_risk"])
        res2 = predict_patient(self.cases["moderate_risk"])
        self.assertAlmostEqual(res1["risk_score"], res2["risk_score"], places=10)
        self.assertEqual(res1["prediction"], res2["prediction"])
        for sf1, sf2 in zip(res1["shap_features"], res2["shap_features"]):
            self.assertEqual(sf1["feature"], sf2["feature"])
            self.assertAlmostEqual(sf1["shap_value"], sf2["shap_value"], places=10)

if __name__ == "__main__":
    unittest.main()
