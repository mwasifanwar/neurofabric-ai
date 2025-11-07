# tests/test_defect_detector.py
import unittest
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.core.defect_detector import DefectDetector

class TestDefectDetector(unittest.TestCase):
    def setUp(self):
        self.detector = DefectDetector()
        self.sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    def test_defect_detection_structure(self):
        results = self.detector.detect_defects(self.sample_image)
        
        self.assertIn('defect_present', results)
        self.assertIn('defect_type', results)
        self.assertIn('confidence', results)
        self.assertIn('defect_location', results)
    
    def test_traditional_analysis(self):
        analysis = self.detector._traditional_analysis(self.sample_image)
        
        self.assertIn('blob_analysis', analysis)
        self.assertIn('edge_anomalies', analysis)
        self.assertIn('texture_inconsistencies', analysis)
    
    def test_anomaly_detection(self):
        anomaly_analysis = self.detector._anomaly_detection(self.sample_image)
        
        self.assertIn('anomaly_score', anomaly_analysis)
        self.assertIn('is_anomaly', anomaly_analysis)

if __name__ == '__main__':
    unittest.main()