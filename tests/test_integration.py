# tests/test_integration.py
import unittest
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.core.fabric_analyzer import FabricAnalyzer
from src.core.defect_detector import DefectDetector
from src.core.quality_controller import QualityController

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.fabric_analyzer = FabricAnalyzer()
        self.defect_detector = DefectDetector()
        self.quality_controller = QualityController()
        
        self.sample_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    def test_end_to_end_analysis(self):
        fabric_analysis = self.fabric_analyzer.analyze_fabric_pattern(self.sample_image)
        defect_analysis = self.defect_detector.detect_defects(self.sample_image)
        quality_report = self.quality_controller.assess_quality(fabric_analysis, defect_analysis)
        
        self.assertIn('overall_quality_score', quality_report)
        self.assertIn('quality_grade', quality_report)
        self.assertIn('pass_fail', quality_report)
        
        self.assertTrue(0 <= quality_report['overall_quality_score'] <= 1)

if __name__ == '__main__':
    unittest.main()