# tests/test_fabric_analyzer.py
import unittest
import sys
import os
import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.core.fabric_analyzer import FabricAnalyzer

class TestFabricAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = FabricAnalyzer()
        self.sample_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    def test_color_analysis(self):
        analysis = self.analyzer._analyze_colors(self.sample_image)
        
        self.assertIn('dominant_colors', analysis)
        self.assertIn('color_distribution', analysis)
        self.assertEqual(len(analysis['dominant_colors']), 5)
    
    def test_texture_analysis(self):
        gray = cv2.cvtColor(self.sample_image, cv2.COLOR_BGR2GRAY)
        texture_features = self.analyzer._analyze_texture(gray)
        
        self.assertIn('contrast', texture_features)
        self.assertIn('homogeneity', texture_features)
        self.assertIsInstance(texture_features['energy'], float)
    
    def test_pattern_classification(self):
        gray = cv2.cvtColor(self.sample_image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(self.sample_image, cv2.COLOR_BGR2HSV)
        pattern_type = self.analyzer._classify_pattern(gray, hsv)
        
        self.assertIn(pattern_type, self.analyzer.pattern_types)

if __name__ == '__main__':
    unittest.main()