# core/quality_controller.py
import cv2
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
import json

class QualityController:
    def __init__(self):
        self.quality_metrics = {}
        self.defect_history = []
        self.quality_thresholds = {
            'color_consistency': 0.8,
            'pattern_alignment': 0.9,
            'defect_density': 0.05,
            'structural_integrity': 0.85
        }
        
    def assess_quality(self, fabric_analysis: Dict, defect_analysis: Dict) -> Dict[str, Any]:
        quality_scores = {}
        
        quality_scores['color_quality'] = self._assess_color_quality(fabric_analysis)
        quality_scores['pattern_quality'] = self._assess_pattern_quality(fabric_analysis)
        quality_scores['structural_quality'] = self._assess_structural_quality(fabric_analysis)
        quality_scores['defect_quality'] = self._assess_defect_quality(defect_analysis)
        
        overall_quality = self._compute_overall_quality(quality_scores)
        
        quality_grade = self._assign_quality_grade(overall_quality)
        
        result = {
            'overall_quality_score': overall_quality,
            'quality_grade': quality_grade,
            'component_scores': quality_scores,
            'pass_fail': overall_quality >= 0.7,
            'defect_summary': self._summarize_defects(defect_analysis),
            'improvement_recommendations': self._generate_recommendations(quality_scores)
        }
        
        self._update_quality_history(result)
        
        return result
    
    def _assess_color_quality(self, fabric_analysis: Dict) -> float:
        color_analysis = fabric_analysis.get('color_analysis', {})
        quality_metrics = fabric_analysis.get('quality_metrics', {})
        
        color_variance = color_analysis.get('color_variance', [0, 0, 0])
        avg_variance = np.mean(color_variance)
        
        color_consistency = quality_metrics.get('color_consistency', 0.5)
        brightness = color_analysis.get('brightness', 0.5)
        
        color_score = (
            (1 - min(avg_variance / 1000, 1)) * 0.4 +
            color_consistency * 0.4 +
            (1 - abs(brightness - 0.5) * 2) * 0.2
        )
        
        return max(0, min(1, color_score))
    
    def _assess_pattern_quality(self, fabric_analysis: Dict) -> float:
        structural_features = fabric_analysis.get('structural_features', {})
        texture_analysis = fabric_analysis.get('texture_analysis', {})
        
        uniformity = structural_features.get('uniformity', 0.5)
        smoothness = structural_features.get('smoothness', 0.5)
        pattern_density = structural_features.get('pattern_density', 0.5)
        
        contrast = texture_analysis.get('contrast', 0)
        homogeneity = texture_analysis.get('homogeneity', 0)
        
        pattern_score = (
            (1 - min(uniformity, 1)) * 0.3 +
            smoothness * 0.3 +
            (1 - abs(pattern_density - 0.3) * 2) * 0.2 +
            homogeneity * 0.2
        )
        
        return max(0, min(1, pattern_score))
    
    def _assess_structural_quality(self, fabric_analysis: Dict) -> float:
        quality_metrics = fabric_analysis.get('quality_metrics', {})
        structural_features = fabric_analysis.get('structural_features', {})
        
        sharpness = quality_metrics.get('sharpness', 0)
        noise_level = quality_metrics.get('noise_level', 0)
        smoothness = structural_features.get('smoothness', 0.5)
        
        normalized_sharpness = min(sharpness / 1000, 1)
        normalized_noise = 1 - min(noise_level / 50, 1)
        
        structural_score = (
            normalized_sharpness * 0.4 +
            normalized_noise * 0.4 +
            smoothness * 0.2
        )
        
        return max(0, min(1, structural_score))
    
    def _assess_defect_quality(self, defect_analysis: Dict) -> float:
        defect_present = defect_analysis.get('defect_present', False)
        severity_score = defect_analysis.get('severity_score', 0)
        anomaly_score = defect_analysis.get('anomaly_score', 0)
        confidence = defect_analysis.get('confidence', 0)
        
        if not defect_present:
            return 1.0
        
        defect_locations = defect_analysis.get('defect_location', [])
        total_defect_area = sum(loc.get('area', 0) for loc in defect_locations)
        
        area_penalty = min(total_defect_area / 10000, 1)
        severity_penalty = severity_score
        anomaly_penalty = max(0, anomaly_score)
        
        defect_score = 1 - (area_penalty * 0.4 + severity_penalty * 0.4 + anomaly_penalty * 0.2)
        
        return max(0, defect_score)
    
    def _compute_overall_quality(self, quality_scores: Dict[str, float]) -> float:
        weights = {
            'color_quality': 0.25,
            'pattern_quality': 0.30,
            'structural_quality': 0.25,
            'defect_quality': 0.20
        }
        
        overall_score = 0
        for component, score in quality_scores.items():
            overall_score += score * weights.get(component, 0)
        
        return max(0, min(1, overall_score))
    
    def _assign_quality_grade(self, quality_score: float) -> str:
        if quality_score >= 0.9:
            return 'A+ (Excellent)'
        elif quality_score >= 0.8:
            return 'A (Very Good)'
        elif quality_score >= 0.7:
            return 'B (Good)'
        elif quality_score >= 0.6:
            return 'C (Average)'
        elif quality_score >= 0.5:
            return 'D (Poor)'
        else:
            return 'F (Reject)'
    
    def _summarize_defects(self, defect_analysis: Dict) -> Dict[str, Any]:
        defect_type = defect_analysis.get('defect_type', 'no_defect')
        locations = defect_analysis.get('defect_location', [])
        severity = defect_analysis.get('severity_score', 0)
        
        total_area = sum(loc.get('area', 0) for loc in locations)
        defect_count = len(locations)
        
        return {
            'defect_type': defect_type,
            'defect_count': defect_count,
            'total_defect_area': total_area,
            'average_severity': severity,
            'critical_defects': sum(1 for loc in locations if loc.get('area', 0) > 1000)
        }
    
    def _generate_recommendations(self, quality_scores: Dict[str, float]) -> List[str]:
        recommendations = []
        
        if quality_scores['color_quality'] < 0.7:
            recommendations.append("Improve color consistency and reduce variance")
        
        if quality_scores['pattern_quality'] < 0.7:
            recommendations.append("Enhance pattern alignment and regularity")
        
        if quality_scores['structural_quality'] < 0.7:
            recommendations.append("Address structural issues and reduce noise")
        
        if quality_scores['defect_quality'] < 0.8:
            recommendations.append("Implement stricter defect detection and repair")
        
        if not recommendations:
            recommendations.append("Maintain current quality standards")
        
        return recommendations
    
    def _update_quality_history(self, quality_result: Dict[str, Any]):
        self.defect_history.append({
            'timestamp': np.datetime64('now'),
            'quality_score': quality_result['overall_quality_score'],
            'defect_summary': quality_result['defect_summary'],
            'pass_fail': quality_result['pass_fail']
        })
        
        if len(self.defect_history) > 1000:
            self.defect_history = self.defect_history[-1000:]
    
    def get_quality_trends(self) -> Dict[str, Any]:
        if len(self.defect_history) < 2:
            return {'trend': 'insufficient_data'}
        
        scores = [entry['quality_score'] for entry in self.defect_history]
        timestamps = [entry['timestamp'] for entry in self.defect_history]
        
        recent_scores = scores[-50:]
        trend_slope = self._compute_trend_slope(recent_scores)
        
        pass_rate = sum(1 for entry in self.defect_history if entry['pass_fail']) / len(self.defect_history)
        
        return {
            'average_quality': np.mean(scores),
            'quality_std': np.std(scores),
            'trend_direction': 'improving' if trend_slope > 0.01 else 'declining' if trend_slope < -0.01 else 'stable',
            'pass_rate': pass_rate,
            'total_assessments': len(self.defect_history)
        }
    
    def _compute_trend_slope(self, data: List[float]) -> float:
        if len(data) < 2:
            return 0.0
        
        x = np.arange(len(data))
        slope, _ = np.polyfit(x, data, 1)
        return slope
    
    def generate_quality_report(self, fabric_analysis: Dict, defect_analysis: Dict, 
                              design_analysis: Dict = None) -> Dict[str, Any]:
        quality_assessment = self.assess_quality(fabric_analysis, defect_analysis)
        trends = self.get_quality_trends()
        
        report = {
            'summary': {
                'overall_quality': quality_assessment['overall_quality_score'],
                'quality_grade': quality_assessment['quality_grade'],
                'production_status': 'PASS' if quality_assessment['pass_fail'] else 'FAIL'
            },
            'detailed_analysis': {
                'fabric_analysis': fabric_analysis,
                'defect_analysis': defect_analysis,
                'quality_scores': quality_assessment['component_scores']
            },
            'defect_breakdown': quality_assessment['defect_summary'],
            'recommendations': quality_assessment['improvement_recommendations'],
            'historical_trends': trends,
            'timestamp': str(np.datetime64('now'))
        }
        
        if design_analysis:
            report['design_evaluation'] = design_analysis
        
        return report