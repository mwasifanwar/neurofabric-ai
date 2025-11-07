# utils/visualization.py
import matplotlib.pyplot as plt
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

class FabricVisualizer:
    def __init__(self):
        self.color_palette = plt.cm.Set3
        self.defect_colors = {
            'hole': 'red',
            'stain': 'orange', 
            'tear': 'purple',
            'color_bleed': 'blue',
            'weaving_defect': 'green',
            'no_defect': 'gray'
        }
    
    def plot_fabric_analysis(self, image: np.ndarray, analysis: Dict[str, Any]) -> plt.Figure:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Fabric Analysis Results', fontsize=16, fontweight='bold')
        
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        color_analysis = analysis.get('color_analysis', {})
        dominant_colors = color_analysis.get('dominant_colors', [])
        if dominant_colors:
            color_bars = np.array(dominant_colors).reshape(-1, 3)
            axes[0, 1].imshow([color_bars], aspect='auto')
            axes[0, 1].set_title('Dominant Colors')
            axes[0, 1].axis('off')
        
        texture_analysis = analysis.get('texture_analysis', {})
        texture_features = list(texture_analysis.values())
        feature_names = list(texture_analysis.keys())
        axes[0, 2].bar(feature_names, texture_features)
        axes[0, 2].set_title('Texture Features')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        pattern_type = analysis.get('pattern_type', 'unknown')
        axes[1, 0].text(0.5, 0.5, f'Pattern Type: {pattern_type}', 
                       ha='center', va='center', fontsize=14, transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Pattern Classification')
        axes[1, 0].axis('off')
        
        quality_metrics = analysis.get('quality_metrics', {})
        metric_names = list(quality_metrics.keys())
        metric_values = list(quality_metrics.values())
        axes[1, 1].bar(metric_names, metric_values)
        axes[1, 1].set_title('Quality Metrics')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        structural_features = analysis.get('structural_features', {})
        struct_names = list(structural_features.keys())
        struct_values = list(structural_features.values())
        axes[1, 2].bar(struct_names, struct_values, color='lightgreen')
        axes[1, 2].set_title('Structural Features')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def plot_defect_detection(self, image: np.ndarray, defect_analysis: Dict[str, Any]) -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Defect Detection Results', fontsize=16, fontweight='bold')
        
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        defect_locations = defect_analysis.get('defect_location', [])
        annotated_image = image.copy()
        
        for i, location in enumerate(defect_locations):
            x, y, w, h = location['bbox']
            cv2.rectangle(annotated_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(annotated_image, f'Defect {i+1}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        axes[0, 1].imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title('Defect Locations')
        axes[0, 1].axis('off')
        
        defect_type = defect_analysis.get('defect_type', 'unknown')
        confidence = defect_analysis.get('confidence', 0)
        severity = defect_analysis.get('severity_score', 0)
        
        info_text = f"Defect Type: {defect_type}\nConfidence: {confidence:.3f}\nSeverity: {severity:.3f}"
        axes[1, 0].text(0.5, 0.5, info_text, ha='center', va='center', 
                       fontsize=12, transform=axes[1, 0].transAxes, bbox=dict(boxstyle="round", facecolor="wheat"))
        axes[1, 0].set_title('Defect Information')
        axes[1, 0].axis('off')
        
        probabilities = defect_analysis.get('all_probabilities', {})
        defect_names = list(probabilities.keys())
        defect_probs = list(probabilities.values())
        
        colors = [self.defect_colors.get(name, 'gray') for name in defect_names]
        axes[1, 1].bar(defect_names, defect_probs, color=colors)
        axes[1, 1].set_title('Defect Probability Distribution')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def plot_design_generation(self, original_design: np.ndarray, generated_designs: List[Dict[str, Any]]) -> plt.Figure:
        num_designs = len(generated_designs)
        fig, axes = plt.subplots(2, num_designs + 1, figsize=(15, 8))
        fig.suptitle('Design Generation Results', fontsize=16, fontweight='bold')
        
        axes[0, 0].imshow(cv2.cvtColor(original_design, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original Design')
        axes[0, 0].axis('off')
        
        for i, design in enumerate(generated_designs):
            design_img = design['design_image']
            axes[0, i+1].imshow(cv2.cvtColor(design_img, cv2.COLOR_BGR2RGB))
            axes[0, i+1].set_title(f'Generated {i+1}')
            axes[0, i+1].axis('off')
            
            analysis = design.get('design_analysis', {})
            aesthetic_score = analysis.get('aesthetic_score', 0)
            similarity = design.get('similarity_to_base', 0)
            
            info_text = f"Aesthetic: {aesthetic_score:.3f}\nSimilarity: {similarity:.3f}"
            axes[1, i+1].text(0.5, 0.5, info_text, ha='center', va='center', 
                            fontsize=10, transform=axes[1, i+1].transAxes)
            axes[1, i+1].axis('off')
        
        axes[1, 0].axis('off')
        
        plt.tight_layout()
        return fig
    
    def plot_quality_control(self, quality_report: Dict[str, Any]) -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Quality Control Report', fontsize=16, fontweight='bold')
        
        overall_quality = quality_report['summary']['overall_quality_score']
        quality_grade = quality_report['summary']['quality_grade']
        
        axes[0, 0].pie([overall_quality, 1 - overall_quality], 
                      labels=['Quality', 'Defects'], 
                      colors=['lightgreen', 'lightcoral'],
                      autopct='%1.1f%%')
        axes[0, 0].set_title(f'Overall Quality: {quality_grade}')
        
        component_scores = quality_report['detailed_analysis']['quality_scores']
        components = list(component_scores.keys())
        scores = list(component_scores.values())
        
        axes[0, 1].bar(components, scores, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
        axes[0, 1].set_title('Component Quality Scores')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].set_ylim(0, 1)
        
        defect_summary = quality_report['defect_breakdown']
        defect_categories = ['Defect Count', 'Total Area', 'Critical Defects']
        defect_values = [
            defect_summary.get('defect_count', 0),
            defect_summary.get('total_defect_area', 0) / 1000,
            defect_summary.get('critical_defects', 0)
        ]
        
        axes[1, 0].bar(defect_categories, defect_values, color=['orange', 'red', 'darkred'])
        axes[1, 0].set_title('Defect Summary')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        recommendations = quality_report['recommendations']
        rec_text = '\n'.join([f'• {rec}' for rec in recommendations])
        axes[1, 1].text(0.1, 0.9, 'Recommendations:', fontweight='bold', transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.7, rec_text, transform=axes[1, 1].transAxes, verticalalignment='top')
        axes[1, 1].set_title('Improvement Recommendations')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        return fig
    
    def create_interactive_quality_dashboard(self, quality_history: List[Dict[str, Any]]) -> go.Figure:
        timestamps = [entry['timestamp'] for entry in quality_history]
        quality_scores = [entry['quality_score'] for entry in quality_history]
        pass_fail = ['PASS' if entry['pass_fail'] else 'FAIL' for entry in quality_history]
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Quality Score Trend', 'Pass/Fail Distribution', 
                          'Defect Count Over Time', 'Quality Distribution'),
            specs=[[{"secondary_y": False}, {"type": "pie"}],
                   [{"secondary_y": False}, {"type": "histogram"}]]
        )
        
        fig.add_trace(
            go.Scatter(x=timestamps, y=quality_scores, mode='lines+markers', 
                      name='Quality Score', line=dict(color='blue')),
            row=1, col=1
        )
        
        pass_count = pass_fail.count('PASS')
        fail_count = pass_fail.count('FAIL')
        fig.add_trace(
            go.Pie(labels=['PASS', 'FAIL'], values=[pass_count, fail_count],
                  name='Pass/Fail Ratio'),
            row=1, col=2
        )
        
        defect_counts = [entry['defect_summary'].get('defect_count', 0) for entry in quality_history]
        fig.add_trace(
            go.Scatter(x=timestamps, y=defect_counts, mode='lines', 
                      name='Defect Count', line=dict(color='red')),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Histogram(x=quality_scores, name='Quality Distribution', 
                        nbinsx=20, marker_color='green'),
            row=2, col=2
        )
        
        fig.update_layout(height=800, title_text="Interactive Quality Control Dashboard")
        return fig