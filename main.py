# main.py
import argparse
import sys
import os
import cv2
import numpy as np
import json

from src.core.fabric_analyzer import FabricAnalyzer
from src.core.defect_detector import DefectDetector
from src.core.design_generator import DesignGenerator
from src.core.quality_controller import QualityController
from src.utils.image_processor import ImageProcessor
from src.utils.visualization import FabricVisualizer

def main():
    parser = argparse.ArgumentParser(description="NeuroFabric: AI-Powered Smart Textiles Analysis")
    
    parser.add_argument("--analyze", type=str, help="Analyze fabric image for patterns and defects")
    parser.add_argument("--generate-design", type=str, help="Generate new fabric designs")
    parser.add_argument("--detect-defects", type=str, help="Detect defects in fabric image")
    parser.add_argument("--quality-check", type=str, help="Perform comprehensive quality assessment")
    parser.add_argument("--style", type=str, default="modern", help="Design style for generation")
    parser.add_argument("--color-palette", type=str, default="warm", help="Color palette for generation")
    parser.add_argument("--output", type=str, help="Output directory for results")
    parser.add_argument("--visualize", action="store_true", help="Generate visualizations")
    
    args = parser.parse_args()
    
    image_processor = ImageProcessor()
    visualizer = FabricVisualizer()
    
    if args.analyze:
        try:
            image = cv2.imread(args.analyze)
            if image is None:
                print(f"Error: Could not load image from {args.analyze}")
                return
            
            processed_image = image_processor.preprocess_fabric_image(image)
            
            fabric_analyzer = FabricAnalyzer()
            defect_detector = DefectDetector()
            
            fabric_analysis = fabric_analyzer.analyze_fabric_pattern(processed_image)
            defect_analysis = defect_detector.detect_defects(processed_image)
            
            print("Fabric Analysis Results:")
            print(f"Pattern Type: {fabric_analysis['pattern_type']}")
            print(f"Color Analysis: {len(fabric_analysis['color_analysis']['dominant_colors'])} dominant colors")
            print(f"Defect Detected: {defect_analysis['defect_present']}")
            print(f"Defect Type: {defect_analysis['defect_type']}")
            print(f"Confidence: {defect_analysis['confidence']:.3f}")
            
            if args.visualize:
                fig1 = visualizer.plot_fabric_analysis(processed_image, fabric_analysis)
                fig2 = visualizer.plot_defect_detection(processed_image, defect_analysis)
                
                if args.output:
                    fig1.savefig(f"{args.output}_fabric_analysis.png", dpi=300, bbox_inches='tight')
                    fig2.savefig(f"{args.output}_defect_detection.png", dpi=300, bbox_inches='tight')
                    print(f"Visualizations saved to {args.output}_*.png")
            
            if args.output:
                results = {
                    'fabric_analysis': fabric_analysis,
                    'defect_analysis': defect_analysis
                }
                with open(f"{args.output}_analysis.json", 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"Results saved to {args.output}_analysis.json")
        
        except Exception as e:
            print(f"Error analyzing fabric: {e}")
    
    elif args.generate_design:
        try:
            design_generator = DesignGenerator()
            
            if args.generate_design == "new":
                base_design = design_generator.generate_design(
                    style=args.style,
                    color_palette=args.color_palette,
                    complexity=0.5
                )
                
                variations = design_generator.generate_variations(base_design, num_variations=3)
                
                print("Design Generation Results:")
                print(f"Base Design Style: {base_design['style']}")
                print(f"Aesthetic Score: {base_design['design_analysis']['aesthetic_score']:.3f}")
                print(f"Generated {len(variations)} variations")
                
                if args.visualize and args.output:
                    fig = visualizer.plot_design_generation(
                        base_design['design_image'], variations
                    )
                    fig.savefig(f"{args.output}_design_generation.png", dpi=300, bbox_inches='tight')
                    print(f"Design visualization saved to {args.output}_design_generation.png")
                
                if args.output:
                    for i, variation in enumerate(variations):
                        cv2.imwrite(f"{args.output}_variation_{i}.png", 
                                  cv2.cvtColor(variation['design_image'], cv2.COLOR_RGB2BGR))
                    cv2.imwrite(f"{args.output}_base_design.png", 
                              cv2.cvtColor(base_design['design_image'], cv2.COLOR_RGB2BGR))
                    print(f"Design images saved to {args.output}_*.png")
            
            else:
                print("Design generation from existing patterns not yet implemented")
        
        except Exception as e:
            print(f"Error generating designs: {e}")
    
    elif args.detect_defects:
        try:
            image = cv2.imread(args.detect_defects)
            if image is None:
                print(f"Error: Could not load image from {args.detect_defects}")
                return
            
            processed_image = image_processor.preprocess_fabric_image(image)
            
            defect_detector = DefectDetector()
            defect_analysis = defect_detector.detect_defects(processed_image)
            
            print("Defect Detection Results:")
            print(f"Defect Present: {defect_analysis['defect_present']}")
            print(f"Defect Type: {defect_analysis['defect_type']}")
            print(f"Confidence: {defect_analysis['confidence']:.3f}")
            print(f"Severity: {defect_analysis['severity_score']:.3f}")
            print(f"Defect Locations: {len(defect_analysis['defect_location'])}")
            
            if args.visualize and args.output:
                fig = visualizer.plot_defect_detection(processed_image, defect_analysis)
                fig.savefig(f"{args.output}_defect_analysis.png", dpi=300, bbox_inches='tight')
                print(f"Defect visualization saved to {args.output}_defect_analysis.png")
            
            if args.output:
                with open(f"{args.output}_defects.json", 'w') as f:
                    json.dump(defect_analysis, f, indent=2)
                print(f"Defect results saved to {args.output}_defects.json")
        
        except Exception as e:
            print(f"Error detecting defects: {e}")
    
    elif args.quality_check:
        try:
            image = cv2.imread(args.quality_check)
            if image is None:
                print(f"Error: Could not load image from {args.quality_check}")
                return
            
            processed_image = image_processor.preprocess_fabric_image(image)
            
            fabric_analyzer = FabricAnalyzer()
            defect_detector = DefectDetector()
            quality_controller = QualityController()
            
            fabric_analysis = fabric_analyzer.analyze_fabric_pattern(processed_image)
            defect_analysis = defect_detector.detect_defects(processed_image)
            quality_report = quality_controller.generate_quality_report(fabric_analysis, defect_analysis)
            
            print("Quality Control Report:")
            print(f"Overall Quality Score: {quality_report['summary']['overall_quality_score']:.3f}")
            print(f"Quality Grade: {quality_report['summary']['quality_grade']}")
            print(f"Production Status: {'PASS' if quality_report['summary']['production_status'] == 'PASS' else 'FAIL'}")
            print(f"Defect Summary: {quality_report['defect_breakdown']}")
            
            if args.visualize and args.output:
                fig = visualizer.plot_quality_control(quality_report)
                fig.savefig(f"{args.output}_quality_report.png", dpi=300, bbox_inches='tight')
                print(f"Quality report visualization saved to {args.output}_quality_report.png")
            
            if args.output:
                with open(f"{args.output}_quality_report.json", 'w') as f:
                    json.dump(quality_report, f, indent=2)
                print(f"Quality report saved to {args.output}_quality_report.json")
        
        except Exception as e:
            print(f"Error performing quality check: {e}")
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()