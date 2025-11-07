# api/routes.py
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import sys
import os
import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.core.fabric_analyzer import FabricAnalyzer
from src.core.defect_detector import DefectDetector
from src.core.design_generator import DesignGenerator
from src.core.quality_controller import QualityController
from src.utils.image_processor import ImageProcessor
from src.utils.visualization import FabricVisualizer

api_router = APIRouter()

class AnalysisRequest(BaseModel):
    image_data: Optional[str] = None
    analysis_type: str = "full"

class DesignGenerationRequest(BaseModel):
    style: str = "modern"
    color_palette: str = "warm"
    complexity: float = 0.5
    num_variations: int = 3

fabric_analyzer = FabricAnalyzer()
defect_detector = DefectDetector()
design_generator = DesignGenerator()
quality_controller = QualityController()
image_processor = ImageProcessor()
visualizer = FabricVisualizer()

@api_router.post("/analyze-fabric")
async def analyze_fabric(image: UploadFile = File(...), analysis_type: str = Form("full")):
    try:
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")
        
        processed_img = image_processor.preprocess_fabric_image(img)
        
        fabric_analysis = fabric_analyzer.analyze_fabric_pattern(processed_img)
        defect_analysis = defect_detector.detect_defects(processed_img)
        
        if analysis_type == "full":
            quality_report = quality_controller.assess_quality(fabric_analysis, defect_analysis)
            
            return {
                "fabric_analysis": fabric_analysis,
                "defect_analysis": defect_analysis,
                "quality_report": quality_report,
                "status": "success"
            }
        else:
            return {
                "fabric_analysis": fabric_analysis,
                "defect_analysis": defect_analysis,
                "status": "success"
            }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/generate-design")
async def generate_design(request: DesignGenerationRequest):
    try:
        base_design = design_generator.generate_design(
            style=request.style,
            color_palette=request.color_palette,
            complexity=request.complexity
        )
        
        variations = design_generator.generate_variations(
            base_design, num_variations=request.num_variations
        )
        
        return {
            "base_design": {
                "image_shape": base_design['design_image'].shape,
                "style": base_design['style'],
                "analysis": base_design['design_analysis']
            },
            "variations": [
                {
                    "variation_id": var['variation_id'],
                    "similarity": var['similarity_to_base'],
                    "analysis": var['design_analysis']
                }
                for var in variations
            ],
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/detect-defects")
async def detect_defects(image: UploadFile = File(...)):
    try:
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")
        
        processed_img = image_processor.preprocess_fabric_image(img)
        defect_analysis = defect_detector.detect_defects(processed_img)
        
        return {
            "defect_analysis": defect_analysis,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/quality-assessment")
async def quality_assessment(image: UploadFile = File(...)):
    try:
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")
        
        processed_img = image_processor.preprocess_fabric_image(img)
        
        fabric_analysis = fabric_analyzer.analyze_fabric_pattern(processed_img)
        defect_analysis = defect_detector.detect_defects(processed_img)
        quality_report = quality_controller.generate_quality_report(fabric_analysis, defect_analysis)
        
        return {
            "quality_report": quality_report,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/quality-trends")
async def get_quality_trends():
    try:
        trends = quality_controller.get_quality_trends()
        
        return {
            "quality_trends": trends,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/system-health")
async def system_health():
    return {
        "status": "healthy",
        "service": "NeuroFabric AI",
        "version": "1.0.0"
    }