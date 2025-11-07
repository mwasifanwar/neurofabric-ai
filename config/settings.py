# config/settings.py
import os
from typing import Dict, Any, List

class Settings:
    def __init__(self):
        self.API_HOST = os.getenv("NEUROFABRIC_HOST", "0.0.0.0")
        self.API_PORT = int(os.getenv("NEUROFABRIC_PORT", "8000"))
        self.DEBUG = os.getenv("NEUROFABRIC_DEBUG", "False").lower() == "true"
        
        self.MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "./model_cache")
        self.DATA_STORAGE_DIR = os.getenv("DATA_STORAGE_DIR", "./data_storage")
        self.UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")
        
        self.MAX_IMAGE_SIZE = int(os.getenv("MAX_IMAGE_SIZE", "10485760"))
        self.SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        self.QUALITY_THRESHOLDS = {
            'excellent': 0.9,
            'good': 0.7,
            'average': 0.5,
            'poor': 0.3
        }
        
        self.DEFECT_SEVERITY_LEVELS = {
            'critical': 0.8,
            'high': 0.6,
            'medium': 0.4,
            'low': 0.2
        }
        
        self.RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "True").lower() == "true"
        self.MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", "100"))
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'API_HOST': self.API_HOST,
            'API_PORT': self.API_PORT,
            'DEBUG': self.DEBUG,
            'MODEL_CACHE_DIR': self.MODEL_CACHE_DIR,
            'DATA_STORAGE_DIR': self.DATA_STORAGE_DIR,
            'UPLOAD_DIR': self.UPLOAD_DIR,
            'MAX_IMAGE_SIZE': self.MAX_IMAGE_SIZE,
            'SUPPORTED_FORMATS': self.SUPPORTED_FORMATS,
            'QUALITY_THRESHOLDS': self.QUALITY_THRESHOLDS,
            'DEFECT_SEVERITY_LEVELS': self.DEFECT_SEVERITY_LEVELS,
            'RATE_LIMIT_ENABLED': self.RATE_LIMIT_ENABLED,
            'MAX_REQUESTS_PER_MINUTE': self.MAX_REQUESTS_PER_MINUTE
        }