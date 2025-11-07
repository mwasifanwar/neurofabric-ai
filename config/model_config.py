# config/model_config.py
from typing import Dict, Any, List

class ModelConfig:
    DEFECT_DETECTION_MODELS = {
        "resnet50": {
            "name": "resnet50",
            "input_size": (224, 224),
            "num_classes": 6,
            "pretrained": True
        },
        "efficientnet": {
            "name": "efficientnet_b0",
            "input_size": (224, 224),
            "num_classes": 6,
            "pretrained": True
        }
    }
    
    GAN_MODELS = {
        "design_generator": {
            "latent_dim": 100,
            "feature_maps": 64,
            "output_channels": 3
        },
        "style_encoder": {
            "style_dim": 50,
            "input_channels": 3
        }
    }
    
    TRAINING_PARAMS = {
        "defect_detector": {
            "batch_size": 32,
            "learning_rate": 0.001,
            "epochs": 100,
            "optimizer": "adam",
            "scheduler": "cosine"
        },
        "gan_training": {
            "batch_size": 16,
            "generator_lr": 0.0002,
            "discriminator_lr": 0.0002,
            "epochs": 500,
            "latent_dim": 100
        }
    }
    
    ANALYSIS_PARAMS = {
        "fabric_analysis": {
            "color_clusters": 5,
            "texture_window_size": 32,
            "pattern_classification_threshold": 0.7
        },
        "defect_detection": {
            "confidence_threshold": 0.7,
            "min_defect_area": 50,
            "max_defect_area": 5000
        },
        "quality_assessment": {
            "weights": {
                "color_quality": 0.25,
                "pattern_quality": 0.30,
                "structural_quality": 0.25,
                "defect_quality": 0.20
            }
        }
    }
    
    @classmethod
    def get_defect_model_config(cls, model_name: str) -> Dict[str, Any]:
        return cls.DEFECT_DETECTION_MODELS.get(model_name, {})
    
    @classmethod
    def get_gan_model_config(cls, model_type: str) -> Dict[str, Any]:
        return cls.GAN_MODELS.get(model_type, {})
    
    @classmethod
    def get_training_params(cls, model_type: str) -> Dict[str, Any]:
        return cls.TRAINING_PARAMS.get(model_type, {})
    
    @classmethod
    def get_analysis_params(cls, analysis_type: str) -> Dict[str, Any]:
        return cls.ANALYSIS_PARAMS.get(analysis_type, {})