# core/defect_detector.py
import torch
import torch.nn as nn
import torchvision.models as models
import cv2
import numpy as np
from typing import Dict, List, Tuple
from sklearn.ensemble import IsolationForest
import torchvision.transforms as transforms

class DefectDetector:
    def __init__(self, model_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._build_model()
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.defect_types = ['hole', 'stain', 'tear', 'color_bleed', 'weaving_defect', 'no_defect']
    
    def _build_model(self) -> nn.Module:
        model = models.resnet50(pretrained=True)
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, len(self.defect_types))
        )
        return model
    
    def detect_defects(self, image: np.ndarray) -> Dict[str, Any]:
        results = {}
        
        deep_analysis = self._deep_learning_analysis(image)
        traditional_analysis = self._traditional_analysis(image)
        anomaly_analysis = self._anomaly_detection(image)
        
        results['defect_present'] = deep_analysis['defect_probability'] > 0.7 or anomaly_analysis['is_anomaly']
        results['defect_type'] = deep_analysis['predicted_defect']
        results['confidence'] = deep_analysis['defect_probability']
        results['defect_location'] = self._locate_defects(image)
        results['severity_score'] = self._compute_severity(image, deep_analysis, traditional_analysis)
        results['anomaly_score'] = anomaly_analysis['anomaly_score']
        
        return results
    
    def _deep_learning_analysis(self, image: np.ndarray) -> Dict[str, Any]:
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        defect_prob = 1 - probabilities[0][self.defect_types.index('no_defect')].item()
        
        return {
            'predicted_defect': self.defect_types[predicted.item()],
            'defect_probability': defect_prob,
            'all_probabilities': {self.defect_types[i]: prob.item() for i, prob in enumerate(probabilities[0])}
        }
    
    def _traditional_analysis(self, image: np.ndarray) -> Dict[str, Any]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        analysis = {}
        
        analysis['blob_analysis'] = self._detect_blobs(gray)
        analysis['edge_anomalies'] = self._detect_edge_anomalies(gray)
        analysis['texture_inconsistencies'] = self._detect_texture_inconsistencies(gray)
        analysis['color_anomalies'] = self._detect_color_anomalies(image)
        
        return analysis
    
    def _detect_blobs(self, gray: np.ndarray) -> Dict[str, Any]:
        params = cv2.SimpleBlobDetector_Params()
        params.filterByArea = True
        params.minArea = 10
        params.maxArea = 5000
        params.filterByCircularity = False
        params.filterByConvexity = False
        params.filterByInertia = False
        
        detector = cv2.SimpleBlobDetector_create(params)
        keypoints = detector.detect(gray)
        
        return {
            'blob_count': len(keypoints),
            'blob_areas': [kp.size for kp in keypoints],
            'has_large_blobs': any(kp.size > 50 for kp in keypoints)
        }
    
    def _detect_edge_anomalies(self, gray: np.ndarray) -> Dict[str, Any]:
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {'anomaly_score': 0.0, 'irregular_contours': 0}
        
        regularity_scores = []
        for contour in contours:
            if len(contour) > 5:
                ellipse = cv2.fitEllipse(contour)
                center, axes, angle = ellipse
                aspect_ratio = max(axes) / min(axes) if min(axes) > 0 else 1
                regularity_scores.append(1.0 / aspect_ratio if aspect_ratio > 0 else 0)
        
        anomaly_score = 1 - (np.mean(regularity_scores) if regularity_scores else 1.0)
        
        return {
            'anomaly_score': anomaly_score,
            'irregular_contours': sum(1 for score in regularity_scores if score < 0.7)
        }
    
    def _detect_texture_inconsistencies(self, gray: np.ndarray) -> Dict[str, float]:
        window_size = 32
        h, w = gray.shape
        inconsistency_scores = []
        
        for i in range(0, h - window_size, window_size // 2):
            for j in range(0, w - window_size, window_size // 2):
                window = gray[i:i+window_size, j:j+window_size]
                if window.size > 0:
                    glcm = self._compute_glcm(window)
                    energy = self._glcm_energy(glcm)
                    inconsistency_scores.append(energy)
        
        if len(inconsistency_scores) < 2:
            return {'texture_variance': 0.0}
        
        return {'texture_variance': np.var(inconsistency_scores)}
    
    def _compute_glcm(self, image: np.ndarray) -> np.ndarray:
        glcm = np.zeros((256, 256), dtype=np.float32)
        h, w = image.shape
        
        for i in range(h - 1):
            for j in range(w - 1):
                pixel1 = image[i, j]
                pixel2 = image[i, j + 1]
                glcm[pixel1, pixel2] += 1
        
        if np.sum(glcm) > 0:
            glcm /= np.sum(glcm)
        return glcm
    
    def _glcm_energy(self, glcm: np.ndarray) -> float:
        return np.sum(glcm ** 2)
    
    def _detect_color_anomalies(self, image: np.ndarray) -> Dict[str, Any]:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        
        mean_color = np.mean(lab, axis=(0, 1))
        std_color = np.std(lab, axis=(0, 1))
        
        anomalies = np.any(np.abs(lab - mean_color) > 2 * std_color, axis=2)
        anomaly_ratio = np.sum(anomalies) / anomalies.size
        
        return {
            'color_anomaly_ratio': anomaly_ratio,
            'color_consistency': 1 - anomaly_ratio
        }
    
    def _anomaly_detection(self, image: np.ndarray) -> Dict[str, Any]:
        features = self._extract_anomaly_features(image)
        
        if not hasattr(self, 'anomaly_detector'):
            self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
            self.anomaly_detector.fit([features])
        
        anomaly_score = self.anomaly_detector.decision_function([features])[0]
        is_anomaly = self.anomaly_detector.predict([features])[0] == -1
        
        return {
            'anomaly_score': float(anomaly_score),
            'is_anomaly': bool(is_anomaly)
        }
    
    def _extract_anomaly_features(self, image: np.ndarray) -> List[float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        features = []
        
        features.append(np.mean(gray))
        features.append(np.std(gray))
        features.append(np.var(gray))
        
        edges = cv2.Canny(gray, 50, 150)
        features.append(np.sum(edges > 0) / edges.size)
        
        glcm = self._compute_glcm(gray)
        features.append(self._glcm_contrast(glcm))
        features.append(self._glcm_energy(glcm))
        
        return features
    
    def _glcm_contrast(self, glcm: np.ndarray) -> float:
        contrast = 0.0
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                contrast += glcm[i, j] * (i - j) ** 2
        return contrast
    
    def _locate_defects(self, image: np.ndarray) -> List[Dict[str, Any]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        locations = []
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 11, 2)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 50 < area < 5000:
                x, y, w, h = cv2.boundingRect(contour)
                locations.append({
                    'bbox': [x, y, w, h],
                    'area': area,
                    'center': [x + w//2, y + h//2]
                })
        
        return locations
    
    def _compute_severity(self, image: np.ndarray, deep_analysis: Dict, 
                         traditional_analysis: Dict) -> float:
        severity = 0.0
        
        severity += deep_analysis['defect_probability'] * 0.4
        
        blob_analysis = traditional_analysis['blob_analysis']
        if blob_analysis['has_large_blobs']:
            severity += 0.2
        
        edge_analysis = traditional_analysis['edge_anomalies']
        severity += edge_analysis['anomaly_score'] * 0.2
        
        color_analysis = traditional_analysis['color_anomalies']
        severity += color_analysis['color_anomaly_ratio'] * 0.2
        
        return min(severity, 1.0)