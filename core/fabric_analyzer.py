# core/fabric_analyzer.py
import cv2
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Any
from sklearn.cluster import KMeans
from scipy import ndimage
import torchvision.transforms as transforms

class FabricAnalyzer:
    def __init__(self):
        self.pattern_types = ['stripes', 'checks', 'floral', 'geometric', 'plain', 'abstract']
        self.color_clusters = 5
        self.texture_features = {}
        
    def analyze_fabric_pattern(self, image: np.ndarray) -> Dict[str, Any]:
        analysis = {}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        analysis['color_analysis'] = self._analyze_colors(image)
        analysis['texture_analysis'] = self._analyze_texture(gray)
        analysis['pattern_type'] = self._classify_pattern(gray, hsv)
        analysis['structural_features'] = self._extract_structural_features(gray)
        analysis['quality_metrics'] = self._compute_quality_metrics(image)
        
        return analysis
    
    def _analyze_colors(self, image: np.ndarray) -> Dict[str, Any]:
        pixels = image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=self.color_clusters, random_state=42)
        labels = kmeans.fit_predict(pixels)
        
        dominant_colors = kmeans.cluster_centers_.astype(int)
        color_distribution = np.bincount(labels) / len(labels)
        
        return {
            'dominant_colors': dominant_colors.tolist(),
            'color_distribution': color_distribution.tolist(),
            'color_variance': np.var(pixels, axis=0).tolist(),
            'brightness': np.mean(image) / 255.0
        }
    
    def _analyze_texture(self, gray_image: np.ndarray) -> Dict[str, float]:
        glcm = self._compute_glcm(gray_image)
        texture_features = {}
        
        texture_features['contrast'] = self._glcm_contrast(glcm)
        texture_features['homogeneity'] = self._glcm_homogeneity(glcm)
        texture_features['energy'] = self._glcm_energy(glcm)
        texture_features['correlation'] = self._glcm_correlation(glcm)
        
        edges = cv2.Canny(gray_image, 50, 150)
        texture_features['edge_density'] = np.sum(edges > 0) / edges.size
        
        return texture_features
    
    def _compute_glcm(self, image: np.ndarray, distance: int = 1, angle: int = 0) -> np.ndarray:
        glcm = np.zeros((256, 256), dtype=np.float32)
        
        rows, cols = image.shape
        for i in range(rows - distance):
            for j in range(cols - distance):
                if angle == 0:
                    pixel1 = image[i, j]
                    pixel2 = image[i, j + distance]
                elif angle == 90:
                    pixel1 = image[i, j]
                    pixel2 = image[i + distance, j]
                
                glcm[pixel1, pixel2] += 1
        
        glcm /= np.sum(glcm)
        return glcm
    
    def _glcm_contrast(self, glcm: np.ndarray) -> float:
        contrast = 0.0
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                contrast += glcm[i, j] * (i - j) ** 2
        return contrast
    
    def _glcm_homogeneity(self, glcm: np.ndarray) -> float:
        homogeneity = 0.0
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                homogeneity += glcm[i, j] / (1 + (i - j) ** 2)
        return homogeneity
    
    def _glcm_energy(self, glcm: np.ndarray) -> float:
        return np.sum(glcm ** 2)
    
    def _glcm_correlation(self, glcm: np.ndarray) -> float:
        mean_i = np.sum([i * np.sum(glcm[i, :]) for i in range(glcm.shape[0])])
        mean_j = np.sum([j * np.sum(glcm[:, j]) for j in range(glcm.shape[1])])
        
        std_i = np.sqrt(np.sum([(i - mean_i) ** 2 * np.sum(glcm[i, :]) for i in range(glcm.shape[0])]))
        std_j = np.sqrt(np.sum([(j - mean_j) ** 2 * np.sum(glcm[:, j]) for j in range(glcm.shape[1])]))
        
        correlation = 0.0
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                correlation += glcm[i, j] * (i - mean_i) * (j - mean_j)
        
        return correlation / (std_i * std_j) if std_i * std_j > 0 else 0.0
    
    def _classify_pattern(self, gray: np.ndarray, hsv: np.ndarray) -> str:
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude_spectrum = np.log(np.abs(fft_shift) + 1)
        
        center_y, center_x = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
        roi = magnitude_spectrum[center_y-50:center_y+50, center_x-50:center_x+50]
        
        peak_count = np.sum(roi > np.mean(roi) + 2 * np.std(roi))
        
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        if peak_count > 20 and edge_density > 0.1:
            return 'checks'
        elif peak_count > 10 and edge_density > 0.05:
            return 'stripes'
        elif edge_density > 0.15:
            return 'floral'
        elif edge_density > 0.08:
            return 'geometric'
        elif edge_density > 0.02:
            return 'abstract'
        else:
            return 'plain'
    
    def _extract_structural_features(self, gray: np.ndarray) -> Dict[str, float]:
        features = {}
        
        features['uniformity'] = np.std(gray) / np.mean(gray) if np.mean(gray) > 0 else 0
        features['smoothness'] = 1 - (np.std(cv2.Sobel(gray, cv2.CV_64F, 1, 1)) / 255)
        
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        features['pattern_density'] = np.sum(binary == 0) / binary.size
        
        return features
    
    def _compute_quality_metrics(self, image: np.ndarray) -> Dict[str, float]:
        metrics = {}
        
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        metrics['color_consistency'] = 1 - (np.std(lab) / np.mean(lab) if np.mean(lab) > 0 else 0)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        metrics['sharpness'] = np.var(cv2.Laplacian(gray, cv2.CV_64F))
        
        metrics['noise_level'] = np.std(cv2.medianBlur(gray, 3) - gray)
        
        return metrics