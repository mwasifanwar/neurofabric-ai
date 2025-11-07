# utils/image_processor.py
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any
from skimage import filters, feature, morphology
import torch
from torchvision import transforms

class ImageProcessor:
    def __init__(self):
        self.preprocessing_transforms = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_fabric_image(self, image: np.ndarray, target_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
        processed = image.copy()
        
        processed = cv2.resize(processed, target_size)
        
        processed = cv2.medianBlur(processed, 3)
        
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0).apply(lab[:, :, 0])
        processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return processed
    
    def enhance_texture_visibility(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        gradient_magnitude = (gradient_magnitude / gradient_magnitude.max() * 255).astype(np.uint8)
        
        return gradient_magnitude
    
    def segment_fabric_regions(self, image: np.ndarray) -> Dict[str, Any]:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        
        binary = cv2.adaptiveThreshold(l_channel, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 11, 2)
        
        kernel = np.ones((3, 3), np.uint8)
        cleaned = morphology.remove_small_objects(binary.astype(bool), min_size=50)
        cleaned = morphology.remove_small_holes(cleaned, area_threshold=100)
        cleaned = cleaned.astype(np.uint8) * 255
        
        contours, hierarchy = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:
                x, y, w, h = cv2.boundingRect(contour)
                regions.append({
                    'contour': contour,
                    'bbox': (x, y, w, h),
                    'area': area,
                    'centroid': (x + w//2, y + h//2)
                })
        
        return {
            'binary_mask': cleaned,
            'regions': regions,
            'total_regions': len(regions),
            'coverage_ratio': np.sum(cleaned > 0) / cleaned.size
        }
    
    def extract_color_histograms(self, image: np.ndarray, bins: int = 32) -> Dict[str, np.ndarray]:
        histograms = {}
        
        for i, color_space in enumerate(['BGR', 'HSV', 'LAB']):
            if color_space == 'BGR':
                converted = image
            elif color_space == 'HSV':
                converted = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            else:
                converted = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
            for j, channel in enumerate(['Channel_0', 'Channel_1', 'Channel_2']):
                hist = cv2.calcHist([converted], [j], None, [bins], [0, 256])
                histograms[f'{color_space}_{channel}'] = hist.flatten()
        
        return histograms
    
    def compute_texture_descriptors(self, image: np.ndarray) -> Dict[str, float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        descriptors = {}
        
        glcm = self._compute_glcm(gray)
        descriptors['contrast'] = self._glcm_contrast(glcm)
        descriptors['homogeneity'] = self._glcm_homogeneity(glcm)
        descriptors['energy'] = self._glcm_energy(glcm)
        descriptors['correlation'] = self._glcm_correlation(glcm)
        
        lbp = feature.local_binary_pattern(gray, 8, 1, method='uniform')
        descriptors['lbp_energy'] = np.histogram(lbp, bins=10)[0].var()
        
        gabor_filters = self._create_gabor_filters()
        gabor_responses = []
        for kernel in gabor_filters:
            filtered = cv2.filter2D(gray, cv2.CV_64F, kernel)
            gabor_responses.append(np.mean(filtered**2))
        descriptors['gabor_energy'] = np.mean(gabor_responses)
        
        return descriptors
    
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
        
        if np.sum(glcm) > 0:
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
    
    def _create_gabor_filters(self) -> List[np.ndarray]:
        filters = []
        ksize = 31
        for theta in np.arange(0, np.pi, np.pi / 4):
            for sigma in [3, 5]:
                for lamda in np.pi / 4, np.pi / 2:
                    for gamma in [0.5, 1]:
                        kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lamda, gamma, 0, ktype=cv2.CV_32F)
                        filters.append(kernel)
        return filters
    
    def detect_pattern_repetition(self, image: np.ndarray) -> Dict[str, Any]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude_spectrum = np.log(np.abs(fft_shift) + 1)
        
        center_y, center_x = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
        
        peaks = self._find_spectral_peaks(magnitude_spectrum)
        
        repetition_distance = self._estimate_repetition_distance(peaks, center_x, center_y)
        
        return {
            'peak_count': len(peaks),
            'repetition_distance': repetition_distance,
            'pattern_regularity': min(len(peaks) / 50, 1.0),
            'magnitude_spectrum': magnitude_spectrum
        }
    
    def _find_spectral_peaks(self, magnitude_spectrum: np.ndarray, threshold: float = 2.0) -> List[Tuple[int, int]]:
        mean_val = np.mean(magnitude_spectrum)
        std_val = np.std(magnitude_spectrum)
        threshold_val = mean_val + threshold * std_val
        
        peaks = []
        for i in range(1, magnitude_spectrum.shape[0] - 1):
            for j in range(1, magnitude_spectrum.shape[1] - 1):
                if magnitude_spectrum[i, j] > threshold_val:
                    if (magnitude_spectrum[i, j] >= magnitude_spectrum[i-1:i+2, j-1:j+2]).all():
                        peaks.append((i, j))
        
        return peaks
    
    def _estimate_repetition_distance(self, peaks: List[Tuple[int, int]], center_x: int, center_y: int) -> float:
        if len(peaks) < 2:
            return 0.0
        
        distances = []
        for i, (y1, x1) in enumerate(peaks):
            for y2, x2 in peaks[i+1:]:
                dist = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                if dist > 10:
                    distances.append(dist)
        
        return np.mean(distances) if distances else 0.0