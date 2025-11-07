# core/design_generator.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any
import cv2
from torchvision import transforms

class Generator(nn.Module):
    def __init__(self, latent_dim: int = 100, output_channels: int = 3):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        
        self.main = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(64, output_channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)

class Discriminator(nn.Module):
    def __init__(self, input_channels: int = 3):
        super(Discriminator, self).__init__()
        
        self.main = nn.Sequential(
            nn.Conv2d(input_channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(512, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.main(input)

class DesignGenerator:
    def __init__(self, model_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.generator = Generator().to(self.device)
        self.discriminator = Discriminator().to(self.device)
        
        if model_path:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.generator.load_state_dict(checkpoint['generator'])
            self.discriminator.load_state_dict(checkpoint['discriminator'])
        
        self.generator.eval()
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        self.pattern_styles = ['traditional', 'modern', 'minimalist', 'floral', 'geometric', 'abstract']
        self.color_palettes = {
            'warm': ['#FF6B6B', '#FFA726', '#FFCA28', '#8BC34A'],
            'cool': ['#42A5F5', '#26C6DA', '#66BB6A', '#AB47BC'],
            'neutral': ['#78909C', '#BDBDBD', '#E0E0E0', '#FFFFFF'],
            'vibrant': ['#E91E63', '#9C27B0', '#3F51B5', '#00BCD4']
        }
    
    def generate_design(self, style: str = 'modern', color_palette: str = 'warm', 
                       complexity: float = 0.5) -> Dict[str, Any]:
        latent_vector = self._create_latent_vector(style, color_palette, complexity)
        
        with torch.no_grad():
            generated = self.generator(latent_vector)
            design_image = self._tensor_to_image(generated[0])
        
        analysis = self._analyze_generated_design(design_image)
        
        return {
            'design_image': design_image,
            'style': style,
            'color_palette': color_palette,
            'complexity': complexity,
            'design_analysis': analysis,
            'latent_vector': latent_vector.cpu().numpy()
        }
    
    def _create_latent_vector(self, style: str, color_palette: str, complexity: float) -> torch.Tensor:
        base_noise = torch.randn(1, 100, 1, 1, device=self.device)
        
        style_embedding = self._get_style_embedding(style)
        color_embedding = self._get_color_embedding(color_palette)
        complexity_embedding = torch.tensor([complexity] * 10, device=self.device).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        
        combined_latent = base_noise + style_embedding + color_embedding + complexity_embedding
        
        return combined_latent
    
    def _get_style_embedding(self, style: str) -> torch.Tensor:
        style_weights = {
            'traditional': [0.8, 0.2, 0.1, 0.9, 0.3, 0.1],
            'modern': [0.1, 0.9, 0.8, 0.2, 0.7, 0.3],
            'minimalist': [0.1, 0.8, 0.9, 0.1, 0.2, 0.1],
            'floral': [0.7, 0.3, 0.2, 0.8, 0.1, 0.4],
            'geometric': [0.3, 0.7, 0.6, 0.2, 0.9, 0.5],
            'abstract': [0.2, 0.6, 0.7, 0.3, 0.5, 0.9]
        }
        
        weights = style_weights.get(style, style_weights['modern'])
        embedding = torch.tensor(weights * 16 + [0] * 4, device=self.device).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        
        return embedding
    
    def _get_color_embedding(self, color_palette: str) -> torch.Tensor:
        palette_weights = {
            'warm': [0.9, 0.1, 0.1, 0.8, 0.7, 0.3],
            'cool': [0.1, 0.8, 0.9, 0.2, 0.3, 0.8],
            'neutral': [0.5, 0.5, 0.5, 0.4, 0.4, 0.4],
            'vibrant': [0.8, 0.9, 0.8, 0.7, 0.6, 0.9]
        }
        
        weights = palette_weights.get(color_palette, palette_weights['warm'])
        embedding = torch.tensor(weights * 16 + [0] * 4, device=self.device).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        
        return embedding
    
    def _tensor_to_image(self, tensor: torch.Tensor) -> np.ndarray:
        image = tensor.cpu().numpy().transpose(1, 2, 0)
        image = (image + 1) / 2.0
        image = (image * 255).astype(np.uint8)
        return image
    
    def _analyze_generated_design(self, image: np.ndarray) -> Dict[str, Any]:
        analysis = {}
        
        analysis['color_distribution'] = self._analyze_color_distribution(image)
        analysis['pattern_regularity'] = self._analyze_pattern_regularity(image)
        analysis['texture_complexity'] = self._analyze_texture_complexity(image)
        analysis['aesthetic_score'] = self._compute_aesthetic_score(image)
        
        return analysis
    
    def _analyze_color_distribution(self, image: np.ndarray) -> Dict[str, Any]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        
        return {
            'color_variance': np.var(image),
            'hue_diversity': len(np.where(hue_hist > np.mean(hue_hist))[0]),
            'brightness_balance': np.mean(hsv[:, :, 2]) / 255.0
        }
    
    def _analyze_pattern_regularity(self, image: np.ndarray) -> Dict[str, float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude_spectrum = np.log(np.abs(fft_shift) + 1)
        
        center_y, center_x = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
        center_region = magnitude_spectrum[center_y-20:center_y+20, center_x-20:center_x+20]
        
        peak_count = np.sum(center_region > np.mean(center_region) + np.std(center_region))
        
        return {
            'regularity_score': min(peak_count / 100, 1.0),
            'symmetry_score': self._compute_symmetry_score(gray)
        }
    
    def _compute_symmetry_score(self, gray: np.ndarray) -> float:
        h, w = gray.shape
        vertical_flip = cv2.flip(gray, 1)
        horizontal_flip = cv2.flip(gray, 0)
        
        vertical_similarity = np.corrcoef(gray.flatten(), vertical_flip.flatten())[0, 1]
        horizontal_similarity = np.corrcoef(gray.flatten(), horizontal_flip.flatten())[0, 1]
        
        return (max(vertical_similarity, 0) + max(horizontal_similarity, 0)) / 2
    
    def _analyze_texture_complexity(self, image: np.ndarray) -> Dict[str, float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        glcm = self._compute_glcm(gray)
        contrast = self._glcm_contrast(glcm)
        energy = self._glcm_energy(glcm)
        
        return {
            'edge_complexity': edge_density,
            'texture_contrast': contrast,
            'texture_energy': energy,
            'overall_complexity': (edge_density + contrast / 1000 + energy) / 3
        }
    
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
    
    def _glcm_contrast(self, glcm: np.ndarray) -> float:
        contrast = 0.0
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                contrast += glcm[i, j] * (i - j) ** 2
        return contrast
    
    def _glcm_energy(self, glcm: np.ndarray) -> float:
        return np.sum(glcm ** 2)
    
    def _compute_aesthetic_score(self, image: np.ndarray) -> float:
        color_analysis = self._analyze_color_distribution(image)
        pattern_analysis = self._analyze_pattern_regularity(image)
        texture_analysis = self._analyze_texture_complexity(image)
        
        color_score = color_analysis['brightness_balance'] * 0.3
        pattern_score = pattern_analysis['regularity_score'] * 0.4
        texture_score = texture_analysis['overall_complexity'] * 0.3
        
        aesthetic_score = color_score + pattern_score + texture_score
        
        return min(aesthetic_score, 1.0)
    
    def generate_variations(self, base_design: Dict[str, Any], num_variations: int = 5) -> List[Dict[str, Any]]:
        variations = []
        base_latent = torch.tensor(base_design['latent_vector'], device=self.device)
        
        for i in range(num_variations):
            noise = torch.randn_like(base_latent) * 0.1
            varied_latent = base_latent + noise
            
            with torch.no_grad():
                generated = self.generator(varied_latent)
                design_image = self._tensor_to_image(generated[0])
            
            variation_analysis = self._analyze_generated_design(design_image)
            
            variations.append({
                'design_image': design_image,
                'variation_id': i,
                'similarity_to_base': self._compute_similarity(base_design['design_image'], design_image),
                'design_analysis': variation_analysis
            })
        
        return variations
    
    def _compute_similarity(self, image1: np.ndarray, image2: np.ndarray) -> float:
        gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
        
        gray2_resized = cv2.resize(gray2, (gray1.shape[1], gray1.shape[0]))
        
        similarity = np.corrcoef(gray1.flatten(), gray2_resized.flatten())[0, 1]
        
        return max(similarity, 0)