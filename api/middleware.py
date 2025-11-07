# api/middleware.py
from fastapi import Request
import time
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RateLimitMiddleware:
    def __init__(self):
        self.request_counts: Dict[str, Dict[str, Any]] = {}
    
    async def __call__(self, request: Request, call_next):
        client_ip = request.client.host
        current_time = time.time()
        
        if self._is_rate_limited(client_ip, current_time):
            from fastapi import HTTPException
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again later.")
        
        start_time = time.time()
        
        response = await call_next(request)
        
        process_time = time.time() - start_time
        
        logger.info(f"{request.method} {request.url.path} - {response.status_code} - {process_time:.2f}s")
        
        self._update_request_count(client_ip, current_time)
        
        response.headers["X-Process-Time"] = str(process_time)
        
        return response
    
    def _is_rate_limited(self, client_ip: str, current_time: float) -> bool:
        if client_ip not in self.request_counts:
            return False
        
        client_data = self.request_counts[client_ip]
        window_start = current_time - 60
        
        client_data['timestamps'] = [ts for ts in client_data['timestamps'] if ts > window_start]
        
        return len(client_data['timestamps']) >= 100
    
    def _update_request_count(self, client_ip: str, current_time: float):
        if client_ip not in self.request_counts:
            self.request_counts[client_ip] = {'timestamps': []}
        
        self.request_counts[client_ip]['timestamps'].append(current_time)
        
        window_start = current_time - 300
        self.request_counts[client_ip]['timestamps'] = [
            ts for ts in self.request_counts[client_ip]['timestamps'] 
            if ts > window_start
        ]