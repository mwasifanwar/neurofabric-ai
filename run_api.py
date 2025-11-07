# run_api.py
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.routes import api_router
from src.api.middleware import RateLimitMiddleware
from config.settings import Settings

def create_app():
    app = FastAPI(
        title="NeuroFabric API",
        description="AI-Powered Smart Textiles Analysis and Design Generation",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    rate_limit_middleware = RateLimitMiddleware()
    app.middleware("http")(rate_limit_middleware)
    
    app.include_router(api_router, prefix="/api/v1")
    
    settings = Settings()
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    app.mount("/uploads", StaticFiles(directory=settings.UPLOAD_DIR), name="uploads")
    
    return app

def main():
    settings = Settings()
    
    app = create_app()
    
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        debug=settings.DEBUG
    )

if __name__ == "__main__":
    main()