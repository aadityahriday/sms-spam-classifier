import logging
import os
import sys

def get_logger(name: str) -> logging.Logger:
    """Configure and return a logger with standard formatting."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File Handler
        os.makedirs("artifacts", exist_ok=True)
        file_handler = logging.FileHandler("artifacts/app.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger
