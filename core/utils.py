import os
import logging
from typing import Optional
from pathlib import Path


def setup_logging(log_level: int = logging.INFO, log_file: Optional[str] = None):
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=handlers
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def get_supported_image_formats() -> list:
    return ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp']


def is_image_file(file_path: str) -> bool:
    supported_formats = get_supported_image_formats()
    ext = os.path.splitext(file_path)[1].lower()
    return ext in supported_formats


def get_output_path(input_path: str, suffix: str = '_masked') -> str:
    dir_name = os.path.dirname(input_path)
    file_name, file_ext = os.path.splitext(os.path.basename(input_path))
    new_file_name = f"{file_name}{suffix}{file_ext}"
    return os.path.join(dir_name, new_file_name)


def ensure_dir_exists(dir_path: str):
    Path(dir_path).mkdir(parents=True, exist_ok=True)
