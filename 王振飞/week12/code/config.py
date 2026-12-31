"""所有相对目录均以项目为基准，不依赖运行时工作目录。"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')


def index_root():
    path = Path(os.getenv('TCM_INDEX_DIR', 'data/tcm'))
    return path if path.is_absolute() else ROOT / path


def model_roots():
    return [Path(p) for p in os.getenv('PRETRAIN_ROOT', '').split(os.pathsep) if p]
