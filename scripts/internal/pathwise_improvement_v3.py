#!/usr/bin/env python3
"""pathwise独立方法2×2；正式训练与完整推理由用户显式启动。"""
import os
import sys
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))

if __name__ == '__main__':
    from gridpath.pathwise_study_v3.cli import main
    main()
