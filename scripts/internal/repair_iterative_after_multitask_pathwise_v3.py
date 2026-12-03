#!/usr/bin/env python3
"""pathwise后的有限轮修复；正式GPU推理由用户启动。"""
import os
import sys
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))
if __name__ == '__main__':
    from gridpath.repair_iterative_after_multitask_pathwise_v3.experiment import main
    main()
