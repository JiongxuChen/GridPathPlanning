#!/usr/bin/env python3
"""首步禁向修复入口；正式模型推理由用户显式启动。"""
import os
import sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file()) / 'src'))
if __name__ == '__main__':
    from gridpath.repair_candidaterank_after_relationset_v3.experiment import main
    main()
