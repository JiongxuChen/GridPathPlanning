#!/usr/bin/env python3
"""路径一致性多任务验证；仅显式命令启动GPU工作。"""
import os
import sys
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))

if __name__ == '__main__':
    from gridpath.verify_multitask_pathwise_v3.cli import main
    main()

