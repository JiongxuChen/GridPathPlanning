#!/usr/bin/env python3
"""基于baseline v3的验证改进；正式任务仅由用户启动。"""
import os
import sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))
if __name__=='__main__':
    from gridpath.verify_multitask_calibrated.cli import main
    main()
