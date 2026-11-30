#!/usr/bin/env python3
"""v3汇总目录的既有预测CPU审计；不运行神经模型。"""
import runpy
import sys
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path.insert(0,str(ROOT/'src'))
if __name__=='__main__':
    from gridpath.multitask_study_v3 import public_view
    with public_view():
        runpy.run_path(str(ROOT/'scripts/analysis/analyze_multitask_study.py'),run_name='__main__')
