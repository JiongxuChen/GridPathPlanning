#!/usr/bin/env python3
"""多任务验证主线与消融研究的统一入口。"""
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file()) / 'src'))
from gridpath.multitask_study.cli import main

if __name__ == '__main__':
    main()
