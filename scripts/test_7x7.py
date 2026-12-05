#!/usr/bin/env python3
"""额外7×7尺寸迁移测试；复用冻结6×6训练产物，无训练入口。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from test_7x7.cli import main
if __name__=='__main__':main()
