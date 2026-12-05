#!/usr/bin/env python3
"""构造／核验唯一数据协议；CPU运行，不下载或加载神经网络。"""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from baseline.data import audit
if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
