#!/usr/bin/env python3
"""主线命令入口；正式训练和推理由用户启动。"""
import os,sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from improve_repair.iterative_repair.experiment import main
if __name__=='__main__':main()
