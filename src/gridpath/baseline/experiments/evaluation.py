"""当前基线与验证架构共用的运行模块。"""
import sys
from ..baseline_v3 import evaluation as implementation
sys.modules[__name__]=implementation
