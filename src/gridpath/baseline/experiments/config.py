"""验证架构共用的当前基线配置接口。"""
from ..baseline_v3 import config as current
from ..baseline_v3.data import ROOT,MANIFEST,load
LEDGER=current.LEDGER
pretrained_card=current.pretrained_card

def config_for(method,model,role='verify'):
    return current.config_for('v3',model,role)

def source_files(method):
    return current.source_files('v3')

def completed_model(method,model,role='verify'):
    return current.completed_model('v3',model,role)
