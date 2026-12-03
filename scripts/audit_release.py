#!/usr/bin/env python3
"""公开仓库检查：文件清单、隐私、文档链接和压缩证据；只读，不联网。"""
import argparse,gzip,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SKIP={'.git','__pycache__','.pytest_cache'}
PRIVATE=re.compile(r'/(?:home|Users|root)/|\b(?:RTX\s*)?A[0-9]{4}\b|工作'+'站|(?:hf_|ghp_|github_pat_)[A-Za-z0-9_]{20,}|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----')
BINARY={'.png','.jpg','.jpeg','.ico','.pdf'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def audit(root=ROOT,inventory=True):
 files=[p for p in root.rglob('*') if not SKIP.intersection(p.relative_to(root).parts) and not any(part.endswith('.egg-info') for part in p.relative_to(root).parts)]
 findings=[];links=0;checked=0;byte_count=0
 for p in files:
  rel=p.relative_to(root)
  if p.is_symlink():
   if not p.exists() or not p.resolve().is_relative_to(root.resolve()):findings.append(str(rel)+': unsafe or broken relative link')
   continue
  if not p.is_file():continue
  checked+=1;byte_count+=p.stat().st_size
  if rel.parts[0] in {'models','checkpoints','logs','third_party'} or p.suffix in {'.pt','.pth','.bin','.safetensors','.pem','.key'}:
   findings.append(str(rel)+': runtime or weight artifact')
  if p.stat().st_size>=50_000_000:findings.append(str(rel)+': file exceeds release limit')
  if p.suffix in BINARY:continue
  text=gzip.open(p,'rt').read() if p.suffix=='.gz' else p.read_text(errors='replace')
  if PRIVATE.search(text):findings.append(str(rel)+': private environment or credential pattern')
  if p.suffix=='.md':
   for label,url in re.findall(r'\[([^\]]*)\]\(([^)]+)\)',text):
    if '://' in url or url.startswith(('mailto:','#')):continue
    links+=1
    if not (p.parent/url.split('#',1)[0]).exists():findings.append(str(rel)+': broken link '+url)
 if inventory:
  spec=json.loads((root/'manifests/public_repository.json').read_text())
  recorded={x['path']:x for x in spec['files']}
  actual={p.relative_to(root).as_posix():p for p in files if p.is_file() and not p.is_symlink() and p.relative_to(root).as_posix()!='manifests/public_repository.json'}
  if set(recorded)!=set(actual):findings.append('release file list differs from manifest')
  for rel in recorded.keys()&actual.keys():
   if recorded[rel]['sha256']!=sha(actual[rel]) or recorded[rel]['bytes']!=actual[rel].stat().st_size:findings.append(rel+': inventory mismatch')
 for item in json.loads((root/'manifests/result_archives.json').read_text())['archives']:
  if sha(root/item['path'])!=item['sha256']:findings.append(item['path']+': archive checksum mismatch')
 if findings:raise ValueError(json.dumps(findings,ensure_ascii=False,indent=2))
 return {'status':'passed','checked_files':checked,'total_bytes':byte_count,'document_links_checked':links,'privacy_findings':0,'broken_document_links':0,'file_inventory_verified':inventory,'gpu_calls':0}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--skip-inventory',action='store_true',help='更新发布清单前只检查内容');a=p.parse_args()
 print(json.dumps(audit(inventory=not a.skip_inventory),ensure_ascii=False,indent=2))
