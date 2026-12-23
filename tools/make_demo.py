"""Regenerate the synthetic sample files, only if missing. Run from kit root."""
import math,json,pathlib
from check import canon
def write(path,content):
    path=pathlib.Path(path)
    if path.exists(): raise FileExistsError(path)
    path.write_text(content,encoding='utf8')
names=canon()
tree={'arms':{'left':names[:7],'right':names[7:14]},'hands':{'left':names[14:20],'right':names[20:]}}
cfg={'mapping_id':'synthetic-v1','logical_channels':tree,'relative_arm_names':names[:14],
     'views':['head','wrist'],'hz':30,'horizon':30,'max_skew_us':16667,'max_age_us':50000,'tick_tolerance_us':1000}
write('configs/pilot.json',json.dumps(cfg,indent=2)+'\n')
eps=[]
for j,split in enumerate(['train','val','test']):
    e=dict(episode=f'demo-{j}',group=f'layout-{j}',session=f'session-{j}',mapping=cfg['mapping_id'],
      calibration='synthetic',split=split,prompt='Synthetic offline transfer',channels=tree,
      units=['rad']*14+['normalized']*12,frames=[])
    def data(i):
        return [round(.08*math.sin(i/20+k+j),5) for k in range(14)]+[round((i+k)/55,5) for k in range(12)]
    for i in range(40):
        t=1000000+round(i*1e6/30)
        e['frames'].append(dict(t_us=t,state=data(max(0,i-1)),accepted=data(i),bc_ok=True,
            times_us={'head':[t-11000,t-2000],'wrist':[t-9000,t-1000],'state':[t-5000,t-2000]}))
    eps.append(e)
write('examples/episodes.jsonl',''.join(json.dumps(e)+'\n' for e in eps))
trials=[]
for i in range(40):
    for p in ['baseline','candidate']:
        trials.append(dict(scenario=f'synthetic-{i}',group=f'group-{i//2}',stratum=['familiar','novel'][i%2],
                policy=p,goal=(i%5<3 if p=='baseline' else i%7<5),
                intervention=(i==10 and p=='candidate'),timeout=i==13))
write('examples/trials.jsonl',''.join(json.dumps(t)+'\n' for t in trials))
