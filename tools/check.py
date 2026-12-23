"""Strict offline check for the *canonical*, fully observed pilot format. No robot I/O."""
import sys, json, math
from collections import Counter

def require(cond,msg):
    if not cond: raise ValueError(msg)

def number(x):
    return type(x) in (int,float) and math.isfinite(x)

def canon():
    return [f"{side}_{part}_{i}" for part,n in (("arm",7),("hand",6))
            for side in ("left","right") for i in range(n)]

def flatten(tree):
    if isinstance(tree,str): return [tree]
    if isinstance(tree,list): return [s for e in tree for s in flatten(e)]
    if isinstance(tree,dict): return [s for e in tree.values() for s in flatten(e)]
    raise ValueError("channel tree must contain lists, objects and name strings only")

def codec(row,anchor,mask,inverse=False):
    require(len(row)==len(anchor)==len(mask)==26,"length mismatch")
    return [x+(a if inverse else -a) if rel else x for x,a,rel in zip(row,anchor,mask)]

def vector(v):
    require(isinstance(v,list) and len(v)==26 and all(number(x) for x in v),"bad vector")
    require(all(0 <= x <= 1 for x in v[14:]),"hand range outside [0,1]")

def validate(cfg,episodes):
    names=flatten(cfg['logical_channels'])
    require(names==canon(),"logical channel order differs")
    mask=[n in cfg['relative_arm_names'] for n in names]
    require(len(cfg['relative_arm_names'])==14 and mask==[True]*14+[False]*12,
            "expected 14 relative arm and 12 absolute hand dimensions")
    views=cfg['views']
    require(len(views)>=2 and len(set(views))==len(views),"bad required views")
    h=cfg['horizon']
    require(type(h)==int and h>0 and cfg['hz']>0,"bad time grid")
    dt=1e6/cfg['hz']
    ids=set(); splits={}; counts=Counter(); windows=0; error=0.
    for e in episodes:
        key=e['episode']
        require(isinstance(key,str) and key and key not in ids,"empty or duplicate episode")
        ids.add(key)
        for field in ('group','mapping','calibration','prompt','session'):
            require(isinstance(e[field],str) and e[field].strip(),f'{key}: missing {field}')
        require(e['split'] in ('train','val','test'),"bad split")
        for field in ('group','session'):
            require(splits.setdefault((field,e[field]),e['split'])==e['split'],
                    f'{key}: {field} leaks across splits')
        require(e['mapping']==cfg['mapping_id'],f'{key}: wrong mapping revision')
        require(e['units']==['rad']*14+['normalized']*12,"bad units")
        require(flatten(e['channels'])==names,"episode order differs")
        frames=e['frames']; require(len(frames)>h,f'{key}: too short')
        prev={}; valid=0
        for i,f in enumerate(frames):
            t=f['t_us']
            require(type(t)==int and t>=0,"invalid timestamp")
            if i:
                require(abs(t-frames[i-1]['t_us']-dt)<=cfg['tick_tolerance_us'] and
                        t>frames[i-1]['t_us'],f'{key}: grid violation at row {i}')
            vector(f['state']); vector(f['accepted'])
            require(type(f['bc_ok'])==bool,"bc_ok must be boolean")
            ts=[]
            for v in views+['state']:
                cap,arr=f['times_us'][v]
                require(type(cap)==type(arr)==int and 0<=cap<=arr<=t,
                        f'{key} {v}: noncausal or invalid at row {i}')
                require(cap>=prev.get(v,-1),f'{key}: {v} timestamp reversal')
                prev[v]=cap
                require(t-cap<=cfg['max_age_us'],f'{key}: {v} stale at {i}')
                if v!='state': ts.append(cap)
            require(max(ts)-min(ts)<=cfg['max_skew_us'],f'{key}: camera skew')
            if not f['bc_ok']: valid=0;continue
            valid+=1
            if valid>h:
                windows+=1
                anchor=frames[i-h]['state']
                for j in range(i-h+1,i+1):
                    target=frames[j]['accepted']
                    y=codec(target,anchor,mask)
                    out=codec(y,anchor,mask,True)
                    error=max(error,max(abs(a-b) for a,b in zip(out,target)))
                    require(y[14:]==target[14:] and error<1e-5,'round-trip failure')
        counts[e['split']]+=1
    require(windows>0,"no complete, valid windows")
    return dict(episodes=dict(counts),windows=windows,codec_max_error=error,
                relative_arms=sum(mask),absolute_hands=26-sum(mask))

def rows(path):
    with open(path,encoding='utf-8') as file:
        for line in file:
            if line.strip(): yield json.loads(line)

if __name__=='__main__':
    if len(sys.argv)!=3: sys.exit("usage: check.py config.json episodes.jsonl")
    try:
        with open(sys.argv[1]) as file: cfg=json.load(file)
        print(json.dumps(validate(cfg,rows(sys.argv[2])),indent=2))
    except (KeyError,ValueError,TypeError,IndexError,OSError) as ex:
        sys.exit(f"FAILED: {ex}")
