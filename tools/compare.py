"""Analyze matched binary trials with a cluster bootstrap. No robot I/O."""
import json,math,random,sys
from collections import defaultdict

def wilson(k,n):
    z=1.959963984540054
    p=k/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,mid-half),min(1.,mid+half)]

def score(rows,reps=4000):
    by_id={};conditions={};interventions=defaultdict(int)
    for r in rows:
        p,s=r['policy'],r['scenario']
        if p not in ('baseline','candidate') or not s or not r['group'] or not r['stratum']:
            raise ValueError("bad scenario, stratum, group or policy")
        if not all(type(r[x]) is bool for x in ('goal','intervention','timeout')):
            raise ValueError("goal, intervention and timeout must be booleans")
        cond=(r['group'],r['stratum'])
        if conditions.setdefault(s,cond)!=cond or p in by_id.setdefault(s,{}):
            raise ValueError("mismatched or duplicate trial")
        by_id[s][p]=int(r['goal'] and not r['intervention'] and not r['timeout'])
        interventions[p]+=int(r['intervention'])
    if not by_id or any(len(pair)!=2 for pair in by_id.values()):
        raise ValueError("need complete pairs")
    n=len(by_id); out={'pairs':n,'interventions':dict(interventions)}
    for p in ('baseline','candidate'):
        k=sum(d[p] for d in by_id.values())
        out[p]={'successes':k,'rate':k/n,'wilson95_assuming_independent_scenarios':wilson(k,n)}
    clusters=defaultdict(list);strata=defaultdict(list)
    for s,d in by_id.items():
        group,stratum=conditions[s]; diff=d['candidate']-d['baseline']
        clusters[group].append(diff);strata[stratum].append(diff)
    out['paired_difference']=out['candidate']['rate']-out['baseline']['rate']
    out['strata']={k:dict(n=len(v),difference=sum(v)/len(v)) for k,v in strata.items()}
    out['independent_groups']=len(clusters)
    if len(clusters)<20:
        out['warning']='Few groups. Treat intervals as exploratory.'
    if len(clusters)>=2:
        rng=random.Random(22); diffs=[]
        groups=[(sum(v),len(v)) for v in clusters.values()]
        for _ in range(reps):
            sample=rng.choices(groups,k=len(groups))
            diffs.append(sum(x for x,_ in sample)/sum(y for _,y in sample))
        diffs.sort()
        out['paired_cluster_bootstrap95']=[diffs[int(reps*.025)],diffs[int(reps*.975)-1]]
    return out

if __name__=='__main__':
    if len(sys.argv)!=2: sys.exit('usage: compare.py trials.jsonl')
    with open(sys.argv[1],encoding='utf-8') as f:
        print(json.dumps(score(json.loads(x) for x in f if x.strip()),indent=2))
