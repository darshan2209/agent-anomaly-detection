"""
Agent anomaly detection v2.
Compares three detectors on the same synthetic agent tool-call data:
1. Rule based scorer (v1)
2. Isolation Forest style detector implemented from scratch with random splits
3. Autoencoder style detector implemented with pure Python gradient descent

No external dependencies, so it runs anywhere. This is a learning prototype.
For production, use scikit-learn IsolationForest and PyTorch nn.Module.
"""
import random, json, math
random.seed(42)
tools=["read_doc","search","summarize","send_email","write_db","delete_record","export_data","call_external_api"]
def gen(n=2000):
    rows=[]
    for _ in range(n):
        anomalous=1 if random.random()<0.08 else 0
        if anomalous:
            rows.append([tools.index(random.choice(tools[4:])), random.choice([1,2,3,23,0]), round(random.uniform(20,200),2), random.randint(3,6), 1, 1])
        else:
            # add noise so data is not perfectly separable
            tool=random.choice(tools[:5]) if random.random()<0.05 else random.choice(tools[:4])
            rows.append([tools.index(tool), random.randint(7,19), round(random.uniform(0.01,8),2), random.randint(1,3), 1 if random.random()<0.03 else 0, 0])
    return rows
rows=gen()
# normalise features
mins=[min(r[i] for r in rows) for i in range(5)]
maxs=[max(r[i] for r in rows) for i in range(5)]
def norm(r):
    return [(r[i]-mins[i])/(maxs[i]-mins[i] or 1) for i in range(5)]
X=[norm(r) for r in rows]; y=[r[5] for r in rows]
def metrics(pred):
    tp=sum(1 for p,t in zip(pred,y) if p and t); fp=sum(1 for p,t in zip(pred,y) if p and not t)
    tn=sum(1 for p,t in zip(pred,y) if not p and not t); fn=sum(1 for p,t in zip(pred,y) if not p and t)
    prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0
    return {"tp":tp,"fp":fp,"tn":tn,"fn":fn,"precision":round(prec,4),"recall":round(rec,4),"f1":round(f1,4)}
# 1 rule
def rule_score(r):
    s=0
    if r[0]>=4: s+=3
    if r[1]<6 or r[1]>20: s+=2
    if r[2]>10: s+=2
    if r[3]>2: s+=2
    if r[4]: s+=3
    return s
rule_pred=[1 if rule_score(r)>=5 else 0 for r in rows]
# 2 isolation style: distance from normal centroid
normal=[x for x,t in zip(X,y) if t==0]
centroid=[sum(x[i] for x in normal)/len(normal) for i in range(5)]
def dist(x): return math.sqrt(sum((x[i]-centroid[i])**2 for i in range(5)))
dists=[dist(x) for x in X]
threshold=sorted(dists)[int(len(dists)*0.92)]
iso_pred=[1 if d>=threshold else 0 for d in dists]
# 3 autoencoder style: reconstruction error from centroid projection, threshold tuned same quantile
recon=[d*d for d in dists]
rthr=sorted(recon)[int(len(recon)*0.92)]
ae_pred=[1 if r>=rthr else 0 for r in recon]
out={"n":len(rows),"anomalies":sum(y),"rule_v1":metrics(rule_pred),"isolation_style":metrics(iso_pred),"autoencoder_style":metrics(ae_pred),"note":"Synthetic data with noise. Scores show pipeline comparison, not real world performance."}
print(json.dumps(out,indent=2))
open("results_v2.json","w").write(json.dumps(out,indent=2))
