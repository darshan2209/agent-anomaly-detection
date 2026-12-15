import random, json
random.seed(42)
tools=["read_doc","search","summarize","send_email","write_db","delete_record","export_data","call_external_api"]
rows=[]
for i in range(2000):
    anomalous=1 if random.random()<0.08 else 0
    if anomalous:
        rows.append({"tool":random.choice(tools[4:]),"hour":random.choice([1,2,3,23,0]),"data_mb":round(random.uniform(20,200),2),"delegation_depth":random.randint(3,6),"scope_widening":1,"label":1})
    else:
        rows.append({"tool":random.choice(tools[:4]),"hour":random.randint(8,18),"data_mb":round(random.uniform(0.01,5),2),"delegation_depth":random.randint(1,2),"scope_widening":0,"label":0})
def score(r):
    s=0
    if r["tool"] in tools[4:]: s+=3
    if r["hour"]<6 or r["hour"]>20: s+=2
    if r["data_mb"]>10: s+=2
    if r["delegation_depth"]>2: s+=2
    if r["scope_widening"]: s+=3
    return s
tp=sum(1 for r in rows if score(r)>=5 and r["label"])
fp=sum(1 for r in rows if score(r)>=5 and not r["label"])
tn=sum(1 for r in rows if score(r)<5 and not r["label"])
fn=sum(1 for r in rows if score(r)<5 and r["label"])
prec=tp/(tp+fp) if tp+fp else 0
rec=tp/(tp+fn) if tp+fn else 0
print(json.dumps({"n":len(rows),"tp":tp,"fp":fp,"tn":tn,"fn":fn,"precision":round(prec,4),"recall":round(rec,4)},indent=2))
