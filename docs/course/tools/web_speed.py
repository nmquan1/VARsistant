import sys,json,time,subprocess,urllib.request,statistics as st,re
from varsistant.llama_server import command,is_ready,free_port,MODEL
from pathlib import Path
S=sys.argv[1]; port=free_port(); log=open(S+'/web_srv.log','w')
p=subprocess.Popen(command(model=MODEL,port=port,extra=['-v']),stdout=log,stderr=subprocess.STDOUT)
def post(path,b):
    r=urllib.request.Request(f'http://127.0.0.1:{port}'+path,json.dumps(b).encode(),{'Content-Type':'application/json'});return json.load(urllib.request.urlopen(r))
out={}
try:
    while not is_ready(port): time.sleep(.3)
    words=('The assistant listens to the question and then it writes a short answer for the user. '*200)
    ids=post('/tokenize',{'content':words})['tokens']
    run=lambda n,c,k=32:post('/completion',{'prompt':ids[:n],'n_predict':k,'temperature':0,'cache_prompt':c,'ignore_eos':True})['timings']
    run(64,False)
    out['len']=[]
    for n in (16,64,256,1024,2048,3500):
        R=[run(n,False) for _ in range(5)]
        out['len'].append((n,round(st.median(r['prompt_ms'] for r in R),1),round(st.median(r['predicted_per_second'] for r in R),1)))
    a=[];b=[]
    for _ in range(5):
        run(1024,False,1); b.append(run(1044,True,1)); a.append(run(1044,False,1))
    out['cache']=dict(cold=round(st.median(x['prompt_ms'] for x in a),1),warm=round(st.median(x['prompt_ms'] for x in b),1),warm_n=b[0]['prompt_n'],cold_n=a[0]['prompt_n'])
    sysm='You are a voice assistant. Answer in one or two short spoken sentences.'
    t=post('/apply-template',{'messages':[{'role':'system','content':sysm},{'role':'user','content':'What is the capital of Australia?'}]})['prompt']; out['tmpl']=t
    out['ptok']=[x['piece'] for x in post('/tokenize',{'content':t,'with_pieces':True,'parse_special':True})['tokens']]
    r=post('/completion',{'prompt':t,'n_predict':12,'n_probs':5,'temperature':0})
    import math
    out['steps']=[(c['token'],[(q['token'],round(math.exp(q['logprob']),4)) for q in c['top_logprobs']]) for c in r['completion_probabilities']]
finally: p.terminate();p.wait()
import torch
g={}
x=torch.rand(1<<28,device='cuda'); y=torch.empty_like(x)
for _ in range(3): y.copy_(x)
torch.cuda.synchronize(); t=time.perf_counter()
for _ in range(20): y.copy_(x)
torch.cuda.synchronize(); g['gpu_copy_GBps_read_plus_write']=round(20*2*x.numel()*4/(time.perf_counter()-t)/1e9,1)
del x,y
for dev in('cuda','cpu'):
    A=torch.rand(4096,4096,device=dev);B=torch.rand(4096,4096,device=dev); n=20 if dev=='cuda' else 4
    for _ in range(2):A@B
    if dev=='cuda':torch.cuda.synchronize()
    t=time.perf_counter()
    for _ in range(n):C=A@B
    if dev=='cuda':torch.cuda.synchronize()
    g['matmul4096_ms_'+dev]=round((time.perf_counter()-t)/n*1000,1)
out['gpu']=g
json.dump(out,open(S+'/web_speed.json','w',encoding='utf-8'),ensure_ascii=False); print(json.dumps(out,ensure_ascii=False,indent=0))
