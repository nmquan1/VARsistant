import json,sys,torch
S=sys.argv[1]
L=json.load(open(S+'/web_llm.json',encoding='utf-8')); V=json.load(open(S+'/web_speed.json',encoding='utf-8')); T=json.load(open(S+'/web_tts.json',encoding='utf-8'))
m=torch.load('models/kokoro/kokoro-v1_0.pth',map_location='cpu',weights_only=True)
def first(d,p=''):
    for k,v in d.items():
        if isinstance(v,dict):
            r=first(v,p+k+'.')
            if r:return r
        elif v.ndim==2 and min(v.shape)>=256 and v.dtype==torch.float32 and 'embed' not in k: return p+k,v
n,w=first(m); w=w.flatten()[1000:1032]; print(n,w.dtype,w)
# The Parakeet steps were recorded once, for an earlier page. They are kept from the current data.js.
old=open(S+'/../data.js',encoding='utf-8').read(); old=json.loads(old[old.index('const D=')+8:].rstrip().rstrip(';'))
r=json.load(open('bench/results/offline.json'))['requests']
L['cat']={k:L['cat'][k] for k in('tok','att')}
D=dict(llm={k:L[k] for k in('cat','lens','temp')},emb=L['emb'],speed=dict(len=V['len'],steps=V['steps'],ptok=V['ptok']),tts=T,w32=[round(float(x),5) for x in w],asr=old['asr'],req=[dict(q=x['question'],r=x['reply'],a=round(x['asr_ms']),f=round(x['llm_first_piece_ms']),l=round(x['llm_ms']),t=round(x['tts_ms']),s=round(x['total_ms'])) for x in r])
open(S+'/../data.js','w',encoding='utf-8').write('// Real values from the project\'s own models and result files.\nconst D='+json.dumps(D,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')+';\n')
