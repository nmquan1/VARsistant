import sys,json,math,time,urllib.request,numpy as np
S=sys.argv[1]; sys.path.insert(0,S)
from web_gguf import rd
from varsistant.llama_server import running
from pathlib import Path
P5='models/qwen2.5-0.5b-instruct-q4_k_m.gguf'
kv,ts,base=rd(P5); mm=np.memmap(P5,dtype=np.uint8,mode='r'); vocab=kv['tokenizer.ggml.tokens']
def deq(n):
    d,t,o=ts[n]; N=math.prod(d); o+=base
    if t==0: return np.frombuffer(mm[o:o+4*N].tobytes(),'<f4').reshape(d[::-1]).copy()
    if t==8:
        b=np.asarray(mm[o:o+N//32*34]).reshape(-1,34); s=b[:,:2].copy().view('<f2').astype('f4'); return (b[:,2:].copy().view(np.int8)*s).reshape(d[::-1]).astype('f4')
    if t==6:
        b=np.asarray(mm[o:o+N//32*22]).reshape(-1,22); s=b[:,:2].copy().view('<f2').astype('f4'); hb=np.unpackbits(b[:,2:6],axis=1,bitorder='little'); q=b[:,6:]
        v=np.concatenate([q&15,q>>4],1)+hb*16; return ((v.astype('f4')-16)*s).reshape(d[::-1])
    if t==12:
        b=np.asarray(mm[o:o+N//256*144]).reshape(-1,144); dd=b[:,:4].copy().view('<f2').astype('f4'); s=b[:,4:16]; q=b[:,16:].reshape(-1,4,32)
        sc=np.concatenate([s[:,:4]&63,(s[:,8:]&15)|((s[:,:4]>>6)<<4)],1).astype('f4'); mn=np.concatenate([s[:,4:8]&63,(s[:,8:]>>4)|((s[:,4:8]>>6)<<4)],1).astype('f4')
        v=np.stack([q&15,q>>4],2).reshape(-1,8,32).astype('f4'); return (v*(sc*dd[:,:1])[...,None]-(mn*dd[:,1:])[...,None]).reshape(d[::-1])
    if t==14:
        b=np.asarray(mm[o:o+N//256*210]).reshape(-1,210); ql=b[:,:128].reshape(-1,2,2,32); qh=b[:,128:192].reshape(-1,2,32); sc=b[:,192:208].copy().view(np.int8).astype('f4'); dd=b[:,208:].copy().view('<f2').astype('f4')
        v=np.stack([(ql[:,:,0]&15)|((qh&3)<<4),(ql[:,:,1]&15)|(((qh>>2)&3)<<4),(ql[:,:,0]>>4)|(((qh>>4)&3)<<4),(ql[:,:,1]>>4)|(((qh>>6)&3)<<4)],2).reshape(-1,16,16).astype('f4')-32
        return (v*(sc*dd)[...,None]).reshape(d[::-1])
    raise Exception(t)
W={n:deq(n) for n in ts}
sm=lambda z:(lambda e:e/e.sum(-1,keepdims=True))(np.exp(z-z.max(-1,keepdims=True)))
rms=lambda x,w:x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)*w
def fwd(ids):
    T=len(ids); x=W['token_embd.weight'][ids]; A=[];L=[]
    f=1e6**(-2*np.arange(32)/64); a=np.arange(T)[:,None]*f; c,s=np.cos(a),np.sin(a)
    rot=lambda z:np.concatenate([z[...,:32]*c-z[...,32:]*s,z[...,32:]*c+z[...,:32]*s],-1)
    mask=np.triu(np.full((T,T),-1e30),1)
    for l in range(24):
        g=lambda n:W[f'blk.{l}.{n}']
        h=rms(x,g('attn_norm.weight'))
        q=rot((h@g('attn_q.weight').T+g('attn_q.bias')).reshape(T,14,64).transpose(1,0,2)); k=rot((h@g('attn_k.weight').T+g('attn_k.bias')).reshape(T,2,64).transpose(1,0,2)); v=(h@g('attn_v.weight').T+g('attn_v.bias')).reshape(T,2,64).transpose(1,0,2)
        p=sm(q@np.repeat(k,7,0).transpose(0,2,1)/8+mask); A.append(p)
        x=x+(p@np.repeat(v,7,0)).transpose(1,0,2).reshape(T,-1)@g('attn_output.weight').T
        h=rms(x,g('ffn_norm.weight')); z=h@g('ffn_gate.weight').T
        x=x+(z/(1+np.exp(-z))*(h@g('ffn_up.weight').T))@g('ffn_down.weight').T
        L.append(rms(x[-1],W['output_norm.weight'])@W['output.weight'].T)
    return np.array(A),np.array(L)
def post(u,p,b):
    r=urllib.request.Request(u.replace('/v1','')+p,json.dumps(b).encode(),{'Content-Type':'application/json'});return json.load(urllib.request.urlopen(r))
out={}
BD={}  # byte decoder for the GPT-2 style vocabulary
with running(Path(P5)) as u:
    tok=lambda t:[(x['id'],x['piece']) for x in post(u,'/tokenize',{'content':t,'with_pieces':True})['tokens']]
    for name,t in dict(cap='The capital of Australia is',cat='The cat sat down because it was tired').items():
        tk=tok(t); A,L=fwd([i for i,_ in tk]); pr=sm(L[-1]); top=np.argsort(-pr)[:12]
        r=post(u,'/completion',{'prompt':t,'n_predict':1,'n_probs':8,'temperature':0,'cache_prompt':False})
        print(name,tk); print(' mine  ',[(vocab[i],round(float(pr[i]),4)) for i in top[:6]])
        cp=r['completion_probabilities'][0]; print(' server',[(x['token'],round(math.exp(x['logprob']),4)) for x in cp['top_logprobs'][:6]])
        out[name]=dict(tok=tk,top=[(vocab[i].replace('Ġ',' '),round(float(L[-1][i]),3),round(float(pr[i]),5)) for i in top],lens=[[(vocab[i].replace('Ġ',' '),round(float(p[i]),3)) for i in np.argsort(-p)[:3]] for p in map(sm,L)])
        T=len(tk); out[name]['att']=[[''.join('%02d'%min(99,round(float(p[i,j])*100)) for i in range(T) for j in range(i+1)) for p in lay] for lay in A]
        out[name]['lse']=float(np.log(np.exp(L[-1]-L[-1].max()).sum())+L[-1].max())
        if name=='cat':
            i=[p for _,p in tk].index(' it'); c=[p for _,p in tk].index(' cat'); b=sorted(((float(A[l,h,i,c]),l,h) for l in range(24) for h in range(14)),reverse=True)[:6]; print('it->cat',b)
    for q in ['unbelievable','Canberra','Hello','hello',' hello','1440','VARsistant','xin chào']: print(q,tok(q))
E=W['token_embd.weight']; idx={v:i for i,v in enumerate(vocab)}
ws=['cat','dog','kitten','car','truck','Paris','London','blue','red','seven','eight']; ids=[idx['Ġ'+w] for w in ws if 'Ġ'+w in idx]; ww=[w for w in ws if 'Ġ'+w in idx]
M=E[ids]; M=M/np.linalg.norm(M,axis=1,keepdims=True); C=M@M.T; out['emb']=dict(w=ww,c=np.round(C,2).tolist(),v=[np.round(E[i][:4],4).tolist() for i in ids])
print(ww);print(np.round(C,2))
w=W['blk.0.attn_q.weight'].ravel(); out['w32']=np.round(w[3200:3232],5).tolist()
json.dump(out,open(S+'/web_llm.json','w',encoding='utf-8'),ensure_ascii=False)
