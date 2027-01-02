import struct,sys
def rd(path):
    f=open(path,'rb'); u=lambda fmt:struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
    assert f.read(4)==b'GGUF'; u('I'); nt=u('Q'); nk=u('Q')
    st=lambda:f.read(u('Q')).decode('utf-8','replace')
    F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def val(t):
        if t==8:return st()
        if t==9:
            e=u('I');n=u('Q');return [val(e) for _ in range(n)]
        return u(F[t])
    kv={}
    for _ in range(nk):
        k=st();kv[k]=val(u('I'))
    ts={}
    for _ in range(nt):
        n=st();d=[u('Q') for _ in range(u('I'))];t=u('I');o=u('Q');ts[n]=(d,t,o)
    al=kv.get('general.alignment',32);base=(f.tell()+al-1)//al*al
    return kv,ts,base
if __name__=='__main__':
    from collections import Counter
    for p in sys.argv[1:]:
        kv,ts,b=rd(p);print('##',p)
        for k,v in kv.items():
            if not isinstance(v,list) and len(str(v))<90 and 'tokenizer' not in k: print(k,v)
        print('tokens',len(kv['tokenizer.ggml.tokens']),Counter(t for _,t,_ in ts.values()))
        import math
        print('params',sum(math.prod(d) for d,_,_ in ts.values()))
        for n in list(ts)[:16]:print(n,ts[n])
