import sys,json,wave,numpy as np
from kokoro import KModel,KPipeline
m=KModel(repo_id='hexgrad/Kokoro-82M',config='models/kokoro/config.json',model='models/kokoro/kokoro-v1_0.pth').eval()
p=KPipeline(lang_code='a',repo_id='hexgrad/Kokoro-82M',model=m)
import torch
v=torch.load('models/kokoro/voices/af_heart.pt',weights_only=True); print('voice',v.shape,'params',sum(x.numel() for x in m.parameters()))
for r in p('The capital of Australia is Canberra.',voice='models/kokoro/voices/af_heart.pt'):
    a=r.audio.numpy(); print(r.phonemes,r.pred_dur.tolist(),len(r.phonemes),len(a),len(a)/24000, sum(r.pred_dur.tolist()))
    w=wave.open(sys.argv[1]+'/../canberra.wav','wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes((np.clip(a,-1,1)*32767).astype('<i2').tobytes());w.close()
    json.dump(dict(ph=r.phonemes,dur=r.pred_dur.tolist(),n=len(a)),open(sys.argv[1]+'/web_tts.json','w'))
