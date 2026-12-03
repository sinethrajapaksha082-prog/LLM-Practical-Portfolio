"""Adapted from supplied Lab 3 scripts; character-level causal Transformer."""
import argparse,math,json,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
class Model(nn.Module):
    def __init__(self,vocab,block,dim,heads,layers):
        super().__init__(); self.block=block
        self.tok=nn.Embedding(vocab,dim);self.pos=nn.Embedding(block,dim)
        self.stack=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,heads,dim*2,dropout=.1,batch_first=True,activation='gelu',norm_first=True),layers,enable_nested_tensor=False)
        self.out=nn.Linear(dim,vocab)
    def forward(self,x):
        t=x.shape[1]; h=self.tok(x)+self.pos(torch.arange(t,device=x.device));mask=torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1)
        return self.out(self.stack(h,mask=mask))
def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--epochs',type=int,default=15);p.add_argument('--steps',type=int,default=100);a=p.parse_args()
    torch.set_num_threads(2); device='cuda' if torch.cuda.is_available() else 'cpu';torch.manual_seed(42)
    if a.smoke:
        train=['the cat sat on the mat.','the dog ran in the park.','the cat saw the dog.','the dog sat near the cat.']*100
        val=['the dog sat on the mat.','the cat ran in the park.']*30
        epochs,steps=3,30
    else:
        from datasets import load_dataset
        ds=load_dataset('roneneldan/TinyStories',split='train[:1000]').train_test_split(test_size=.1,seed=42)
        train,val=ds['train']['text'],ds['test']['text'];epochs,steps=a.epochs,a.steps
    print('Stories:',len(train),len(val),'examples:',train[:3]);print('Mean characters:',sum(map(len,train))/len(train))
    tr,va='\n'.join(train),'\n'.join(val);chars=sorted(set(tr));stoi={c:i+1 for i,c in enumerate(chars)};itos=['�']+chars
    encode=lambda s:[stoi.get(c,0) for c in s];vocab=len(itos);block=32 if a.smoke else 64;dim=32 if a.smoke else 64
    tensors=[torch.tensor(encode(s)) for s in [tr,va]];out=ROOT/'results'/('smoke' if a.smoke else 'tinystories');out.mkdir(parents=True,exist_ok=True)
    def batch(data,g):
        idx=torch.randint(len(data)-block,(16,),generator=g);x=torch.stack([data[i:i+block] for i in idx]);y=torch.stack([data[i+1:i+block+1] for i in idx]);return x.to(device),y.to(device)
    for layers,heads in [(1,2),(2,4)]:
        torch.manual_seed(42);g=torch.Generator().manual_seed(42);m=Model(vocab,block,dim,heads,layers).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.001);hist=[];start=time.perf_counter()
        for ep in range(epochs):
            m.train();losses=[]
            for _ in range(steps):
                x,y=batch(tensors[0],g);loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(loss.item())
            m.eval();vg=torch.Generator().manual_seed(123)
            with torch.no_grad():
                vals=[]
                for _ in range(10):
                    x,y=batch(tensors[1],vg);vals.append(F.cross_entropy(m(x).flatten(0,1),y.flatten()).item())
            row={'epoch':ep+1,'train_loss':sum(losses)/len(losses),'val_loss':sum(vals)/len(vals)};hist.append(row);print(layers,heads,row,flush=True)
        prompt='the cat' if a.smoke else 'Once upon a time';ids=torch.tensor([encode(prompt)],device=device)
        with torch.no_grad():
            for _ in range(100):
                probs=F.softmax(m(ids[:,-block:])[:,-1,:]/.8,dim=-1);ids=torch.cat([ids,torch.multinomial(probs,1)],dim=1)
        generated=''.join(itos[i] for i in ids[0].tolist());cfg=dict(vocab=vocab,block=block,dim=dim,heads=heads,layers=layers);tag=f'{layers}layers_{heads}heads'
        record=dict(mode='smoke' if a.smoke else 'tinystories',device=device,config=cfg,parameters=sum(p.numel() for p in m.parameters()),history=hist,perplexity=math.exp(hist[-1]['val_loss']),generated=generated,seconds=time.perf_counter()-start)
        (out/f'{tag}.json').write_text(json.dumps(record,indent=2));torch.save({'model_state_dict':m.state_dict(),'config':cfg,'itos':itos},out/f'{tag}.pt');print(generated,flush=True)
        plt.plot([r['epoch'] for r in hist],[r['train_loss'] for r in hist],label='training');plt.plot([r['epoch'] for r in hist],[r['val_loss'] for r in hist],label='validation');plt.xlabel('Epoch');plt.ylabel('Cross entropy');plt.title(f'{record["mode"]}: {tag}');plt.legend();plt.savefig(out/f'{tag}.png',dpi=150,bbox_inches='tight');plt.close()
if __name__=='__main__':main()
