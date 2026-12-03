"""Supervised response-only LoRA training; optional GPU 4-bit QLoRA."""
import argparse,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
def main():
    p=argparse.ArgumentParser();p.add_argument('--qlora',action='store_true');a=p.parse_args()
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer,AutoModelForCausalLM,TrainingArguments,Trainer,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    torch.manual_seed(42);gpu=torch.cuda.is_available();print('GPU:',torch.cuda.get_device_name(0) if gpu else 'CPU')
    if gpu: print('GPU memory GiB:',torch.cuda.get_device_properties(0).total_memory/2**30)
    if a.qlora and not gpu: raise RuntimeError('QLoRA requires compatible GPU')
    tok=AutoTokenizer.from_pretrained(MODEL);tok.pad_token=tok.eos_token
    kwargs={'quantization_config':BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16),'device_map':'auto'} if a.qlora else {}
    base=AutoModelForCausalLM.from_pretrained(MODEL,**kwargs)
    if not a.qlora:base.to('cuda' if gpu else 'cpu')
    rows=[json.loads(x) for x in (ROOT/'dataset/train.jsonl').read_text().splitlines()];tests=json.loads((ROOT/'dataset/test.json').read_text())
    def prompt(q):return [{'role':'system','content':'You are the fictional ByteCare computer shop FAQ assistant.'},{'role':'user','content':q}]
    def encode(row):
        prefix=tok.apply_chat_template(prompt(row['question']),tokenize=False,add_generation_prompt=True)
        full=tok.apply_chat_template(prompt(row['question'])+[{'role':'assistant','content':row['answer']}],tokenize=False)
        ids=tok(full,add_special_tokens=False)['input_ids'];n=len(tok(prefix,add_special_tokens=False)['input_ids']);return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':[-100]*n+ids[n:]}
    def collate(batch):
        size=max(len(b['input_ids']) for b in batch);return {k:torch.tensor([b[k]+[(-100 if k=='labels' else 0 if k=='attention_mask' else tok.pad_token_id)]*(size-len(b[k])) for b in batch]) for k in ('input_ids','attention_mask','labels')}
    def answers(m):
        m.eval();out=[]
        for r in tests:
            s=tok.apply_chat_template(prompt(r['question']),tokenize=False,add_generation_prompt=True);x=tok(s,return_tensors='pt').to(m.device)
            with torch.no_grad():y=m.generate(**x,max_new_tokens=80,do_sample=False,pad_token_id=tok.eos_token_id)
            out.append(tok.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True))
        return out
    before=answers(base)
    if a.qlora:base=prepare_model_for_kbit_training(base)
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'));model.print_trainable_parameters()
    ds=Dataset.from_list(rows).map(encode,remove_columns=['question','answer']);out=ROOT/'results';out.mkdir(exist_ok=True)
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=str(out/'checkpoints'),num_train_epochs=3,per_device_train_batch_size=2,gradient_accumulation_steps=4,learning_rate=2e-4,logging_steps=1,save_strategy='no',report_to='none',seed=42),train_dataset=ds,data_collator=collate)
    trainer.train();model.save_pretrained(out/'adapter');tok.save_pretrained(out/'adapter');after=answers(model)
    def hit(s,r):return all(term.lower() in s.lower() for term in r['required_terms'])
    results=[dict(**r,before=b,after=c,before_keyword_pass=hit(b,r),after_keyword_pass=hit(c,r)) for r,b,c in zip(tests,before,after)]
    (out/'comparison.json').write_text(json.dumps(results,indent=2));(out/'training_log.json').write_text(json.dumps(trainer.state.log_history,indent=2));print('Keyword pass counts:',sum(r['before_keyword_pass'] for r in results),sum(r['after_keyword_pass'] for r in results),'of',len(results))
if __name__=='__main__':main()
