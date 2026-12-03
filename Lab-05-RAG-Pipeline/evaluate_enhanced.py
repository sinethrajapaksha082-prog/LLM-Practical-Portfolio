import json,time,statistics,argparse
from rag_pipeline import ROOT
from enhanced import query,dense_query
# Explicit references written from the fictional demonstration PDFs.
cases=[('When does the library close?','6 PM','demo_academic.pdf',2),('What evidence is needed for coursework extensions?','supporting evidence','demo_academic.pdf',3),('What are the core computing modules?','Database Systems','demo_academic.pdf',4),('When do applications close?','30 June','demo_academic.pdf',1),('Who provides academic advising?','student services office','demo_services.pdf',1),('How can tuition payments be made?','bank transfer','demo_services.pdf',2),('When does registration open?','1 September','demo_services.pdf',3),('Who handles password resets?','IT service desk','demo_services.pdf',4),('What is the swimming pool temperature?',None,None,None),('What is the astronomy telescope diameter?',None,None,None),('Which bus routes serve campus?',None,None,None)]
def evaluate(live=False):
    paths=sorted((ROOT/'documents').glob('*.pdf'));rows=[]
    for mode in ['baseline','hybrid']:
        for q,ref,src,page in cases:
            t=time.perf_counter();out=dense_query(q,paths,mode=='hybrid',True) if live else query(q,paths,mode);ms=(time.perf_counter()-t)*1000
            rank=next((i+1 for i,h in enumerate(out['sources']) if h['source']==src and h['page']==page),None)
            correct=(ref.casefold() in out['answer'].casefold()) if ref else out['answer'].lower().startswith('insufficient evidence')
            rows.append(dict(mode=mode,question=q,reference=ref,source=src,page=page,answer=out['answer'],rank=rank,rr=1/rank if rank else 0,recall5=int(rank is not None),correct=int(correct),ms=ms))
    summary={}
    for mode in ['baseline','hybrid']:
        r=[x for x in rows if x['mode']==mode];a=[x for x in r if x['reference']];u=[x for x in r if not x['reference']];summary[mode]=dict(recall_at_5=statistics.mean(x['recall5'] for x in a),MRR=statistics.mean(x['rr'] for x in a),answer_reference_match=statistics.mean(x['correct'] for x in a),abstention_accuracy=statistics.mean(x['correct'] for x in u),mean_latency_ms=statistics.mean(x['ms'] for x in r))
    out=dict(backend='live dense/LLM' if live else 'local lexical/extractive',summary=summary,cases=rows);(ROOT/'results'/('live_evaluation.json' if live else 'pdf_evaluation.json')).write_text(json.dumps(out,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');evaluate(p.parse_args().live)
