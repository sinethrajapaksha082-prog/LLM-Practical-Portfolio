import json,time,statistics
from pathlib import Path
from rag_pipeline import Retriever,chunks,ROOT
cases=[('When does the library close?','[Library]','6 PM'),('What are the core computing modules?','[Computing]','Programming Fundamentals, Database Systems, Computer Networks and Software Engineering'),('When do applications close?','[Admissions]','30 June'),('How do I pay tuition?','[Finance]','bank transfer'),('Who handles password resets?','[IT help]','IT service desk'),('When does registration open?','[Registration]','1 September'),('What evidence is needed for extension?','[Assessment]','supporting evidence'),('Who provides academic advising?','[Student support]','student services office')]
r=Retriever(chunks([ROOT/'documents/demo_handbook.txt']));details=[]
for mode in ['tfidf','hybrid']:
    for q,section,ref in cases:
        start=time.perf_counter();hits=r.search(q,hybrid=mode=='hybrid');lat=(time.perf_counter()-start)*1000;rank=next((i+1 for i,h in enumerate(hits) if section in h['text']),None);details.append(dict(mode=mode,question=q,reference=ref,source='demo_handbook.txt',section=section,rank=rank,recall_at_5=int(rank is not None),rr=1/rank if rank else 0,latency_ms=lat))
summary={m:{k:statistics.mean(x[k] for x in details if x['mode']==m) for k in ('recall_at_5','rr','latency_ms')} for m in ['tfidf','hybrid']}
(ROOT/'results/evaluation.json').write_text(json.dumps(dict(corpus='fictional demo handbook; not university records',summary=summary,details=details),indent=2));print(json.dumps(summary,indent=2))
