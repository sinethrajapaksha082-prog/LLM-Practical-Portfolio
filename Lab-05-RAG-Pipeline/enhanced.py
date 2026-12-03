"""Shared enhanced retrieval and source-grounded extractive baseline; optional Ollama backend."""
import re, math, collections
from rag_pipeline import Retriever, chunks, tokens, answer
STOP=set('the a an of is are do does can to for what when where who how which i my in and on at be it from tell me about please'.split())
def terms(s):return set(tokens(s))-STOP

def rerank(q,hits,k=5):
    qt=terms(q)
    def score(h):
        ht=terms(h['text']);return len(qt & ht)/max(1,len(qt)) + .02*h.get('score',0)
    return sorted(hits,key=score,reverse=True)[:k]

def extractive(q,hits):
    qt=terms(q); candidates=[]
    for h in hits:
        for s in re.split(r'(?<=[.!?])\s+',h['text']):
            st=terms(s); overlap=len(qt & st)
            if overlap:candidates.append((overlap/max(1,len(qt)),overlap,s,h))
    if not candidates:return 'Insufficient evidence in uploaded documents.'
    coverage,_,s,h=max(candidates,key=lambda a:(a[0],a[1]))
    if coverage<.5:return 'Insufficient evidence in uploaded documents.'
    return f'{s} [{h["source"]}, p. {h["page"]}]'

def query(q,paths,mode='hybrid',generate=False):
    if not q.strip():raise ValueError('Question cannot be empty')
    r=Retriever(chunks(paths)); hits=r.search(q,hybrid=mode!='baseline',k=15 if mode!='baseline' else 5)
    if mode!='baseline':hits=rerank(q,hits)
    return {'answer':answer(q,hits,True) if generate else extractive(q,hits),'sources':hits,'mode':mode,'generator':'Ollama' if generate else 'extractive (no LLM)'}

def dense_query(q,paths,hybrid=True,generate=True):
    from langchain_ollama import OllamaEmbeddings
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from uuid import uuid4
    docs=chunks(paths);lookup={d['id']:d for d in docs}
    if not docs:raise ValueError('No extractable text')
    db=Chroma(collection_name='lab_'+uuid4().hex,embedding_function=OllamaEmbeddings(model='qwen3-embedding:0.6b'))
    try:
        db.add_documents([Document(page_content=d['text'],metadata={'id':d['id']}) for d in docs])
        dense=[h.metadata['id'] for h in db.similarity_search(q,k=min(15,len(docs)))];scores={x:1/(60+i) for i,x in enumerate(dense,1)}
        if hybrid:
            ts=[tokens(d['text']) for d in docs];n=len(ts);avg=sum(map(len,ts))/n;df=collections.Counter(t for doc in ts for t in set(doc))
            def bm(doc):
                c=collections.Counter(doc);return sum(math.log(1+(n-df[t]+.5)/(df[t]+.5))*c[t]*2.5/(c[t]+1.5*(.25+.75*len(doc)/avg)) for t in set(tokens(q)) if c[t])
            ranked=sorted([(bm(t),d['id']) for t,d in zip(ts,docs) if bm(t)>0],reverse=True)[:15]
            for i,(_,x) in enumerate(ranked,1):scores[x]=scores.get(x,0)+1/(60+i)
        hits=[dict(lookup[x],score=scores[x]) for x in sorted(scores,key=scores.get,reverse=True)]
        hits=rerank(q,hits) if hybrid else hits[:5]
        return {'answer':answer(q,hits,True) if generate else extractive(q,hits),'sources':hits,'mode':'dense hybrid' if hybrid else 'dense baseline','generator':'Ollama' if generate else 'extractive (no LLM)'}
    finally:db.delete_collection()
