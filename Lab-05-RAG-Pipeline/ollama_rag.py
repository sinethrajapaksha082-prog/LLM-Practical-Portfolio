"""Dense Chroma baseline and BM25/dense RRF using the lab's Ollama models."""
import argparse
from rag_pipeline import ROOT,chunks,Retriever,answer
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from uuid import uuid4

def main():
    p=argparse.ArgumentParser();p.add_argument('question');p.add_argument('--dense-only',action='store_true');p.add_argument('--documents',nargs='+');a=p.parse_args()
    docs=chunks(a.documents or list((ROOT/'documents').glob('*')));lookup={d['id']:d for d in docs}
    db=Chroma(collection_name='lab_'+uuid4().hex,embedding_function=OllamaEmbeddings(model='qwen3-embedding:0.6b'))
    try:
        db.add_documents([Document(page_content=d['text'],metadata={'id':d['id']}) for d in docs]);dense=[x.metadata['id'] for x in db.similarity_search(a.question,k=min(5,len(docs)))];scores={x:1/(60+i) for i,x in enumerate(dense,1)}
        if not a.dense_only:
            # Lexical component: rank by BM25 only (separate from dense model).
            import math,collections
            from rag_pipeline import tokens
            ts=[tokens(d['text']) for d in docs];avg=sum(map(len,ts))/len(ts);df=collections.Counter(t for doc in ts for t in set(doc));n=len(ts)
            def bm(doc):
                c=collections.Counter(doc);return sum(math.log(1+(n-df[t]+.5)/(df[t]+.5))*c[t]*2.5/(c[t]+1.5*(.25+.75*len(doc)/avg)) for t in set(tokens(a.question)) if c[t])
            lexical=sorted([(bm(t),d['id']) for t,d in zip(ts,docs) if bm(t)>0],reverse=True)[:5]
            for i,(_,x) in enumerate(lexical,1):scores[x]=scores.get(x,0)+1/(60+i)
        hits=[lookup[x] for x in sorted(scores,key=scores.get,reverse=True)[:5]];print(answer(a.question,hits,True))
    finally:db.delete_collection()
if __name__=='__main__':main()
