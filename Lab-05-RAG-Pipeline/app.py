import tempfile
from pathlib import Path
import streamlit as st
from rag_pipeline import ROOT
from enhanced import query,dense_query
st.title('University Knowledge Assistant');st.caption('Bundled PDFs are fictional; use only approved documents.')
files=st.file_uploader('Upload PDFs',type='pdf',accept_multiple_files=True)
mode=st.radio('Retrieval',['Hybrid + rerank','TF-IDF baseline','Dense Chroma baseline','Dense + BM25 + rerank'])
use_llm=st.checkbox('Generate answer using local Ollama')
if 'history' not in st.session_state:st.session_state.history=[]
for role,msg in st.session_state.history:st.chat_message(role).write(msg)
q=st.chat_input('Ask a question')
if q:
    st.session_state.history.append(('user',q));st.chat_message('user').write(q)
    try:
        with tempfile.TemporaryDirectory() as td:
            paths=[]
            for i,f in enumerate(files or []):
                path=Path(td)/f'{i}_{Path(f.name).name}';path.write_bytes(f.getvalue());paths.append(path)
            if not paths:paths=sorted((ROOT/'documents').glob('*.pdf'))
            result=dense_query(q,paths,hybrid=mode=='Dense + BM25 + rerank',generate=use_llm) if mode.startswith('Dense') else query(q,paths,'baseline' if mode=='TF-IDF baseline' else 'hybrid',use_llm)
            st.chat_message('assistant').write(result['answer']);st.session_state.history.append(('assistant',result['answer']))
            with st.expander('Retrieved sources'):
                for h in result['sources']:st.write(h)
    except Exception as e:st.error(str(e))
