"""Lab 1: UCI sentiment classification. Offline sample is a smoke test only."""
import argparse, io, re, zipfile, urllib.request, json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
URL='https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip'
def clean(s): return re.sub(r'\s+',' ',re.sub(r'[^a-z\s]',' ',s.lower())).strip()
def load(smoke):
    if smoke:
        return pd.read_csv(ROOT/'dataset/smoke_sample.csv')
    path=ROOT/'dataset/uci.zip'
    if not path.exists():
        with urllib.request.urlopen(URL,timeout=60) as f: path.write_bytes(f.read())
    with zipfile.ZipFile(path) as z:
        rows=[]
        for n in z.namelist():
            if n.endswith(('amazon_cells_labelled.txt','imdb_labelled.txt','yelp_labelled.txt')):
                for line in z.read(n).decode('utf-8',errors='replace').splitlines():
                    if '\t' in line:
                        s,l=line.rsplit('\t',1)
                        if l.strip() in ('0','1'): rows.append((s,int(l)))
    if not rows: raise ValueError('No labelled sentences found')
    return pd.DataFrame(rows,columns=['text','label'])
def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args(); mode='smoke' if args.smoke else 'uci'
    df=load(args.smoke).drop_duplicates('text').copy();df['clean_text']=df.text.map(clean)
    out=ROOT/'results'/mode;out.mkdir(parents=True,exist_ok=True)
    df.head(20).to_csv(out/'preprocessing.csv',index=False)
    print(df.groupby('label').head(3).to_string(index=False))
    from collections import Counter
    words={str(k):Counter(' '.join(v.clean_text).split()).most_common(15) for k,v in df.groupby('label')}
    (out/'frequent_words.json').write_text(json.dumps(words,indent=2))
    Xtr,Xte,ytr,yte=train_test_split(df.clean_text,df.label,test_size=.25,random_state=42,stratify=df.label)
    metrics={}
    for name,vec in [('bow',CountVectorizer()),('tfidf',TfidfVectorizer())]:
        model=make_pipeline(vec,LogisticRegression(max_iter=1000,random_state=42)).fit(Xtr,ytr)
        pred=model.predict(Xte);metrics[name]=classification_report(yte,pred,output_dict=True,zero_division=0)
        ConfusionMatrixDisplay(confusion_matrix(yte,pred,labels=[0,1]),display_labels=['negative','positive']).plot();plt.title(f'{mode}: {name}');plt.savefig(out/f'{name}_confusion.png',dpi=150,bbox_inches='tight');plt.close()
        print(name,classification_report(yte,pred,zero_division=0));print('New predictions:',model.predict([clean('Excellent service and friendly staff'),clean('Terrible product and poor service')]))
    (out/'metrics.json').write_text(json.dumps({'mode':mode,'rows':len(df),'train':len(Xtr),'test':len(Xte),'metrics':metrics},indent=2))
if __name__=='__main__':main()
