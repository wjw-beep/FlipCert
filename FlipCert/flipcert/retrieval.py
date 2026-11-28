"""Frozen local passage corpus with deterministic BM25 ranking."""
import json,math,re
from collections import Counter,defaultdict
from dataclasses import dataclass

@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    title: str=''

def tokenize(s):
    return re.findall(r'[\u3400-\u9fff]|[^\W_]+',s.casefold(),re.UNICODE)

class BM25:
    def __init__(self,passages,k1=1.5,b=0.75):
        self.passages=list(passages); self.k1=k1; self.b=b; self.index=defaultdict(dict); self.lengths=[]
        if len({p.id for p in self.passages})!=len(self.passages): raise ValueError('Passage IDs must be unique')
        for i,p in enumerate(self.passages):
            tokens=tokenize(p.title+' '+p.text); self.lengths.append(len(tokens))
            for t,n in Counter(tokens).items(): self.index[t][i]=n
        self.avgdl=sum(self.lengths)/max(1,len(self.lengths)) or 1
    @classmethod
    def from_jsonl(cls,path):
        with open(path,encoding='utf-8') as f: return cls(Passage(str(d['id']),d['text'],d.get('title','')) for d in map(json.loads,(line for line in f if line.strip())))
    def search(self,query,k=5):
        scores=defaultdict(float); N=len(self.passages)
        for term in sorted(set(tokenize(query))):
            postings=self.index.get(term,{})
            if not postings: continue
            idf=math.log(1+(N-len(postings)+0.5)/(len(postings)+0.5))
            for i,tf in postings.items(): scores[i]+=idf*tf*(self.k1+1)/(tf+self.k1*(1-self.b+self.b*self.lengths[i]/self.avgdl))
        return [(self.passages[i],scores[i]) for i in sorted(scores,key=lambda i:(-scores[i],self.passages[i].id))[:k]]
