"""Deterministic schema-compatible candidate ranking and nested scopes."""
from collections import defaultdict
from dataclasses import dataclass
import math
from .graph import fact,KnowledgeGraph
from .query import variable

@dataclass(frozen=True)
class Candidate:
    fact: tuple
    retrieval_score: float=0.0
    def __post_init__(self):
        object.__setattr__(self,'fact',fact(self.fact))
        if not math.isfinite(self.retrieval_score): raise ValueError('Nonfinite retrieval score')

class ScopeBuilder:
    def __init__(self,observed,schema=None):
        self.observed=frozenset(map(fact,observed)); self.schema=schema or {}; self.neighbors=defaultdict(set)
        for s,r,o in self.observed: self.neighbors[s].add(o); self.neighbors[o].add(s)
    def rank(self,query,candidates,hops=2):
        patterns=[p for branch in query.get('union',[query.get('where',[])]) for p in branch]
        relations={p[1] for p in patterns if not variable(p[1])}; wildcard=any(variable(p[1]) for p in patterns)
        seeds={x for p in patterns for x in (p[0],p[2]) if not variable(x)} | set(query.get('groups',[]))
        reached=set(seeds); frontier=set(seeds)
        for _ in range(hops):
            frontier={n for e in frontier for n in self.neighbors[e]}-reached; reached|=frontier
        scored={}
        for c in candidates:
            c=c if isinstance(c,Candidate) else Candidate(**c) if isinstance(c,dict) else Candidate(c)
            f=c.fact; s,r,o=f
            if f in self.observed: continue
            schema=self.schema.get(r,{})
            if 'subjects' in schema and s not in schema['subjects'] or 'objects' in schema and o not in schema['objects']: continue
            relevance=int(r in relations or wildcard); compatibility=int(s in reached)+int(o in reached)
            score=(relevance,compatibility,c.retrieval_score)
            if f not in scored or score>scored[f]: scored[f]=score
        return sorted(scored,key=lambda f:(tuple(-v for v in scored[f]),f))
    def build(self,query,candidates,limit=None,hops=2):
        if limit is not None and (type(limit) is not int or limit<0): raise ValueError('Invalid scope limit')
        ranked=self.rank(query,candidates,hops)
        return KnowledgeGraph(self.observed,frozenset(ranked[:limit]))
