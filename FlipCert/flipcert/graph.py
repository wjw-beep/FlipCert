"""Finite candidate scope and declared integrity constraints."""
from dataclasses import dataclass
from collections import defaultdict
from .symbolic import TRUE,FALSE,neg,conjunction,disjunction,count

Fact = tuple[str,str,str]

def fact(value):
    if not isinstance(value,(tuple,list)) or len(value)!=3 or not all(isinstance(x,str) and x for x in value):
        raise ValueError(f'Invalid triple: {value!r}')
    return tuple(value)

@dataclass(frozen=True)
class KnowledgeGraph:
    observed: frozenset
    candidates: frozenset
    def __post_init__(self):
        object.__setattr__(self,'observed',frozenset(map(fact,self.observed)))
        object.__setattr__(self,'candidates',frozenset(map(fact,self.candidates)))
        if self.observed & self.candidates: raise ValueError('Observed and candidate facts must be disjoint')
    @classmethod
    def from_dict(cls,data): return cls(frozenset(map(fact,data.get('observed',[]))),frozenset(map(fact,data.get('candidates',[]))))
    def to_dict(self): return {'observed':sorted(self.observed),'candidates':sorted(self.candidates)}
    @property
    def facts(self): return self.observed | self.candidates
    @property
    def entities(self): return sorted({v for s,r,o in self.facts for v in (s,o)})

class FactEncoding:
    def __init__(self,graph):
        self.graph=graph; self.names={f:f'f{i}' for i,f in enumerate(sorted(graph.candidates))}
        self.index=defaultdict(list)
        for f in sorted(graph.facts): self.index[f[1]].append(f)
    def expr(self,f):
        f=fact(f)
        return TRUE if f in self.graph.observed else self.names.get(f,FALSE)
    def declarations(self): return [f'(declare-const {n} Bool)' for n in self.names.values()]
    def literal(self,f,b): return self.expr(f) if b else neg(self.expr(f))
    def compile_constraint(self,c):
        kind=c['kind']
        if kind in ('true','false'): return self.literal(c['fact'],kind=='true')
        if kind=='not': return neg(self.compile_constraint(c['arg']))
        if kind in ('and','or'): return (conjunction if kind=='and' else disjunction)(self.compile_constraint(x) for x in c['args'])
        if kind=='implies': return f'(=> {self.compile_constraint(c["if"])} {self.compile_constraint(c["then"])})'
        if kind=='cardinality':
            fs=sorted(set(map(fact,c['facts']))); n=count(self.expr(f) for f in fs)
            lo=c.get('min',0); hi=c.get('max',len(fs))
            if type(lo) is not int or type(hi) is not int or not 0<=lo<=hi: raise ValueError('Invalid cardinality bounds')
            return conjunction([f'(>= {n} {lo})',f'(<= {n} {hi})'])
        if kind in ('functional','inverse_functional'):
            groups=defaultdict(list)
            for f in self.index[c['relation']]: groups[f[0 if kind=='functional' else 2]].append(self.expr(f))
            return conjunction(f'(<= {count(xs)} 1)' for xs in groups.values())
        if kind=='domain_range':
            subjects=set(c['subjects']) if 'subjects' in c else None; objects=set(c['objects']) if 'objects' in c else None
            return conjunction(neg(self.expr(f)) for f in self.index[c['relation']] if (subjects is not None and f[0] not in subjects) or (objects is not None and f[2] not in objects))
        if kind=='complete':
            # Explicitly declared exhaustive source for a subject/relation or relation/object slice.
            if not c.get('source'): raise ValueError('Completeness requires a source identifier')
            if not any(k in c for k in ('subject','object','relation')): raise ValueError('Completeness scope must be explicit')
            allowed=set(map(fact,c['positives']))
            def matches(f): return all(k not in c or c[k]==f[i] for i,k in enumerate(('subject','relation','object')))
            if any(not matches(f) or f not in self.graph.facts for f in allowed): raise ValueError('Completeness positives must be in the declared slice and graph scope')
            return conjunction(self.literal(f,f in allowed) for f in sorted(self.graph.facts) if matches(f))
        raise ValueError(f'Unsupported constraint: {kind}')
