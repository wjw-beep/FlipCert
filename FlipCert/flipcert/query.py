"""Exact finite relational joins, distinct projection/count, and count rankings."""
from collections import defaultdict
from dataclasses import dataclass
from .symbolic import conjunction,disjunction,neg,eq,count,total,integer

class UnsupportedQuery(ValueError): pass

def variable(x): return isinstance(x,str) and x.startswith('?')

def bindings(enc, patterns):
    rows=[({},[])]
    for pattern in patterns:
        if not isinstance(pattern,(list,tuple)) or len(pattern)!=3 or not all(isinstance(x,str) and x for x in pattern): raise ValueError('Triple patterns must contain three strings')
        pool=sorted(enc.graph.facts) if variable(pattern[1]) else enc.index[pattern[1]]
        new=[]
        for bound,conditions in rows:
            for f in pool:
                b=bound.copy()
                for term,value in zip(pattern,f):
                    if variable(term):
                        if term in b and b[term]!=value: break
                        b[term]=value
                    elif term!=value: break
                else: new.append((b,conditions+[enc.expr(f)]))
        rows=new
    return rows

def projected(enc,query,terms):
    groups=defaultdict(list)
    if 'where' in query and 'union' in query: raise UnsupportedQuery('Use either where or union, not both')
    branches=query.get('union',[query.get('where',[])])
    for patterns in branches:
        if not isinstance(patterns,list): raise ValueError('where/union must be lists of triple patterns')
        vars_={x for pat in patterns for x in pat if variable(x)}
        if any(variable(t) and t not in vars_ for t in terms): raise UnsupportedQuery('Unbound projected variable')
        if any(variable(t) and t not in vars_ for pair in query.get('not_equal',[]) for t in pair): raise UnsupportedQuery('Unbound filter variable')
        for b,conditions in bindings(enc,patterns):
            if any(b.get(x,x)==b.get(y,y) for x,y in query.get('not_equal',[])): continue
            groups[tuple(b.get(t,t) for t in terms)].append(conjunction(conditions))
    return {k:disjunction(v) for k,v in sorted(groups.items())}

@dataclass
class CompiledQuery:
    kind: str
    features: dict
    keys: tuple
    ties: str='all'
    def declarations(self):
        return [f'(define-fun {n} () {typ} {expr})' for n,(typ,expr) in self.features.items()]
    def equal(self,model):
        return conjunction(eq(n,('true' if model[n] else 'false') if typ=='Bool' else integer(model[n])) for n,(typ,_) in self.features.items())
    def decode(self,model):
        if self.kind=='count': return model['q0']
        if self.kind=='boolean': return model['q0']
        selected=[k for i,k in enumerate(self.keys) if model[f'q{i}']]
        if self.kind in ('set','argmax','argmin'):
            return [k[0] if len(k)==1 else list(k) for k in selected]
        # Pairwise strict order between selected entities, with equal-score ties grouped.
        indices=[i for i in range(len(self.keys)) if model[f'q{i}']]
        ranks={i:sum(bool(model[f'o{j}_{i}']) for j in indices if j!=i) for i in indices}
        return [[self.keys[i][0] for i in indices if ranks[i]==r] for r in sorted(set(ranks.values()))]

def compile_query(enc,q):
    kind=q.get('kind','set')
    allowed={'kind','where','union','not_equal','question'}
    if kind in ('set','count'): allowed.add('select')
    if kind in ('argmax','argmin','ranking'): allowed.update({'group','count_distinct','groups','ties','direction'})
    if kind=='ranking': allowed.add('top_k')
    if set(q)-allowed: raise UnsupportedQuery('Unsupported query fields: '+', '.join(sorted(set(q)-allowed)))
    if kind in ('set','count','boolean'):
        terms=q.get('select',[])
        if kind!='boolean' and (not isinstance(terms,list) or not terms): raise ValueError('select must be a nonempty list')
        p=projected(enc,q,terms if kind!='boolean' else [])
        if kind=='count': return CompiledQuery(kind,{'q0':('Int',count(p.values()))},())
        if kind=='boolean': return CompiledQuery(kind,{'q0':('Bool',disjunction(p.values()))},())
        return CompiledQuery(kind,{f'q{i}':('Bool',expr) for i,expr in enumerate(p.values())},tuple(p))
    if kind not in ('argmax','argmin','ranking'): raise UnsupportedQuery(f'Unsupported operator {kind}')
    group=q['group']; distinct=q['count_distinct']; distinct=[distinct] if isinstance(distinct,str) else distinct
    if not distinct: raise ValueError('count_distinct must not be empty')
    p=projected(enc,q,[group,*distinct]); members=defaultdict(list)
    for key,expr in p.items(): members[key[0]].append(expr)
    groups=q.get('groups',sorted(members)); groups=sorted(set(groups))
    if not all(isinstance(x,str) for x in groups): raise ValueError('groups must be strings')
    ties=q.get('ties','all'); direction=q.get('direction','asc' if kind=='argmin' else 'desc')
    if ties not in ('all','lexicographic') or direction not in ('asc','desc'): raise ValueError('Invalid tie or direction semantics')
    if kind=='argmin' and direction!='asc' or kind=='argmax' and direction!='desc': raise ValueError('Direction conflicts with query kind')
    k=1 if kind!='ranking' else q.get('top_k',len(groups) or 1)
    if type(k) is not int or k<1: raise ValueError('top_k must be positive')
    scores=[count(members[x]) for x in groups]; op='>' if direction=='desc' else '<'
    # Explicit groups are eligible even with zero matches; inferred groups require a match.
    eligible=['true' if 'groups' in q else disjunction(members[x]) for x in groups]
    def better(i,j):
        strict=f'({op} {scores[i]} {scores[j]})'
        return disjunction([strict,eq(scores[i],scores[j])]) if ties=='lexicographic' and i<j else strict
    features={}
    for i in range(len(groups)):
        ahead=count(conjunction([eligible[j],better(j,i)]) for j in range(len(groups)) if j!=i)
        features[f'q{i}']=('Bool',conjunction([eligible[i],f'(< {ahead} {k})']))
    if kind=='ranking':
        for i in range(len(groups)):
            for j in range(len(groups)):
                if i!=j: features[f'o{i}_{j}']=('Bool',conjunction([f'q{i}',f'q{j}',better(i,j)]))
    return CompiledQuery(kind,features,tuple((x,) for x in groups),ties)
