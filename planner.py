"""Laplace-smoothed oracle estimates and expected invalidation per unit cost."""
from collections import defaultdict,Counter
from decimal import Decimal
from .graph import fact
from .dependencies import ordered

class ProbabilityModel:
    def __init__(self,validation=(),sources=None,online=False):
        self.counts=defaultdict(Counter); self.sources=sources or {}; self.online=online
        for row in validation:
            outcome=row['outcome']
            if outcome not in (0,1,None): raise ValueError('Invalid validation outcome')
            n=row.get('count',1)
            if type(n) is not int or n<0: raise ValueError('Invalid validation frequency')
            self.counts[(row['relation'],row.get('source','default'))][outcome]+=n
    def stratum(self,f): return f[1],self.sources.get(f,self.sources.get(f[1],'default'))
    def probability(self,f,v):
        c=self.counts[self.stratum(f)]; return (c[v]+1)/(sum(c.values())+3)
    def observe(self,f,v):
        if self.online: self.counts[self.stratum(f)][v]+=1

class Planner:
    def __init__(self,probabilities=None,costs=None):
        self.probabilities=probabilities or ProbabilityModel()
        self.costs={fact(f):Decimal(str(c)) for f,c in (costs or {}).items()}
        if any(not c.is_finite() or c<=0 for c in self.costs.values()): raise ValueError('Verification costs must be positive and finite')
    def cost(self,f): return self.costs.get(f,Decimal(1))
    def scores(self,dependencies,eligible):
        deps=sorted(dependencies,key=lambda d:tuple((l.fact,l.value) for l in ordered(d)))
        if any(not d for d in deps): raise RuntimeError('Empty dependency contradicts feasible reference answer')
        denom=sum(1/len(d) for d in deps)
        gains={f:0.0 for f in eligible}
        for d in deps:
            weight=(1/len(d))/denom
            for lit in ordered(d):
                if lit.fact in gains: gains[lit.fact]+=weight*self.probabilities.probability(lit.fact,1-int(lit.value))
        return {f:g/float(self.cost(f)) for f,g in gains.items()}
    def select(self,dependencies,eligible):
        scores=self.scores(dependencies,eligible)
        if not scores: return None,scores
        return min(scores,key=lambda f:(-scores[f],self.cost(f),f)),scores
