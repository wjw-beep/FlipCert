"""Signed counterexample hypergraph: equations 12–17 and 23."""
from dataclasses import dataclass
from .symbolic import conjunction,neg,SolverUnknown

@dataclass(frozen=True)
class Literal:
    fact: tuple
    value: bool

Dependency = frozenset[Literal]

def ordered(dep): return sorted(dep,key=lambda l:(l.fact,l.value))

class DependencyManager:
    def __init__(self,solver,encoding): self.solver=solver; self.enc=encoding
    def expr(self,dep): return conjunction(self.enc.literal(l.fact,l.value) for l in ordered(dep))
    def minimize(self,dep,equal_answer):
        current=set(dep)
        for literal in ordered(dep):
            trial=current-{literal}
            status,_=self.solver.solve([equal_answer,self.expr(trial)])
            if status=='unknown': raise SolverUnknown('dependency minimization')
            if status=='unsat': current=trial
        return frozenset(current)
    def refresh(self,cache,known,equal_answer,unchanged):
        result=set()
        for dep in sorted(cache,key=lambda d:tuple((l.fact,l.value) for l in ordered(d))):
            if any(l.fact in known and known[l.fact]!=l.value for l in dep): continue
            reduced=frozenset(l for l in dep if l.fact not in known)
            status,_=self.solver.solve([self.expr(reduced)])
            if status=='unknown': raise SolverUnknown('dependency feasibility')
            if status=='unsat': continue
            if not unchanged:
                status,_=self.solver.solve([self.expr(reduced),equal_answer])
                if status=='unknown': raise SolverUnknown('dependency sufficiency')
                if status=='sat': continue
            result.add(self.minimize(reduced,equal_answer))
        return result
    def discover(self,cache,unknown,equal_answer,first_model,limit):
        deps=set(cache)
        def extract(model):
            full=frozenset(Literal(f,model[self.enc.names[f]]) for f in unknown)
            deps.add(self.minimize(full,equal_answer))
        extract(first_model)
        while len(deps)<limit:
            blocks=[neg(self.expr(d)) for d in sorted(deps,key=lambda d:tuple((l.fact,l.value) for l in ordered(d)))]
            status,model=self.solver.solve([neg(equal_answer),*blocks],self.enc.names.values())
            if status=='unknown': raise SolverUnknown('counterexample discovery')
            if status=='unsat': break  # Only exhausts uncovered counterexamples, never certifies.
            before=len(deps); extract(model)
            if len(deps)==before: raise RuntimeError('Counterexample blocking invariant violated')
        return deps
