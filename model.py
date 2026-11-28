"""FlipCert, Algorithm 1: active answer stabilization over a fixed finite scope."""
from dataclasses import dataclass,asdict
from decimal import Decimal
from copy import deepcopy
import time
from .graph import FactEncoding
from .query import compile_query,UnsupportedQuery
from .symbolic import IncrementalSolver,neg,SolverUnknown
from .dependencies import DependencyManager,ordered
from .planner import Planner
from .certificate import Certificate
from .oracle import Observation

@dataclass
class Result:
    answer: object
    status: str
    reason: str
    spent: float
    remaining_budget: float
    observations: list
    trace: list
    solver_calls: int
    solver_seconds: float
    elapsed_seconds: float
    certificate: Certificate|None=None
    def to_dict(self): return asdict(self)

class FlipCert:
    def __init__(self,graph,query,constraints=(),oracle=None,planner=None,timeout=30.0,seed=42,max_dependencies=16):
        self.graph=graph; self.query=deepcopy(query); self.constraints=deepcopy(list(constraints)); self.oracle=oracle; self.planner=planner or Planner()
        self.timeout=timeout; self.seed=seed; self.max_dependencies=max_dependencies
        if type(max_dependencies) is not int or max_dependencies<1: raise ValueError('max_dependencies must be positive')
    def run(self,budget=6):
        budget=Decimal(str(budget))
        if not budget.is_finite() or budget<0: raise ValueError('Budget must be nonnegative and finite')
        remaining=budget; start=time.monotonic(); observations=[]; trace=[]; known={}; attempted=set(); cache=set(); answer=None; previous=None; solver=None
        def finish(status,reason,certificate=None):
            return Result(answer,status,reason,float(budget-remaining),float(remaining),[o.to_dict() for o in observations],trace,solver.calls if solver else 0,solver.elapsed if solver else 0,time.monotonic()-start,certificate)
        enc=FactEncoding(self.graph)
        try: q=compile_query(enc,self.query)
        except UnsupportedQuery as e: return finish('unresolved',str(e))
        assertions=[enc.compile_constraint(c) for c in self.constraints]
        with IncrementalSolver(enc.declarations()+q.declarations(),assertions,self.timeout,self.seed) as solver:
            manager=DependencyManager(solver,enc)
            while True:
                # Feasibility must be established separately: UNSAT alone is not a certificate.
                status,reference=solver.solve(values=q.features)
                if status!='sat':
                    answer=None
                    return finish('unresolved','inconsistent_completion_space' if status=='unsat' else 'reference_solver_unknown')
                answer=q.decode(reference); equal_answer=q.equal(reference)
                status,alternative=solver.solve([neg(equal_answer)],enc.names.values())
                if status=='unsat':
                    certificate=Certificate(deepcopy(answer),deepcopy(self.query),self.graph.to_dict(),deepcopy(self.constraints),[o.to_dict() for o in observations if o.outcome is not None])
                    return finish('certified','no_answer_changing_completion',certificate)
                if status!='sat': return finish('unresolved','counterexample_solver_unknown')
                unknown=self.graph.candidates-known.keys()
                eligible={f for f in unknown-attempted if self.planner.cost(f)<=remaining}
                if not eligible: return finish('unresolved','budget_exhausted_or_no_unattempted_affordable_fact')
                if self.oracle is None: return finish('unresolved','no_evidence_oracle')
                try:
                    cache=manager.refresh(cache,known,equal_answer,previous==answer)
                    cache=manager.discover(cache,unknown,equal_answer,alternative,self.max_dependencies)
                except SolverUnknown as e: return finish('unresolved',str(e)+'_unknown')
                chosen,scores=self.planner.select(cache,eligible)
                if chosen is None: return finish('unresolved','no_eligible_fact')
                cost=self.planner.cost(chosen)
                remaining-=cost; attempted.add(chosen)
                try:
                    obs=self.oracle.verify(chosen)
                    if not isinstance(obs,Observation) or obs.fact!=chosen: raise ValueError('Oracle returned mismatched observation')
                except Exception as e:
                    obs=Observation(chosen,None,reason=f'oracle failure: {type(e).__name__}: {e}')
                observations.append(obs)
                self.planner.probabilities.observe(chosen,obs.outcome)
                trace.append({'iteration':len(trace),'reference_answer':deepcopy(answer),'dependencies':[[{'fact':l.fact,'value':int(l.value)} for l in ordered(d)] for d in sorted(cache,key=lambda d:tuple((l.fact,l.value) for l in ordered(d)))], 'scores':[{'fact':f,'score':scores[f]} for f in sorted(scores,key=lambda f:(-scores[f],f))], 'chosen':chosen,'cost':float(cost),'outcome':obs.outcome,'remaining_budget':float(remaining)})
                previous=deepcopy(answer)
                if obs.outcome is not None:
                    known[chosen]=bool(obs.outcome)
                    solver.add(enc.literal(chosen,obs.outcome))
