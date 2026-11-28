"""Conditional certificate and replay against the complete counterexample formula."""
from dataclasses import dataclass,asdict
import hashlib,json
from .graph import KnowledgeGraph,FactEncoding
from .query import compile_query
from .symbolic import IncrementalSolver,neg
from .oracle import Observation

def digest(data): return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

@dataclass
class Certificate:
    answer: object
    query: dict
    graph: dict
    constraints: list
    observations: list
    solver_result: str='unsat'
    feasible_result: str='sat'
    scope_hash: str=''
    conditional: bool=True
    def __post_init__(self):
        if not self.scope_hash: self.scope_hash=digest({'query':self.query,'graph':self.graph,'constraints':self.constraints})
    def to_dict(self): return asdict(self)

def verify_certificate(certificate,timeout=30.0):
    """Replay logic, not the external truth of the cited evidence or scope coverage."""
    c=certificate.to_dict() if isinstance(certificate,Certificate) else certificate
    if c.get('conditional') is not True or c.get('solver_result')!='unsat' or c.get('feasible_result')!='sat': return False
    if c.get('scope_hash')!=digest({k:c[k] for k in ('query','graph','constraints')}): return False
    graph=KnowledgeGraph.from_dict(c['graph']); enc=FactEncoding(graph); q=compile_query(enc,c['query'])
    assertions=[enc.compile_constraint(x) for x in c['constraints']]
    for item in c['observations']:
        o=Observation(**item)
        if o.fact not in graph.candidates or o.outcome is None: return False
        assertions.append(enc.literal(o.fact,o.outcome))
    with IncrementalSolver(enc.declarations()+q.declarations(),assertions,timeout) as solver:
        status,model=solver.solve(values=q.features)
        if status!='sat' or q.decode(model)!=c['answer']: return False
        status,_=solver.solve([neg(q.equal(model))])
        return status=='unsat'
