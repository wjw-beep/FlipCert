"""JSON / JSONL command line runner and certificate replay."""
import argparse,json,sys
from pathlib import Path
from .graph import KnowledgeGraph,fact
from .scope import ScopeBuilder
from .planner import Planner,ProbabilityModel
from .oracle import StructuredOracle,RetrievalOracle,QwenJudge
from .retrieval import BM25
from .model import FlipCert
from .certificate import verify_certificate

def run_case(data,args,shared_oracle=None):
    graph=KnowledgeGraph.from_dict(data)
    if 'candidate_pool' in data:
        graph=ScopeBuilder(graph.observed,data.get('schema')).build(data['query'],data['candidate_pool'],data.get('scope_limit'),data.get('scope_hops',2))
    oracle=shared_oracle if shared_oracle is not None else StructuredOracle(data.get('evidence',[]))
    if isinstance(oracle,RetrievalOracle): oracle.metadata={fact(x['fact']):x.get('scope',{}) for x in data.get('fact_metadata',[])}
    probability=ProbabilityModel(data.get('validation',[]),{fact(x['fact']):x['source'] for x in data.get('source_strata',[])})
    planner=Planner(probability,{fact(x['fact']):x['cost'] for x in data.get('costs',[])})
    result=FlipCert(graph,data['query'],data.get('constraints',[]),oracle,planner,args.timeout,args.seed,args.max_dependencies).run(data.get('budget',args.budget))
    out=result.to_dict()
    if 'id' in data: out['id']=data['id']
    return out

def main(argv=None):
    p=argparse.ArgumentParser(prog='flipcert',description='Counterexample-guided answer stabilization')
    sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run'); run.add_argument('input'); run.add_argument('-o','--output'); run.add_argument('--budget',type=float,default=6); run.add_argument('--timeout',type=float,default=30); run.add_argument('--seed',type=int,default=42); run.add_argument('--max-dependencies',type=int,default=16); run.add_argument('--corpus',help='Frozen passage JSONL; enables BM25 + Qwen'); run.add_argument('--model',default='Qwen/Qwen2.5-7B-Instruct'); run.add_argument('--allow-download',action='store_true'); run.add_argument('--device-map',default='auto'); run.add_argument('--top-k',type=int,default=5)
    check=sub.add_parser('verify'); check.add_argument('input'); check.add_argument('--timeout',type=float,default=30)
    args=p.parse_args(argv)
    try:
        if args.command=='verify':
            data=json.loads(Path(args.input).read_text(encoding='utf-8')); c=data.get('certificate',data)
            valid=c is not None and verify_certificate(c,args.timeout); print(json.dumps({'valid':valid,'conditional':True})); return 0 if valid else 1
        path=Path(args.input)
        oracle=RetrievalOracle(BM25.from_jsonl(args.corpus),QwenJudge(args.model,args.device_map,not args.allow_download),top_k=args.top_k) if args.corpus else None
        if path.suffix.lower()=='.jsonl':
            with path.open(encoding='utf-8') as f: results=[run_case(json.loads(line),args,oracle) for line in f if line.strip()]
            output='\n'.join(json.dumps(x,ensure_ascii=False) for x in results)+'\n'
        else:
            data=json.loads(path.read_text(encoding='utf-8')); result=[run_case(x,args,oracle) for x in data] if isinstance(data,list) else run_case(data,args,oracle)
            output=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
        if args.output: Path(args.output).write_text(output,encoding='utf-8')
        else: sys.stdout.write(output)
        return 0
    except (ValueError,KeyError,TypeError,OSError,RuntimeError,ImportError) as e:
        print(f'flipcert: {e}',file=sys.stderr); return 2
