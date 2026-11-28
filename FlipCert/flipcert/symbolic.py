"""Incremental SMT-LIB interface to Z3 (Python wheel or system shared library)."""
from __future__ import annotations
import ctypes as C
import ctypes.util
import importlib.util
from pathlib import Path
import re
import time

TRUE, FALSE = 'true', 'false'

def neg(x): return f'(not {x})'
def conjunction(xs):
    xs = list(xs)
    return TRUE if not xs else xs[0] if len(xs) == 1 else '(and ' + ' '.join(xs) + ')'
def disjunction(xs):
    xs = list(xs)
    return FALSE if not xs else xs[0] if len(xs) == 1 else '(or ' + ' '.join(xs) + ')'
def eq(a,b): return f'(= {a} {b})'
def integer(n): return str(n) if n >= 0 else f'(- {-n})'
def total(xs):
    xs = list(xs)
    return '0' if not xs else xs[0] if len(xs)==1 else '(+ ' + ' '.join(xs) + ')'
def count(xs): return total(f'(ite {x} 1 0)' for x in xs)

class SolverUnknown(Exception): pass

def _library():
    spec = importlib.util.find_spec('z3')
    paths = []
    if spec and spec.origin:
        paths.extend(str(p) for p in (Path(spec.origin).parent/'lib').glob('*z3*') if p.suffix in ('.so','.dll','.dylib'))
    paths.extend(x for x in [ctypes.util.find_library('z3'), 'libz3.so.4', 'libz3.dylib', 'libz3.dll'] if x)
    for path in paths:
        try: return C.CDLL(path)
        except OSError: pass
    raise RuntimeError('Z3 unavailable: install z3-solver==4.15.4.0 or a system Z3 shared library')

class IncrementalSolver:
    def __init__(self, declarations, assertions, timeout=30.0, seed=42):
        self.lib = _library()
        self.remaining = float(timeout)
        if not 0 < self.remaining < float('inf'): raise ValueError('timeout must be positive and finite')
        self.calls = 0
        self.elapsed = 0.0
        self.ctx = None
        signatures = {'Z3_mk_config': (C.c_void_p, []), 'Z3_del_config': (None,[C.c_void_p]), 'Z3_mk_context': (C.c_void_p,[C.c_void_p]), 'Z3_del_context': (None,[C.c_void_p]), 'Z3_eval_smtlib2_string': (C.c_char_p,[C.c_void_p,C.c_char_p]), 'Z3_set_error_handler': (None,[C.c_void_p,C.c_void_p])}
        for name,(ret,args) in signatures.items():
            func=getattr(self.lib,name); func.restype=ret; func.argtypes=args
        cfg=self.lib.Z3_mk_config()
        try: self.ctx=self.lib.Z3_mk_context(cfg)
        finally: self.lib.Z3_del_config(cfg)
        self.error = None
        @C.CFUNCTYPE(None,C.c_void_p,C.c_uint)
        def handler(ctx, code): self.error=code
        self.handler=handler
        self.lib.Z3_set_error_handler(self.ctx, C.cast(handler,C.c_void_p))
        try:
            self._run(f'(set-option :produce-models true) (set-option :random-seed {int(seed)})\n' + '\n'.join(declarations))
            for a in assertions: self.add(a)
        except BaseException:
            self.close(); raise
    def _run(self, commands):
        self.error=None
        result=self.lib.Z3_eval_smtlib2_string(self.ctx,commands.encode()).decode().strip()
        if self.error is not None or '(error' in result: raise RuntimeError(f'Z3 error: {result}')
        return result
    def add(self, expr): self._run(f'(assert {expr})')
    def solve(self, assumptions=(), values=()):
        if self.remaining <= 0: return 'unknown', {}
        start=time.monotonic(); self.calls+=1
        self._run('(push)')
        try:
            for expr in assumptions: self.add(expr)
            ms=min(2147483647,max(1,int(self.remaining*1000)))
            status=self._run(f'(set-option :timeout {ms}) (check-sat)')
            if status not in ('sat','unsat','unknown'): raise RuntimeError(status)
            values=list(values); model={}
            if status=='sat' and values:
                raw=self._run('(get-value ('+' '.join(values)+'))')
                for name,val in re.findall(r'\((\w+)\s+(true|false|\d+|\(-\s+\d+\))\)',raw):
                    model[name]=val=='true' if val in ('true','false') else -int(re.search(r'\d+',val).group()) if val.startswith('(') else int(val)
                if set(model)!=set(values): raise RuntimeError(f'Incomplete Z3 model: {raw}')
            return status,model
        finally:
            self._run('(pop)'); dt=time.monotonic()-start; self.elapsed+=dt; self.remaining-=dt
    def close(self):
        if self.ctx:
            self.lib.Z3_del_context(self.ctx); self.ctx=None
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
