#!/usr/bin/env python3
"""Changes one operator, condition or number in a proven function, and runs the proof again.

    python3 benchmarks/verified/checks/mutate.py packages/verified_weights/proofs.fl
    python3 benchmarks/verified/checks/mutate.py examples/verified_simd_kernels.fl

Prints each changed program that the compiler still accepts, then the totals.
Each run uses only the functions that the changed function needs. Uses 8 threads.
"""
import re,subprocess,os,sys,concurrent.futures as cf,tempfile,collections
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(HERE+"/../../.."); std=os.environ.get("FLINT_STD",REPO+"/std"); fl=os.environ.get("FLINT_BIN",REPO+"/target/release/flint"); W=8
src=open(sys.argv[1]).read()
P=re.split(r'(?m)^(?=(?:pub )?(?:fn|theorem|lemma|spec fn) )',src); D={}
for p in P[1:]: D[re.match(r'(?:pub )?(?:spec fn|fn|theorem|lemma) (\w+)',p)[1]]=p
O=list(D)
def deps(n,seen):
    for m in O:
        if m not in seen and re.search(r'\b'+m+r'\b',D[n]): seen.add(m); deps(m,seen)
    return seen
muts=[]
for n in O:
    if not D[n].startswith(("pub fn","fn")): continue
    if "\n{\n" not in D[n]: continue
    L=D[n].split("\n"); a=L.index("{"); z=next(i for i,l in enumerate(L) if i>a and l.startswith("}"))
    for i in range(a+1,z):
        l=L[i]; t=l.strip()
        if t.startswith(("invariant","decreases","//","assert","use_lemma")): continue
        def add(k,new,j=i):
            M=L[:]; M[j]=new; muts.append((n,i+1,k,t,"\n".join(M)))
        m=re.match(r"^(\s*(?:\} else )?)if (.*?) \{(.*)$",l)
        if m:
            add("condition false",f"{m[1]}if false && ({m[2]}) {{{m[3]}"); add("condition true",f"{m[1]}if true || ({m[2]}) {{{m[3]}")
        if m or t.startswith("while"):
            for x,y in((" > "," >= "),(" < "," <= "),(" >= "," > "),(" != "," == "),(" == "," != "),(" || "," && ")):
                if x in l: add(x.strip()+" to "+y.strip(),l.replace(x,y,1))
        m=re.match(r"^(.*\b\w+ = )(\d+)( \})?$",l)
        if m: add("constant+1",m[1]+str(int(m[2])+1 if int(m[2])<2**64-1 else int(m[2])-1)+(m[3] or ""))
        if " = " in l and not m and "if " not in l:
            for x,y in((" * "," + "),(" + "," - "),(" - "," + "),(" / "," % "),(" % "," / ")):
                if x in l: add(x.strip()+" to "+y.strip(),l.replace(x,y,1))
def run(m):
    n=m[0]; s=deps(n,{n}); body=P[0]+"".join(m[4] if o==n else D[o] for o in O if o in s)
    d=tempfile.mkdtemp(); p=d+"/m.fl"; open(p,"w").write(body)
    try: r=subprocess.run([fl,"explain","--proof",p],capture_output=True,text=True,env={**os.environ,"FLINT_STD":std},cwd=d,timeout=120)
    except subprocess.TimeoutExpired: return m,-1,"TIMEOUT"
    c=re.search(r"error(?:\[(F\d+)\])?",r.stdout+r.stderr); return m,r.returncode,(c[1] or "nocode") if c else None
with cf.ThreadPoolExecutor(W) as ex: R=list(ex.map(run,muts))
for m,rc,c in R:
    if rc==0: print("accepted:",m[0],"|",m[2],"|",m[3])
A=collections.Counter(); B=collections.Counter()
for m,rc,c in R: A[m[0]]+=1; B[m[0]]+=rc!=0
print(); [print(f"{B[n]:4} of {A[n]:4} rejected  {n}") for n in A]
print(sum(B.values()),"of",len(R),"rejected; time limit reached:",sum(c=="TIMEOUT" for _,_,c in R))
