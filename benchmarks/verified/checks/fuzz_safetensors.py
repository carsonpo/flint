#!/usr/bin/env python3
"""Makes Safetensors files, most of them with an error, and compares Flint with the official library.

    flint build --emit py packages/verified_weights/py_api.fl -o DIR/vwn.py
    pip install safetensors==0.8.0
    python3 benchmarks/verified/checks/fuzz_safetensors.py DIR NUMBER_OF_FILES SEED

When both accept a file, the names, types, shapes and bytes of all tensors must be equal.
"""
import json,random,struct,sys,collections,hashlib,time
sys.path.insert(0,sys.argv[1]); import vwn as vw, safetensors
N=int(sys.argv[2]); seed=int(sys.argv[3]); R=random.Random(seed)
DT={"BOOL":1,"U8":1,"I8":1,"F8_E5M2":1,"F8_E4M3":1,"I16":2,"U16":2,"F16":2,"BF16":2,"I32":4,"U32":4,"F32":4,"I64":8,"U64":8,"F64":8,"F8_E8M0":1,"F8_E4M3FNUZ":1,"F6_E2M3":.75,"F6_E3M2":.75,"F4":.5,"C64":8}
CODE=dict(zip(DT,range(1,22))); BIG=[0,1,2,3,2**31,2**32,2**32+1,2**53+1,2**62,2**63,2**63-1,2**64-1,2**64,2**65]
def gen():
    n=R.choice([0,1,1,2,3,5,8]); off=0; ts=[]
    for i in range(n):
        dt=R.choice(list(DT)); sh=[R.choice([0,1,1,2,3,4,5]) for _ in range(R.choice([0,1,2,2,3,4,5]))]
        e=1
        for d in sh:e*=d
        e=int(e) if float(e*DT[dt]).is_integer() else (sh.append(4) or e*4)
        ts.append([R.choice(["w","layer.%d.weight"%i,"b%d"%i,"é%d"%i,"t %d"%i]) + str(i),dt,sh,off,off+int(e*DT[dt])]); off+=int(e*DT[dt])
    if R.random()<.4:R.shuffle(ts)
    return ts,off
def mutate(ts,off):
    k=R.choice(["none","none","start","end","shape","dtype","dupname","payload","swap","big","overlap","bytes","hdrlen","trunc","meta","both"])
    if ts and k in("start","end","shape","dtype","dupname","swap","big","overlap","both"):
        t=R.choice(ts); u=R.choice(ts); d=R.choice([-8,-4,-1,1,2,4,8])
        if k=="start":t[3]=max(0,t[3]+d)
        elif k=="end":t[4]=max(0,t[4]+d)
        elif k=="both":t[3]=max(0,t[3]+d);t[4]=max(0,t[4]+d)
        elif k=="shape" and t[2]: t[2][R.randrange(len(t[2]))]=R.randrange(7)
        elif k=="shape": t[2].append(R.randrange(3))
        elif k=="dtype":t[1]=R.choice(list(DT)+["F128","f32",""])
        elif k=="dupname":t[0]=u[0]
        elif k=="swap":t[3],t[4]=t[4],t[3]
        elif k=="big":
            if t[2] and R.random()<.6: t[2][R.randrange(len(t[2]))]=R.choice(BIG)
            else:t[R.choice([3,4])]=R.choice(BIG)
        elif k=="overlap":t[3],t[4]=u[3],u[4]
    if k=="payload":off=max(0,off+R.choice([-8,-1,1,4]))
    items=[]
    for t in ts: items.append(json.dumps(t[0],ensure_ascii=R.random()<.2)+":"+json.dumps({"dtype":t[1],"shape":t[2],"data_offsets":[t[3],t[4]]},separators=(",",":")))
    if R.random()<.2:items.insert(0,'"__metadata__":{"format":"pt"}')
    if k=="meta":items.insert(0,'"__metadata__":'+R.choice(['{}','null','{"a":1}','{"a":{"b":"c"}}','[]','"x"']))
    h=("{"+",".join(items)+"}").encode()
    h+=b" "*R.choice([0,0,(8-len(h)%8)%8])
    if k=="bytes":
        b=bytearray(h)
        for _ in range(R.choice([1,1,2])): b[R.randrange(len(b))]=R.choice(b' {}[]:,"\\0123456789eE.-+tfn\x00\x80\xff')
        h=bytes(b)
    hl=len(h)
    if k=="hdrlen":hl=R.choice([0,1,2,hl-1,hl+1,hl+off,hl+off+1,2**32,2**63,2**64-1,2**64-8])%2**64
    raw=struct.pack("<Q",hl)+h+R.randbytes(off)
    if k=="trunc":raw=raw[:R.randrange(len(raw)+1)]
    return k,raw
def lookup(raw,o):
    h=vw.vw_st_open(raw,0)
    try:
        for n,d,s,l in o:
            t=vw.vw_st_find(h,n.encode())
            if not t.ok or int(t.dtype)!=d or raw[int(t.abs_start):int(t.abs_end)]!=l: return False
        return True
    finally: vw.vw_st_free(h)
def flint(raw):
    h=vw.vw_st_open(raw,0)
    try:
        if not vw.vw_st_is_valid(h):return None
        return h and [ (int(t.dtype),[int(vw.vw_st_shape_dim(h,i,a)) for a in range(t.ndim)],int(t.abs_start),int(t.abs_end)) for i in range(vw.vw_st_count(h)) for t in [vw.vw_st_tensor_at(h,i)]]
    finally: vw.vw_st_free(h)
def official(raw):
    try:r=safetensors.deserialize(raw)
    except Exception as e:return None,str(e)[:90]
    return [(n,CODE.get(i["dtype"],i["dtype"]),list(i["shape"]),bytes(i["data"])) for n,i in r],""
C=collections.Counter();ex=collections.defaultdict(list);seen=set();t0=time.time()
for _ in range(N):
    k,raw=mutate(*gen()); o,why=official(raw); f=flint(raw); seen.add(hashlib.md5(raw).digest())
    if (o is None)!=(f is None):
        c="flint accepts, official rejects" if o is None else "flint rejects, official accepts"
        ex[c,k,why[:60]].append(raw)
    elif o is None:c="both reject"
    else:
        a=sorted((d,s,raw[b:e]) for d,s,b,e in f); b=sorted((d,s,l) for _,d,s,l in o)
        c="both accept, same tensors" if a==b else "both accept, DIFFERENT"
        if not lookup(raw,o): a=0;c="NAME LOOKUP DIFFERS"
        if a!=b:ex[c,k,""].append(raw)
    C[c]+=1
print(C,"distinct",len(seen),round(time.time()-t0,1),"s")
for (c,k,w),v in sorted(ex.items(),key=lambda x:-len(x[1])):print(len(v),c,k,"|",w,"|",min(v,key=len)[:170])
