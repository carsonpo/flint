#!/usr/bin/env python3
"""Makes GGUF files, most of them with an error, and compares Flint with llama.cpp.

    flint build --emit py packages/verified_weights/py_api.fl -o DIR/vwn.py
    GGML_BASE=PATH/libggml-base.so python3 benchmarks/verified/checks/fuzz_gguf.py DIR NUMBER_OF_FILES SEED

When both accept a file, the types, positions and sizes of all tensors must be equal.
"""
import ctypes as C_,struct,random,sys,collections
import os; sys.path.insert(0,sys.argv[1]); import vwn as vw
L=C_.CDLL(os.environ["GGML_BASE"])
class P(C_.Structure): _fields_=[("no_alloc",C_.c_bool),("ctx",C_.c_void_p)]
L.gguf_init_from_buffer.argtypes=[C_.c_char_p,C_.c_size_t,P]; L.gguf_init_from_buffer.restype=C_.c_void_p
for n,r in(("gguf_free",None),("gguf_get_n_tensors",C_.c_int64),("gguf_get_data_offset",C_.c_size_t)): getattr(L,n).argtypes=[C_.c_void_p];getattr(L,n).restype=r
for n,r in(("gguf_get_tensor_offset",C_.c_size_t),("gguf_get_tensor_size",C_.c_size_t),("gguf_get_tensor_type",C_.c_int)): getattr(L,n).argtypes=[C_.c_void_p,C_.c_int64];getattr(L,n).restype=r
msgs=[]
CB=C_.CFUNCTYPE(None,C_.c_int,C_.c_char_p,C_.c_void_p); cb=CB(lambda l,t,u:msgs.append(t.decode("utf8","replace"))); L.ggml_log_set.argtypes=[CB,C_.c_void_p]; L.ggml_log_set(cb,None)
R=random.Random(int(sys.argv[3]))
T={0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,36),10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8),30:(1,2),16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),21:(256,110),22:(256,82),23:(256,136),29:(256,56),34:(256,54),35:(256,66),39:(32,17),40:(64,36),41:(128,18),42:(64,18),43:(1,1),143:(128,28)}
L.ggml_blck_size.restype=C_.c_int64;L.ggml_type_size.restype=C_.c_size_t
for i in range(144):
    b,z=L.ggml_blck_size(i),L.ggml_type_size(i); assert (known:=T.get(i)) is None and z==0 or known==(b,z),(i,b,z,T.get(i))
print('type table equals llama.cpp:',len(T),'types')
s=lambda x:struct.pack("<Q",len(x))+x
def make():
    al=R.choice([32,32,32,8,64,16]); k=R.choice(["none"]*3+["offset","dim","type","align","magic","ver","count","trunc","payload","dup","bytes","big","shuffle","gap"])
    n=R.choice([0,1,2,3,5]); ts=[];off=0
    for i in range(n):
        t=R.choice(list(T)); be,bb=T[t]; d=[be*R.choice([1,1,2,3])]+[R.choice([1,2,3]) for _ in range(R.randrange(4))]
        e=1
        for x in d:e*=x
        sz=e//be*bb; ts.append([b"blk.%d.w"%i,d,t,off]); off+=sz+(-sz%al)
        if k=="gap" and R.random()<.5: off+=al
    if ts:
        t=R.choice(ts)
        if k=="offset":t[3]=max(0,t[3]+R.choice([-al,-8,-1,1,8,al]))
        if k=="dim":t[1][R.randrange(len(t[1]))]=R.choice([0,1,16,31,33,255,257])
        if k=="type":t[2]=R.choice(list(T)+[4,5,31,33,36,38,44,99,142,144])
        if k=="dup":t[0]=ts[0][0]
        if k=="big":t[1][R.randrange(len(t[1]))]=R.choice([2**31,2**32,2**62,2**63-1,2**63,2**64-256,2**64-1])
        if k=="shuffle":R.shuffle(ts)
    kv=[(b"general.architecture",8,s(b"llama"))]
    if al!=32 or k=="align":kv.append((b"general.alignment",4,struct.pack("<I",al if k!="align" else R.choice([0,1,3,16,24,48,4096,8192,1<<20,1<<31]))))
    kv.append((b"a.arr",9,struct.pack("<IQ",4,3)+bytes(12)))
    ver=3 if k!="ver" else R.choice([0,1,2,4]); tc=len(ts)+(R.choice([-1,1,2**40,2**63]) if k=="count" else 0)
    b=bytearray(b"GGUF" if k!="magic" else R.choice([b"GGUE",b"FUGG",b"gguf"]))+struct.pack("<IQQ",ver,tc%2**64,len(kv))
    for a,t,v in kv:b+=s(a)+struct.pack("<I",t)+v
    for nm,d,t,o in ts:b+=s(nm)+struct.pack("<I",len(d))+b"".join(struct.pack("<Q",x) for x in d)+struct.pack("<IQ",t,o)
    if k=="bytes":b[R.randrange(4,len(b))]=R.randrange(256)
    b+=bytes(-len(b)%al); b+=bytes(max(0,off+(R.choice([-al,-1,1,al]) if k=="payload" else 0)))
    if k=="trunc":b=b[:R.randrange(len(b))]
    return k,bytes(b)
def llama(raw):
    msgs.clear(); h=L.gguf_init_from_buffer(raw,len(raw),P(True,None))
    if not h:return None
    r=(L.gguf_get_data_offset(h),[(L.gguf_get_tensor_type(h,i),L.gguf_get_tensor_offset(h,i),L.gguf_get_tensor_size(h,i)) for i in range(L.gguf_get_n_tensors(h))]); L.gguf_free(h);return r
def flint(raw):
    h=vw.vw_gguf_open(raw)
    try:
        if not vw.vw_gguf_is_valid(h):return None
        return vw.vw_gguf_data_base(h),[(int(t.ggml_type),int(t.offset),int(t.byte_size)) for i in range(vw.vw_gguf_count(h)) for t in [vw.vw_gguf_tensor_at(h,i)]]
    finally:vw.vw_gguf_free(h)
C=collections.Counter();ex=collections.Counter()
for _ in range(int(sys.argv[2])):
    k,raw=make();a=llama(raw);m="".join(msgs)[-150:].strip().replace("\n"," ");f=flint(raw)
    if a is None and f is None:C["both reject"]+=1
    elif a is not None and f is not None:
        same=(a[1]==f[1] and (not a[1] or a[0]==f[0])); C["same tensors" if same else "DIFFER"]+=1
        if not same:ex["differ",k]+=1
    elif a is None:
        C["flint accepts"]+=1; import re; ex["flint accepts",k,re.sub(r"\d+","#",m)[:110]]+=1
    else:
        end=max([a[0]+o+z for _,o,z in a[1]] or [0]); C["flint rejects"]+=1; ex["flint rejects",k,"data past end of file" if end>len(raw) else "in range"]+=1
print(C)
for e,n in ex.most_common(28):print(n,e)
