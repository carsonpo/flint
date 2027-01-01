// The C side of abi.fl. `abi.sh` compiles it with clang for Windows and puts the machine code into
// abi.fl, so that the tests compare Flint with a C compiler and not with itself.
// Keep it free of data and of calls by name: the code has to run at any address.
typedef signed char i8;
typedef unsigned char u8;
typedef short i16;
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;
typedef struct { u8 a; } S1;
typedef struct { u8 a, b; } S2;
typedef struct { u8 a, b, c; } S3;
typedef struct { int a; } S4;
typedef struct { int a, b; } S8;
typedef struct { float x, y; } P8;
typedef struct { int a, b, c; } S12;
typedef struct { i64 tag; double val; } S16;
typedef struct { i64 a, b, c; } S24;

i64 f00_ints(i8 a, u8 b, i16 c, u16 d, int e, u32 f, i64 g, u64 h) {
  return a + 2 * (i64)b + 3 * (i64)c + 4 * (i64)d + 5 * (i64)e + 6 * (i64)f + 7 * g + 8 * (i64)h;
}
double f01_floats(double a, float b, double c, float d, double e, float f) {
  return a - b + c - d + e - f;
}
double f02_mixed(int a, double b, i64 c, float d, double e, int f, float g) {
  return a - b + c - d + e - f + g;
}
i8 f03_narrow(i8 a) { return a; }
float f04_f32(float a, int b) { return a + b; }
S1 f05_s1(S1 s, int k) { s.a += k; return s; }
S2 f06_s2(S2 s, int k) { S2 r = {s.b, (u8)(s.a + k)}; return r; }
S3 f07_s3(S3 s, int k) { S3 r = {s.c, s.b, (u8)(s.a + k)}; return r; }
S4 f08_s4(S4 s, int k) { s.a += k; return s; }
S8 f09_s8(S8 s, int k) { S8 r = {s.b, s.a + k}; return r; }
P8 f10_p8(P8 s, float k) { P8 r = {s.y, s.x + k}; return r; }
S12 f11_s12(S12 s, int k) { S12 r = {s.c, s.b, s.a + k}; return r; }
S16 f12_s16(S16 s, int k) { S16 r = {s.tag + k, s.val + s.val}; return r; }
S24 f13_s24(int k, double d, S24 s, S8 p, S24 t, S1 q) {
  S24 r = {s.a + t.c + k, s.b + t.b + p.b + (i64)d, s.c + t.a + p.a + q.a};
  return r;
}
// A variadic function reads floating-point arguments from the integer places.
double f14_varargs(int n, ...) {
  __builtin_ms_va_list ap;
  __builtin_ms_va_start(ap, n);
  double sum = 0;
  sum += __builtin_va_arg(ap, double);
  sum += (double)__builtin_va_arg(ap, i64);
  sum += __builtin_va_arg(ap, double);
  sum += __builtin_va_arg(ap, double);
  sum += (double)__builtin_va_arg(ap, i64);
  __builtin_ms_va_end(ap);
  return sum * n;
}
// Overwrites all that a callee may overwrite, and tells whether the stack was aligned.
__attribute__((naked)) i64 f15_clobber(i64 a, i64 b, i64 c, i64 d, i64 e) {
  __asm__(
      "lea 8(%rsp), %rax\n and $15, %eax\n"
      "mov $-1, %rcx\n mov %rcx, 8(%rsp)\n mov %rcx, 16(%rsp)\n mov %rcx, 24(%rsp)\n mov %rcx, 32(%rsp)\n mov %rcx, 40(%rsp)\n"
      "mov %rcx, %rdx\n mov %rcx, %r8\n mov %rcx, %r9\n mov %rcx, %r10\n mov %rcx, %r11\n"
      "pcmpeqd %xmm0, %xmm0\n movaps %xmm0, %xmm1\n movaps %xmm0, %xmm2\n movaps %xmm0, %xmm3\n movaps %xmm0, %xmm4\n movaps %xmm0, %xmm5\n"
      "ret");
}
i64 f16_cb_ints(i64 (*cb)(i8, u8, i16, u16, int, u32, i64, u64)) {
  return cb(-1, 200, -300, 60000, -70000, 4000000000u, -5, 6);
}
double f17_cb_mixed(double (*cb)(int, double, i64, float, double, int, float), double b) {
  return cb(-7, b, 1000, (float)b, b + b, 3, (float)(b + b));
}
S3 f18_cb_s3(S3 (*cb)(S3, int), S3 s) { return cb(s, 1); }
S8 f19_cb_s8(S8 (*cb)(S8, int), S8 s) { return cb(s, 2); }
P8 f20_cb_p8(P8 (*cb)(P8, float), P8 s) { return cb(s, s.x); }
S24 f21_cb_s24(S24 (*cb)(int, double, S24, S8, S24, S1), double d, S24 s) {
  S8 p = {10, 20};
  S24 t = {s.c, s.b, s.a};
  S1 q = {250};
  S24 r = cb(5, d, s, p, t, q);
  r.a += s.a; // `s` belongs to this function: the callback must not have changed it
  return r;
}
// Gives every register that a callee must keep a value, calls back, and counts the lost ones.
__attribute__((naked)) i64 f22_keeps(i64 (*cb)(i64, double)) {
  __asm__(
      "push %rbp\n push %rbx\n push %rdi\n push %rsi\n push %r12\n push %r13\n push %r14\n push %r15\n"
      "sub $200, %rsp\n"
      "movaps %xmm6, 32(%rsp)\n movaps %xmm7, 48(%rsp)\n movaps %xmm8, 64(%rsp)\n movaps %xmm9, 80(%rsp)\n"
      "movaps %xmm10, 96(%rsp)\n movaps %xmm11, 112(%rsp)\n movaps %xmm12, 128(%rsp)\n movaps %xmm13, 144(%rsp)\n"
      "movaps %xmm14, 160(%rsp)\n movaps %xmm15, 176(%rsp)\n"
      "mov %rcx, %rax\n"
      "mov $101, %ebx\n mov $102, %ebp\n mov $103, %edi\n mov $104, %esi\n mov $105, %r12d\n mov $106, %r13d\n mov $107, %r14d\n mov $108, %r15d\n"
      "movq %rbx, %xmm6\n punpcklqdq %xmm6, %xmm6\n movaps %xmm6, %xmm7\n movaps %xmm6, %xmm8\n movaps %xmm6, %xmm9\n movaps %xmm6, %xmm10\n"
      "movaps %xmm6, %xmm11\n movaps %xmm6, %xmm12\n movaps %xmm6, %xmm13\n movaps %xmm6, %xmm14\n movaps %xmm6, %xmm15\n"
      "mov $9, %ecx\n cvtsi2sd %ecx, %xmm1\n"
      "call *%rax\n"
      "xor %eax, %eax\n"
      "cmp $101, %rbx\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "cmp $102, %rbp\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "cmp $103, %rdi\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "cmp $104, %rsi\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "cmp $105, %r12\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "cmp $106, %r13\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "cmp $107, %r14\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "cmp $108, %r15\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "mov $101, %ebx\n movq %rbx, %xmm0\n punpcklqdq %xmm0, %xmm0\n"
      "pcmpeqb %xmm0, %xmm6\n pcmpeqb %xmm0, %xmm7\n pcmpeqb %xmm0, %xmm8\n pcmpeqb %xmm0, %xmm9\n pcmpeqb %xmm0, %xmm10\n"
      "pcmpeqb %xmm0, %xmm11\n pcmpeqb %xmm0, %xmm12\n pcmpeqb %xmm0, %xmm13\n pcmpeqb %xmm0, %xmm14\n pcmpeqb %xmm0, %xmm15\n"
      "pand %xmm7, %xmm6\n pand %xmm8, %xmm6\n pand %xmm9, %xmm6\n pand %xmm10, %xmm6\n pand %xmm11, %xmm6\n"
      "pand %xmm12, %xmm6\n pand %xmm13, %xmm6\n pand %xmm14, %xmm6\n pand %xmm15, %xmm6\n"
      "pmovmskb %xmm6, %ecx\n xor $0xffff, %ecx\n setne %cl\n movzbl %cl, %ecx\n add %rcx, %rax\n"
      "movaps 32(%rsp), %xmm6\n movaps 48(%rsp), %xmm7\n movaps 64(%rsp), %xmm8\n movaps 80(%rsp), %xmm9\n"
      "movaps 96(%rsp), %xmm10\n movaps 112(%rsp), %xmm11\n movaps 128(%rsp), %xmm12\n movaps 144(%rsp), %xmm13\n"
      "movaps 160(%rsp), %xmm14\n movaps 176(%rsp), %xmm15\n"
      "add $200, %rsp\n"
      "pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rsi\n pop %rdi\n pop %rbx\n pop %rbp\n ret");
}
// A COM object is a pointer to a table of functions that take the object first.
typedef struct Obj Obj;
typedef struct {
  int (*query)(Obj *, const u64 *iid, void **out);
  u32 (*add_ref)(Obj *);
  u32 (*release)(Obj *);
  int (*invoke)(Obj *, int code, double d, S8 size, S16 rect, u64 *out);
} Table;
struct Obj { const Table *table; u64 refs; };
i64 f23_com(Obj *o) {
  void *other = 0;
  volatile u64 iid[2];
  u64 out = 0;
  iid[0] = 0x1122;
  iid[1] = 0x3344;
  if (o->table->query(o, (const u64 *)iid, &other) != 0 || other != o) return -1;
  if (o->table->add_ref(o) != 3) return -2;
  volatile int width = 640;
  S8 size = {width, 480};
  S16 rect = {77, 0};
  rect.val = (double)size.a;
  int hr = o->table->invoke(o, -4, rect.val, size, rect, &out);
  if (hr != (int)0x80004005) return -3;
  o->table->release(o);
  return (i64)out * 10 + o->table->release(o);
}
