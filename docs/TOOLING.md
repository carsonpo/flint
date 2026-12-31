# Find slow code

Use these commands in this sequence. First find the function that uses the most time. Then find out why.

## 1. Find the function

```bash
flint profile --svg flame.svg program.fl -- input.txt
```

The command builds and runs the program, then writes an interactive flame graph. If the program is short, the command runs it many times. It also prints the hot functions and the hot lines.

| Flag | Result |
|---|---|
| `--svg <file>` | Write a flame graph. |
| `--folded` | Print folded stacks for speedscope or `flamegraph.pl`. |
| `--duration <seconds>` | Set the sample time. Use an integer. |
| `-- <args>` | Give arguments to the program. |

If you get zero samples, give the program more work.

## 2. Find the cause

```bash
flint explain --perf program.fl dot
```

This does not run the program. It reports what the compiler did:

```text
dot:
  codegen: 0 B frame (frameless leaf), stack spills: 0 slots + 0 vals, 180 B code
  bounds:  4 static, 0 runtime-guarded
  loops (2):
    loop L8..L10: 18 insts (72 B, 6 bb)
      peak GPR pressure: 7/21; live across loop: [a.ptr, a.len, b.ptr, b.len, lanes, i]
      hazards: none
```

| Report | Meaning | What to do |
|---|---|---|
| `stack spills` is not 0 | The loop needs more registers than the CPU has. | Use fewer variables in the loop, or divide the loop. |
| `runtime-guarded` is not 0 | An index has a test in the source. | Use a pattern from [Bounds checks](BOUNDS.md). |
| `hazards` shows a call | A function in the loop is not inlined. | Add `@inline` to that function. |
| `peak GPR pressure: 7/21` | The loop uses 7 of 21 registers. | No action is necessary. |

x86-64 has fewer registers than ARM64. You can examine it from a Mac:

```bash
flint explain --perf --target x86_64-linux --simd avx2 program.fl dot
```

These commands need a file that has a `main` function.

## 3. Read the machine code

```bash
flint explain --asm --fn dot program.fl
```

```text
ldr q24, [x14, #0]
add x14, x5, x1, lsl #2
ldr q25, [x14, #0]
fmla.4s v16, v24, v25
```

To compare the build phases, add `--timings` to `flint build`.

## Audit safety

```bash
flint explain --assumptions program.fl
flint explain --bounds program.fl
flint explain --proof program.fl
```

- `--assumptions` counts proven, guarded and unsafe accesses.
- `--bounds` gives the line of each guarded access.
- `--proof` lists each proof. Refer to [Proofs](VERIFICATION.md).

## Use errors in a script

`flint check --json file.fl` prints a JSON array. Each item has a code, a message, positions and, if possible, a correction. This is part of one item:

```json
{
  "code": "F210",
  "severity": "error",
  "line": 1,
  "col": 24,
  "helps": ["add `with { Alloc }` to `fn make`, or wrap in `provide { Alloc } { ... }`"],
  "suggestion": {
    "applicability": "machine_applicable",
    "start_byte": 20,
    "end_byte": 20,
    "replacement": " with { Alloc }"
  }
}
```

If `applicability` is `machine_applicable`, a tool can put `replacement` between `start_byte` and `end_byte`. The exit code is 1 if there is an error.
