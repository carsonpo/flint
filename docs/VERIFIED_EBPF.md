# eBPF programs

Linux can run small programs in its kernel. This system is eBPF. Before a program runs, a verifier examines it. If the verifier makes an error, a program from a user can read or write kernel memory. This occurred in Linux, for example in CVE-2020-8835 and CVE-2023-2163.

This example is a small verifier with proofs, and a function that runs the accepted programs. The proof connects the two: **an accepted program runs to its end, and each load and store is in the packet.**

It has 14 instructions and one memory area, the packet. It is not the Linux verifier, and it cannot replace it. The source is [`examples/verified_ebpf_verifier.fl`](../examples/verified_ebpf_verifier.fl).

<!-- figure: ebpf-range -->

## How it operates

The verifier does not run the program. For each instruction, it records what each of the 11 registers can contain:

- **No value.** The program did not write the register.
- **A number,** with a minimum and a maximum.
- **A pointer** to the packet, with a minimum and a maximum position.

A branch makes the range smaller. When two paths join, the range becomes larger, so that it contains the values from both.

## What is proven

There are 27 theorems and 111 functions. Most of the functions are small parts of the primary ones.

### Examine a program, then run it

| Function | What it means |
|---|---|
| `ebpf_verify_and_run` | **If the verifier accepts the program, the program runs to an `exit` instruction.** It does not use more steps than it has instructions. At the end, `r0` has a value, and the value is in the range that the verifier recorded. |
| `ebpf_exec_load_pkt`, `ebpf_exec_store_pkt` | Each load and store is in the packet. The functions do not examine the position when they run, because the proof shows that it is correct. |
| `ebpf_exec_op_…` and `ebpf_exec_group_…` | Each instruction uses only registers that have a value, and keeps each register in its range. |
| `ebpf_init_regs` | At the start, `r1` is a pointer to the packet, and the other registers have no value. |

This is a part of the condition. `run_meta[0]` is the last instruction, and `run_meta[1]` is the number of steps:

```text
ensures (result == 1) => (
  opcodes[run_meta[0]] == 14
  && run_meta[1] >= 1 && run_meta[1] <= opcodes.len
```

### An accepted program

| Function | What it means |
|---|---|
| `ebpf_verify_program`, memory | Each load and store that the program can get to is in the packet. |
| `ebpf_verify_program`, registers | No instruction reads a register that has no value. |
| `ebpf_verify_program`, pointers | Addition and subtraction do not make a pointer go past the limits of `u64`. |
| `ebpf_verify_program`, each next step | The ranges at the next instruction contain all the results of this instruction. This is for each instruction and each side of a branch. |
| `ebpf_verify_cfg` and its parts | All instructions, registers and jumps are valid. All jumps go forward. A program has a maximum of 4,096 instructions. |

### The rules for the ranges

| Theorem | What it means |
|---|---|
| `ebpf_dag_step_decreases` | Each step goes nearer to the end, so the program stops. |
| `ebpf_add64_sound`, `ebpf_sub64_sound`, `ebpf_alu32_zext_sound` | The calculated range contains the real result. |
| `ebpf_join_sound` | When two paths join, the range contains the values from both paths. |
| `ebpf_refine_lt_taken_sound`, `ebpf_refine_lt_fallthrough_sound` | The range on each side of a branch is correct. |
| `ebpf_concrete_entry_conforms` | At the start, the registers are in their ranges. |
| `ebpf_concrete_step_…_preserves_table` (11 theorems) | If the registers are in their ranges before a step, they are in their ranges after it. There is one theorem for each type of instruction. |
| `ebpf_concrete_step_reads_init` | An instruction reads only registers that have a value. |
| `ebpf_mem_access_concrete_safe`, `ebpf_concrete_mem_step_safe` | Each byte of an accepted load or store is in the packet. |
| `ebpf_concrete_ptr_alu_no_wrap` | Pointer arithmetic does not go past the limits of `u64`. |

## Test with random programs

We made 3,000,000 random programs. The verifier accepted 188,677 of them. We ran each accepted program 40 times with different packet data, and examined each instruction. No program read or wrote outside the packet, and no program used a register without a value.

A second test compares the results. We wrote the 14 instructions again in Python and ran 8,000 programs with four packets each. For all 7,960 accepted runs, the two gave the same value in `r0`, the same number of steps and the same packet.

Then we put an error in the verifier. The first test found programs that broke the rules.

## What the proofs do not cover

- **The value of a result.** The proof is about memory and ranges. It does not tell you that `add` gives the correct sum, or that a load returns the correct bytes. The random programs examine this.
- **The rest of eBPF.** There are no maps, no stack, no helper functions, no calls and no loops.
- **Real eBPF files.** The input is five lists: operation, two registers, offset and number. The verifier does not read the Linux format.
- **Good programs that it rejects.** The proof does not tell you that the verifier accepts each safe program.

## Do the proofs on your computer

```bash
flint explain --proof examples/verified_ebpf_verifier.fl
flint build examples/verified_ebpf_verifier.fl -o ebpf && ./ebpf
```

The program examines two good programs and eight attacks. It prints `1` two times, and then `0` eight times.
