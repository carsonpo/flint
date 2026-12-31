# Proof checker arithmetic

When the Flint compiler proves that something is impossible, it writes the reason as a short calculation. A [second program](VERIFIED.md#can-you-trust-the-prover) does the calculation again. If the arithmetic in that program is wrong, it can accept a bad proof.

This module writes the primary calculations of the second program in Flint, and proves them. For numbers in its limits, the proof shows that a correct calculation is a sufficient reason.

The source is [`examples/verified_checker_arith.fl`](../examples/verified_checker_arith.fl). It is a copy of the method with limits on the size. It is not the program that you use. That program is in Rust, and it has tests.

<!-- figure: farkas -->

## What is proven

There are 16 theorems and 33 functions. In the tables, "solution" is a list of integers that agrees with all the conditions.

### The three reasons

| Theorem or function | What it means |
|---|---|
| `farkas_soundness` | If a solution exists, no correct list of multipliers gives a negative sum. |
| `check_farkas_i64` | The check returns 1 only if the multipliers are not negative, each unknown disappears, and the sum is negative. |
| `farkas_checker_refutes_feasible` | **If a solution exists, the check always returns 0.** It cannot accept a wrong proof of this type. |
| `eq_gcd_soundness`, `check_eq_gcd_i64` | If `g` divides each multiplier but not the total, no solution exists. For example, `4x + 6y = 7` has no solution, because 2 does not divide 7. |
| `cg_cut_floor_soundness`, `cg_cut_ceil_soundness`, `check_cg_cut_i64` | You can divide a condition by a number and round the limit. Each integer solution stays a solution. |
| `farkas_double_sum_swap` | If you add a table by rows or by columns, the sum is the same. |

This is the primary condition. The `requires` conditions tell that `x` is a solution:

```text
requires forall r in 0..m: (row_dot(a, x, r, n) <= b[r])
ensures result == 0
```

### Large integers

The second program uses integers of any size. It keeps each one as a list of 32-bit parts.

| Theorem or function | What it means |
|---|---|
| `bigint_add_mag_slice`, `bigint_sub_mag_slice` | Each part of the result, with its carry, is correct. This is for numbers with a maximum of 64 parts. |
| `bigint_add_mag3`, `bigint_sub_mag4` | The value of the full result is the exact sum or difference, for numbers with 3 parts and 4 parts. |
| `bigint_mul_by_limb_slice`, `bigint_mul_mag_2x2` | The product is exact. The first function multiplies a number of 64 parts by one part. The second multiplies two numbers of 2 parts. |
| `bigint_cmp_mag_slice`, `bigint_cmp_mag4` | The comparison is correct. |
| `bigint_norm_len`, `norm_trailing_zeros_preserve_val4` | If you remove the zeros at the start of a number, its value does not change. |
| `bigint_signed_add`, `_sub`, `_mul`, `_cmp`, `_neg` | The operations with a sign are exact. Zero has only one form. |
| `checker_div_rem_u64`, `checker_div_floor_pos_i64`, `checker_div_ceil_pos_i64` | Division is exact, and negative numbers round in the correct direction. |
| `checker_gcd_u64` | The result divides the two numbers. |

An earlier version of the compiler and of the second program had an incorrect rule for the division of negative numbers. The proof of `checker_div_floor_pos_i64` is about this type of error.

## Limits of the proof

| Quantity | Limit |
|---|---:|
| Unknowns, and conditions | 64 |
| Each multiplier, and each value in a solution | 10,000 |
| Each limit on the right side of a condition | 10⁹ |

## What the proofs do not cover

- **The Rust program.** No proof connects this module to the Rust code of the second program.
- **Larger numbers.** The Rust program has no limits on the size. The proofs have the limits in the table.
- **The largest common divisor.** The proof tells you that the result divides the two numbers. It does not tell you that no larger number does.
- **All the steps.** The second program has other rules, for example for `if`, for lists and for bits. They are not in this module.

## Do the proofs on your computer

```bash
flint explain --proof examples/verified_checker_arith.fl
```
