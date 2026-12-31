//! First-order logic terms and formulas for Flint's Weakest-Precondition VCG and `omega` solver.

#![allow(clippy::should_implement_trait)]

use crate::bigint::BigInt;
use std::collections::BTreeSet;
use std::fmt;

/// Logical term AST.
///
/// NOTE: Variant declaration order defines the derived `Ord`, which determines the
/// canonical ordering of `BTreeSet<UnfoldKey>` in recursive `spec fn` axiom unfolding.
/// Keep synchronized with `flint-check-proof`'s `Term` variant order:
/// `Int < Var < Add..Shr < Select < Len < Ite < RangeCount < RangeProd < Uninterp`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Term {
    Int(BigInt),
    Var(String),
    Add(Box<Term>, Box<Term>),
    Sub(Box<Term>, Box<Term>),
    Mul(Box<Term>, Box<Term>),
    Div(Box<Term>, Box<Term>),
    Mod(Box<Term>, Box<Term>),
    BitAnd(Box<Term>, Box<Term>),
    BitOr(Box<Term>, Box<Term>),
    BitXor(Box<Term>, Box<Term>),
    Shl(Box<Term>, Box<Term>),
    Shr(Box<Term>, Box<Term>),
    /// Symbolic element read `arr[idx]`.
    Select { arr: String, idx: Box<Term> },
    /// Symbolic slice length `arr.len` (always >= 0).
    Len(String),
    /// Conditional integer term `if cond { then_t } else { else_t }`.
    Ite { cond: Box<Formula>, then_t: Box<Term>, else_t: Box<Term> },
    /// Inductively defined byte-count over `arr[lo..hi]` matching `needle`:
    ///   - `lo >= hi => RangeCount(arr, n, lo, hi) = 0`
    ///   - `lo < hi  => RangeCount(arr, n, lo, hi) = RangeCount(arr, n, lo, hi-1) + Ite(Select(arr, hi-1) == n, 1, 0)`
    RangeCount {
        arr: String,
        needle: Box<Term>,
        lo: Box<Term>,
        hi: Box<Term>,
    },
    /// Inductively defined product over `arr[lo..hi]`:
    ///   - `lo >= hi => RangeProd(arr, lo, hi) = 1`
    ///   - `lo < hi  => RangeProd(arr, lo, hi) = RangeProd(arr, lo, hi-1) * Select(arr, hi-1)`
    RangeProd {
        arr: String,
        lo: Box<Term>,
        hi: Box<Term>,
    },
    /// Uninterpreted pure function application.
    Uninterp { name: String, args: Vec<Term> },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Formula {
    True,
    False,
    Eq(Term, Term),
    Ne(Term, Term),
    Lt(Term, Term),
    Le(Term, Term),
    Gt(Term, Term),
    Ge(Term, Term),
    Not(Box<Formula>),
    And(Vec<Formula>),
    Or(Vec<Formula>),
    Implies(Box<Formula>, Box<Formula>),
    /// Universal quantification over integer range `[lo, hi)`: `∀ var ∈ [lo, hi). body`.
    Forall {
        var: String,
        lo: Term,
        hi: Term,
        body: Box<Formula>,
    },
    /// Existential quantification over integer range `[lo, hi)`: `∃ var ∈ [lo, hi). body`.
    Exists {
        var: String,
        lo: Term,
        hi: Term,
        body: Box<Formula>,
    },
}

fn rename_uninterp_arr_tag(name: &str, old_arr: &str, new_arr: &str) -> String {
    let prefix = "__load_u64_le_";
    if let Some(rest) = name.strip_prefix(prefix) {
        if rest == old_arr {
            format!("{prefix}{new_arr}")
        } else {
            name.to_string()
        }
    } else if let Some(rest) = name.strip_prefix("__specfn:") {
        let mut parts = rest.split(':');
        if let Some(fn_name) = parts.next() {
            let mut out = format!("__specfn:{fn_name}");
            for arr_arg in parts {
                out.push(':');
                out.push_str(if arr_arg == old_arr { new_arr } else { arr_arg });
            }
            out
        } else {
            name.to_string()
        }
    } else {
        name.to_string()
    }
}

impl Term {
    pub fn int(v: i128) -> Self {
        Term::Int(BigInt::from_i128(v))
    }

    pub fn big(v: BigInt) -> Self {
        Term::Int(v)
    }

    pub fn from_u128(v: u128) -> Self {
        Term::Int(BigInt::from_u128(v))
    }

    pub fn var(s: impl Into<String>) -> Self {
        Term::Var(s.into())
    }

    pub fn add(a: Term, b: Term) -> Self {
        Term::Add(Box::new(a), Box::new(b))
    }

    pub fn sub(a: Term, b: Term) -> Self {
        Term::Sub(Box::new(a), Box::new(b))
    }

    pub fn mul(a: Term, b: Term) -> Self {
        Term::Mul(Box::new(a), Box::new(b))
    }

    pub fn div(a: Term, b: Term) -> Self {
        Term::Div(Box::new(a), Box::new(b))
    }

    pub fn rem(a: Term, b: Term) -> Self {
        Term::Mod(Box::new(a), Box::new(b))
    }

    pub fn bit_and(a: Term, b: Term) -> Self {
        Term::BitAnd(Box::new(a), Box::new(b))
    }

    pub fn bit_or(a: Term, b: Term) -> Self {
        Term::BitOr(Box::new(a), Box::new(b))
    }

    pub fn bit_xor(a: Term, b: Term) -> Self {
        Term::BitXor(Box::new(a), Box::new(b))
    }

    pub fn shl(a: Term, b: Term) -> Self {
        Term::Shl(Box::new(a), Box::new(b))
    }

    pub fn shr(a: Term, b: Term) -> Self {
        Term::Shr(Box::new(a), Box::new(b))
    }

    pub fn ite(c: Formula, t: Term, e: Term) -> Self {
        match c {
            Formula::True => t,
            Formula::False => e,
            _ if t == e => t,
            other => Term::Ite { cond: Box::new(other), then_t: Box::new(t), else_t: Box::new(e) },
        }
    }

    pub fn subst(&self, var: &str, repl: &Term) -> Term {
        match self {
            Term::Int(v) => Term::Int(v.clone()),
            Term::Var(n) => {
                if n == var {
                    repl.clone()
                } else {
                    Term::Var(n.clone())
                }
            }
            Term::Add(a, b) => Term::add(a.subst(var, repl), b.subst(var, repl)),
            Term::Sub(a, b) => Term::sub(a.subst(var, repl), b.subst(var, repl)),
            Term::Mul(a, b) => Term::mul(a.subst(var, repl), b.subst(var, repl)),
            Term::Div(a, b) => Term::div(a.subst(var, repl), b.subst(var, repl)),
            Term::Mod(a, b) => Term::rem(a.subst(var, repl), b.subst(var, repl)),
            Term::BitAnd(a, b) => Term::bit_and(a.subst(var, repl), b.subst(var, repl)),
            Term::BitOr(a, b) => Term::bit_or(a.subst(var, repl), b.subst(var, repl)),
            Term::BitXor(a, b) => Term::bit_xor(a.subst(var, repl), b.subst(var, repl)),
            Term::Shl(a, b) => Term::shl(a.subst(var, repl), b.subst(var, repl)),
            Term::Shr(a, b) => Term::shr(a.subst(var, repl), b.subst(var, repl)),
            Term::Select { arr, idx } => Term::Select {
                arr: arr.clone(),
                idx: Box::new(idx.subst(var, repl)),
            },
            Term::Len(arr) => Term::Len(arr.clone()),
            Term::Ite { cond, then_t, else_t } => Term::ite(
                cond.subst(var, repl),
                then_t.subst(var, repl),
                else_t.subst(var, repl),
            ),
            Term::RangeCount { arr, needle, lo, hi } => Term::RangeCount {
                arr: arr.clone(),
                needle: Box::new(needle.subst(var, repl)),
                lo: Box::new(lo.subst(var, repl)),
                hi: Box::new(hi.subst(var, repl)),
            },
            Term::RangeProd { arr, lo, hi } => Term::RangeProd {
                arr: arr.clone(),
                lo: Box::new(lo.subst(var, repl)),
                hi: Box::new(hi.subst(var, repl)),
            },
            Term::Uninterp { name, args } => Term::Uninterp {
                name: name.clone(),
                args: args.iter().map(|a| a.subst(var, repl)).collect(),
            },
        }
    }

    /// Rename slice/array symbol `old_arr` to `new_arr` (used for lemma slice instantiation and array havoc).
    pub fn subst_slice(&self, old_arr: &str, new_arr: &str) -> Term {
        match self {
            Term::Int(v) => Term::Int(v.clone()),
            Term::Var(n) => Term::Var(n.clone()),
            Term::Add(a, b) => Term::add(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::Sub(a, b) => Term::sub(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::Mul(a, b) => Term::mul(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::Div(a, b) => Term::div(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::Mod(a, b) => Term::rem(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::BitAnd(a, b) => Term::bit_and(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::BitOr(a, b) => Term::bit_or(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::BitXor(a, b) => Term::bit_xor(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::Shl(a, b) => Term::shl(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::Shr(a, b) => Term::shr(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Term::Select { arr, idx } => Term::Select {
                arr: if arr == old_arr { new_arr.to_string() } else { arr.clone() },
                idx: Box::new(idx.subst_slice(old_arr, new_arr)),
            },
            Term::Len(arr) => Term::Len(if arr == old_arr { new_arr.to_string() } else { arr.clone() }),
            Term::Ite { cond, then_t, else_t } => Term::ite(
                cond.subst_slice(old_arr, new_arr),
                then_t.subst_slice(old_arr, new_arr),
                else_t.subst_slice(old_arr, new_arr),
            ),
            Term::RangeCount { arr, needle, lo, hi } => Term::RangeCount {
                arr: if arr == old_arr { new_arr.to_string() } else { arr.clone() },
                needle: Box::new(needle.subst_slice(old_arr, new_arr)),
                lo: Box::new(lo.subst_slice(old_arr, new_arr)),
                hi: Box::new(hi.subst_slice(old_arr, new_arr)),
            },
            Term::RangeProd { arr, lo, hi } => Term::RangeProd {
                arr: if arr == old_arr { new_arr.to_string() } else { arr.clone() },
                lo: Box::new(lo.subst_slice(old_arr, new_arr)),
                hi: Box::new(hi.subst_slice(old_arr, new_arr)),
            },
            Term::Uninterp { name, args } => Term::Uninterp {
                name: rename_uninterp_arr_tag(name, old_arr, new_arr),
                args: args.iter().map(|a| a.subst_slice(old_arr, new_arr)).collect(),
            },
        }
    }

    /// McCarthy array-store WP substitution: replaces every `arr[j]` with `ite(j == idx, val, arr[j])`,
    /// updates `RangeCount` by exact McCarthy count delta, and fails closed on `RangeProd`
    /// (keeps old product only when `store_idx` is proven outside `[lo, hi)`, otherwise substitutes
    /// an unconstrained fresh array version `rp_fresh_arr`). Also renames any array-indexed
    /// `Uninterp` mentioning `target_arr` as defense-in-depth.
    pub fn subst_select(
        &self,
        target_arr: &str,
        store_idx: &Term,
        store_val: &Term,
        rp_fresh_arr: &str,
    ) -> Term {
        match self {
            Term::Int(v) => Term::Int(v.clone()),
            Term::Var(n) => Term::Var(n.clone()),
            Term::Add(a, b) => Term::add(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::Sub(a, b) => Term::sub(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::Mul(a, b) => Term::mul(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::Div(a, b) => Term::div(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::Mod(a, b) => Term::rem(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::BitAnd(a, b) => Term::bit_and(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::BitOr(a, b) => Term::bit_or(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::BitXor(a, b) => Term::bit_xor(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::Shl(a, b) => Term::shl(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::Shr(a, b) => Term::shr(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::Select { arr, idx } => {
                let idx2 = idx.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let orig = Term::Select { arr: arr.clone(), idx: Box::new(idx2.clone()) };
                if arr == target_arr {
                    if &idx2 == store_idx {
                        store_val.clone()
                    } else {
                        Term::ite(Formula::Eq(idx2, store_idx.clone()), store_val.clone(), orig)
                    }
                } else {
                    orig
                }
            }
            Term::Len(arr) => Term::Len(arr.clone()),
            Term::Ite { cond, then_t, else_t } => Term::ite(
                cond.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                then_t.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                else_t.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Term::RangeCount { arr, needle, lo, hi } => {
                let n2 = needle.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let lo2 = lo.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let hi2 = hi.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let base_rc = Term::RangeCount {
                    arr: arr.clone(),
                    needle: Box::new(n2.clone()),
                    lo: Box::new(lo2.clone()),
                    hi: Box::new(hi2.clone()),
                };
                if arr == target_arr {
                    let in_range = Formula::and(vec![
                        Formula::Le(lo2, store_idx.clone()),
                        Formula::Lt(store_idx.clone(), hi2),
                    ]);
                    let old_hit = Term::ite(
                        Formula::Eq(
                            Term::Select { arr: arr.clone(), idx: Box::new(store_idx.clone()) },
                            n2.clone(),
                        ),
                        Term::int(1),
                        Term::int(0),
                    );
                    let new_hit = Term::ite(
                        Formula::Eq(store_val.clone(), n2),
                        Term::int(1),
                        Term::int(0),
                    );
                    let updated = Term::add(Term::sub(base_rc.clone(), old_hit), new_hit);
                    Term::ite(in_range, updated, base_rc)
                } else {
                    base_rc
                }
            }
            Term::RangeProd { arr, lo, hi } => {
                let lo2 = lo.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let hi2 = hi.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let base_rp = Term::RangeProd {
                    arr: arr.clone(),
                    lo: Box::new(lo2.clone()),
                    hi: Box::new(hi2.clone()),
                };
                if arr == target_arr {
                    let in_range = Formula::and(vec![
                        Formula::Le(lo2.clone(), store_idx.clone()),
                        Formula::Lt(store_idx.clone(), hi2.clone()),
                    ]);
                    let havoc_rp = Term::RangeProd {
                        arr: rp_fresh_arr.to_string(),
                        lo: Box::new(lo2),
                        hi: Box::new(hi2),
                    };
                    Term::ite(in_range, havoc_rp, base_rp)
                } else {
                    base_rp
                }
            }
            Term::Uninterp { name, args } => Term::Uninterp {
                name: rename_uninterp_arr_tag(name, target_arr, rp_fresh_arr),
                args: args
                    .iter()
                    .map(|a| a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr))
                    .collect(),
            },
        }
    }

    /// Simultaneous McCarthy WP substitution for `target_arr.push(store_val)`:
    /// replaces `Len(target_arr)` with `Len(target_arr) + 1` and every `Select(target_arr, j)`
    /// with `ite(j' == Len(target_arr), store_val, Select(target_arr, j'))`.
    pub fn subst_push(&self, target_arr: &str, store_val: &Term) -> Term {
        match self {
            Term::Int(v) => Term::Int(v.clone()),
            Term::Var(n) => Term::Var(n.clone()),
            Term::Add(a, b) => Term::add(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::Sub(a, b) => Term::sub(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::Mul(a, b) => Term::mul(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::Div(a, b) => Term::div(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::Mod(a, b) => Term::rem(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::BitAnd(a, b) => Term::bit_and(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::BitOr(a, b) => Term::bit_or(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::BitXor(a, b) => Term::bit_xor(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::Shl(a, b) => Term::shl(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::Shr(a, b) => Term::shr(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Term::Len(arr) => {
                if arr == target_arr {
                    Term::add(Term::Len(arr.clone()), Term::int(1))
                } else {
                    Term::Len(arr.clone())
                }
            }
            Term::Select { arr, idx } => {
                let idx2 = idx.subst_push(target_arr, store_val);
                let orig = Term::Select { arr: arr.clone(), idx: Box::new(idx2.clone()) };
                if arr == target_arr {
                    let store_idx = Term::Len(arr.clone());
                    if idx2 == store_idx {
                        store_val.clone()
                    } else {
                        Term::ite(Formula::Eq(idx2, store_idx), store_val.clone(), orig)
                    }
                } else {
                    orig
                }
            }
            Term::Ite { cond, then_t, else_t } => Term::ite(
                cond.subst_push(target_arr, store_val),
                then_t.subst_push(target_arr, store_val),
                else_t.subst_push(target_arr, store_val),
            ),
            Term::RangeCount { arr, needle, lo, hi } => Term::RangeCount {
                arr: if arr == target_arr { format!("{arr}__push_havoc") } else { arr.clone() },
                needle: Box::new(needle.subst_push(target_arr, store_val)),
                lo: Box::new(lo.subst_push(target_arr, store_val)),
                hi: Box::new(hi.subst_push(target_arr, store_val)),
            },
            Term::RangeProd { arr, lo, hi } => Term::RangeProd {
                arr: if arr == target_arr { format!("{arr}__push_havoc") } else { arr.clone() },
                lo: Box::new(lo.subst_push(target_arr, store_val)),
                hi: Box::new(hi.subst_push(target_arr, store_val)),
            },
            Term::Uninterp { name, args } => {
                let stale = format!("{target_arr}__push_havoc");
                Term::Uninterp {
                    name: rename_uninterp_arr_tag(name, target_arr, &stale),
                    args: args.iter().map(|a| a.subst_push(target_arr, store_val)).collect(),
                }
            }
        }
    }

    /// Replace `Term::Len(target_arr)` with `repl_len` (used for `Buf::pop()`).
    pub fn subst_len(&self, target_arr: &str, repl_len: &Term) -> Term {
        match self {
            Term::Int(v) => Term::Int(v.clone()),
            Term::Var(n) => Term::Var(n.clone()),
            Term::Add(a, b) => Term::add(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::Sub(a, b) => Term::sub(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::Mul(a, b) => Term::mul(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::Div(a, b) => Term::div(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::Mod(a, b) => Term::rem(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::BitAnd(a, b) => Term::bit_and(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::BitOr(a, b) => Term::bit_or(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::BitXor(a, b) => Term::bit_xor(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::Shl(a, b) => Term::shl(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::Shr(a, b) => Term::shr(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Term::Len(arr) => {
                if arr == target_arr {
                    repl_len.clone()
                } else {
                    Term::Len(arr.clone())
                }
            }
            Term::Select { arr, idx } => Term::Select {
                arr: arr.clone(),
                idx: Box::new(idx.subst_len(target_arr, repl_len)),
            },
            Term::Ite { cond, then_t, else_t } => Term::ite(
                cond.subst_len(target_arr, repl_len),
                then_t.subst_len(target_arr, repl_len),
                else_t.subst_len(target_arr, repl_len),
            ),
            Term::RangeCount { arr, needle, lo, hi } => Term::RangeCount {
                arr: if arr == target_arr { format!("{arr}__len_havoc") } else { arr.clone() },
                needle: Box::new(needle.subst_len(target_arr, repl_len)),
                lo: Box::new(lo.subst_len(target_arr, repl_len)),
                hi: Box::new(hi.subst_len(target_arr, repl_len)),
            },
            Term::RangeProd { arr, lo, hi } => Term::RangeProd {
                arr: if arr == target_arr { format!("{arr}__len_havoc") } else { arr.clone() },
                lo: Box::new(lo.subst_len(target_arr, repl_len)),
                hi: Box::new(hi.subst_len(target_arr, repl_len)),
            },
            Term::Uninterp { name, args } => {
                let stale = format!("{target_arr}__len_havoc");
                Term::Uninterp {
                    name: rename_uninterp_arr_tag(name, target_arr, &stale),
                    args: args.iter().map(|a| a.subst_len(target_arr, repl_len)).collect(),
                }
            }
        }
    }

    pub fn collect_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Term::Int(_) | Term::Len(_) => {}
            Term::Var(n) => {
                out.insert(n.clone());
            }
            Term::Add(a, b)
            | Term::Sub(a, b)
            | Term::Mul(a, b)
            | Term::Div(a, b)
            | Term::Mod(a, b)
            | Term::BitAnd(a, b)
            | Term::BitOr(a, b)
            | Term::BitXor(a, b)
            | Term::Shl(a, b)
            | Term::Shr(a, b) => {
                a.collect_vars(out);
                b.collect_vars(out);
            }
            Term::Select { idx, .. } => idx.collect_vars(out),
            Term::Ite { cond, then_t, else_t } => {
                cond.collect_vars(out);
                then_t.collect_vars(out);
                else_t.collect_vars(out);
            }
            Term::RangeCount { needle, lo, hi, .. } => {
                needle.collect_vars(out);
                lo.collect_vars(out);
                hi.collect_vars(out);
            }
            Term::RangeProd { lo, hi, .. } => {
                lo.collect_vars(out);
                hi.collect_vars(out);
            }
            Term::Uninterp { args, .. } => {
                for a in args {
                    a.collect_vars(out);
                }
            }
        }
    }
}

impl Formula {
    pub fn and(items: Vec<Formula>) -> Self {
        let mut flat = Vec::new();
        for f in items {
            match f {
                Formula::True => {}
                Formula::False => return Formula::False,
                Formula::And(sub) => flat.extend(sub),
                other => flat.push(other),
            }
        }
        match flat.len() {
            0 => Formula::True,
            1 => flat.pop().unwrap(),
            _ => Formula::And(flat),
        }
    }

    pub fn or(items: Vec<Formula>) -> Self {
        let mut flat = Vec::new();
        for f in items {
            match f {
                Formula::False => {}
                Formula::True => return Formula::True,
                Formula::Or(sub) => flat.extend(sub),
                other => flat.push(other),
            }
        }
        match flat.len() {
            0 => Formula::False,
            1 => flat.pop().unwrap(),
            _ => Formula::Or(flat),
        }
    }

    pub fn implies(a: Formula, b: Formula) -> Self {
        match (&a, &b) {
            (Formula::False, _) | (_, Formula::True) => Formula::True,
            (Formula::True, _) => b,
            _ => Formula::Implies(Box::new(a), Box::new(b)),
        }
    }

    pub fn forall(var: impl Into<String>, lo: Term, hi: Term, body: Formula) -> Self {
        Formula::Forall {
            var: var.into(),
            lo,
            hi,
            body: Box::new(body),
        }
    }

    pub fn exists(var: impl Into<String>, lo: Term, hi: Term, body: Formula) -> Self {
        Formula::Exists {
            var: var.into(),
            lo,
            hi,
            body: Box::new(body),
        }
    }

    pub fn not(f: Formula) -> Self {
        match f {
            Formula::True => Formula::False,
            Formula::False => Formula::True,
            Formula::Not(inner) => *inner,
            Formula::Eq(a, b) => Formula::Ne(a, b),
            Formula::Ne(a, b) => Formula::Eq(a, b),
            Formula::Lt(a, b) => Formula::Ge(a, b),
            Formula::Le(a, b) => Formula::Gt(a, b),
            Formula::Gt(a, b) => Formula::Le(a, b),
            Formula::Ge(a, b) => Formula::Lt(a, b),
            Formula::Exists { var, lo, hi, body } => Formula::Forall {
                var,
                lo,
                hi,
                body: Box::new(Formula::not(*body)),
            },
            other => Formula::Not(Box::new(other)),
        }
    }

    pub fn subst(&self, var: &str, repl: &Term) -> Formula {
        match self {
            Formula::True => Formula::True,
            Formula::False => Formula::False,
            Formula::Eq(a, b) => Formula::Eq(a.subst(var, repl), b.subst(var, repl)),
            Formula::Ne(a, b) => Formula::Ne(a.subst(var, repl), b.subst(var, repl)),
            Formula::Lt(a, b) => Formula::Lt(a.subst(var, repl), b.subst(var, repl)),
            Formula::Le(a, b) => Formula::Le(a.subst(var, repl), b.subst(var, repl)),
            Formula::Gt(a, b) => Formula::Gt(a.subst(var, repl), b.subst(var, repl)),
            Formula::Ge(a, b) => Formula::Ge(a.subst(var, repl), b.subst(var, repl)),
            Formula::Not(f) => Formula::not(f.subst(var, repl)),
            Formula::And(fs) => Formula::and(fs.iter().map(|f| f.subst(var, repl)).collect()),
            Formula::Or(fs) => Formula::or(fs.iter().map(|f| f.subst(var, repl)).collect()),
            Formula::Implies(a, b) => Formula::implies(a.subst(var, repl), b.subst(var, repl)),
            Formula::Forall { var: bv, lo, hi, body } => {
                let lo2 = lo.subst(var, repl);
                let hi2 = hi.subst(var, repl);
                if bv == var {
                    Formula::Forall {
                        var: bv.clone(),
                        lo: lo2,
                        hi: hi2,
                        body: body.clone(),
                    }
                } else {
                    let mut repl_vars = BTreeSet::new();
                    repl.collect_vars(&mut repl_vars);
                    if repl_vars.contains(bv) {
                        let mut fresh = format!("{bv}__a");
                        let mut body_vars = BTreeSet::new();
                        body.collect_all_vars(&mut body_vars);
                        while repl_vars.contains(&fresh) || body_vars.contains(&fresh) || fresh == var {
                            fresh.push('a');
                        }
                        let renamed = body.subst(bv, &Term::var(&fresh));
                        Formula::Forall {
                            var: fresh,
                            lo: lo2,
                            hi: hi2,
                            body: Box::new(renamed.subst(var, repl)),
                        }
                    } else {
                        Formula::Forall {
                            var: bv.clone(),
                            lo: lo2,
                            hi: hi2,
                            body: Box::new(body.subst(var, repl)),
                        }
                    }
                }
            }
            Formula::Exists { var: bv, lo, hi, body } => {
                let lo2 = lo.subst(var, repl);
                let hi2 = hi.subst(var, repl);
                if bv == var {
                    Formula::Exists {
                        var: bv.clone(),
                        lo: lo2,
                        hi: hi2,
                        body: body.clone(),
                    }
                } else {
                    let mut repl_vars = BTreeSet::new();
                    repl.collect_vars(&mut repl_vars);
                    if repl_vars.contains(bv) {
                        let mut fresh = format!("{bv}__a");
                        let mut body_vars = BTreeSet::new();
                        body.collect_all_vars(&mut body_vars);
                        while repl_vars.contains(&fresh) || body_vars.contains(&fresh) || fresh == var {
                            fresh.push('a');
                        }
                        let renamed = body.subst(bv, &Term::var(&fresh));
                        Formula::Exists {
                            var: fresh,
                            lo: lo2,
                            hi: hi2,
                            body: Box::new(renamed.subst(var, repl)),
                        }
                    } else {
                        Formula::Exists {
                            var: bv.clone(),
                            lo: lo2,
                            hi: hi2,
                            body: Box::new(body.subst(var, repl)),
                        }
                    }
                }
            }
        }
    }

    pub fn subst_slice(&self, old_arr: &str, new_arr: &str) -> Formula {
        match self {
            Formula::True => Formula::True,
            Formula::False => Formula::False,
            Formula::Eq(a, b) => Formula::Eq(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Formula::Ne(a, b) => Formula::Ne(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Formula::Lt(a, b) => Formula::Lt(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Formula::Le(a, b) => Formula::Le(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Formula::Gt(a, b) => Formula::Gt(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Formula::Ge(a, b) => Formula::Ge(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr)),
            Formula::Not(f) => Formula::not(f.subst_slice(old_arr, new_arr)),
            Formula::And(fs) => Formula::and(fs.iter().map(|f| f.subst_slice(old_arr, new_arr)).collect()),
            Formula::Or(fs) => Formula::or(fs.iter().map(|f| f.subst_slice(old_arr, new_arr)).collect()),
            Formula::Implies(a, b) => {
                Formula::implies(a.subst_slice(old_arr, new_arr), b.subst_slice(old_arr, new_arr))
            }
            Formula::Forall { var, lo, hi, body } => Formula::Forall {
                var: var.clone(),
                lo: lo.subst_slice(old_arr, new_arr),
                hi: hi.subst_slice(old_arr, new_arr),
                body: Box::new(body.subst_slice(old_arr, new_arr)),
            },
            Formula::Exists { var, lo, hi, body } => Formula::Exists {
                var: var.clone(),
                lo: lo.subst_slice(old_arr, new_arr),
                hi: hi.subst_slice(old_arr, new_arr),
                body: Box::new(body.subst_slice(old_arr, new_arr)),
            },
        }
    }

    pub fn subst_select(
        &self,
        target_arr: &str,
        store_idx: &Term,
        store_val: &Term,
        rp_fresh_arr: &str,
    ) -> Formula {
        match self {
            Formula::True => Formula::True,
            Formula::False => Formula::False,
            Formula::Eq(a, b) => Formula::Eq(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Formula::Ne(a, b) => Formula::Ne(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Formula::Lt(a, b) => Formula::Lt(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Formula::Le(a, b) => Formula::Le(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Formula::Gt(a, b) => Formula::Gt(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Formula::Ge(a, b) => Formula::Ge(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Formula::Not(f) => Formula::not(f.subst_select(target_arr, store_idx, store_val, rp_fresh_arr)),
            Formula::And(fs) => Formula::and(
                fs.iter()
                    .map(|f| f.subst_select(target_arr, store_idx, store_val, rp_fresh_arr))
                    .collect(),
            ),
            Formula::Or(fs) => Formula::or(
                fs.iter()
                    .map(|f| f.subst_select(target_arr, store_idx, store_val, rp_fresh_arr))
                    .collect(),
            ),
            Formula::Implies(a, b) => Formula::implies(
                a.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
                b.subst_select(target_arr, store_idx, store_val, rp_fresh_arr),
            ),
            Formula::Forall { var, lo, hi, body } => {
                let lo2 = lo.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let hi2 = hi.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let mut free = BTreeSet::new();
                store_idx.collect_vars(&mut free);
                store_val.collect_vars(&mut free);
                if free.contains(var) {
                    let mut fresh = format!("{var}__s");
                    let mut body_vars = BTreeSet::new();
                    body.collect_all_vars(&mut body_vars);
                    while free.contains(&fresh) || body_vars.contains(&fresh) {
                        fresh.push('s');
                    }
                    let renamed = body.subst(var, &Term::var(&fresh));
                    Formula::Forall {
                        var: fresh,
                        lo: lo2,
                        hi: hi2,
                        body: Box::new(renamed.subst_select(target_arr, store_idx, store_val, rp_fresh_arr)),
                    }
                } else {
                    Formula::Forall {
                        var: var.clone(),
                        lo: lo2,
                        hi: hi2,
                        body: Box::new(body.subst_select(target_arr, store_idx, store_val, rp_fresh_arr)),
                    }
                }
            }
            Formula::Exists { var, lo, hi, body } => {
                let lo2 = lo.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let hi2 = hi.subst_select(target_arr, store_idx, store_val, rp_fresh_arr);
                let mut free = BTreeSet::new();
                store_idx.collect_vars(&mut free);
                store_val.collect_vars(&mut free);
                if free.contains(var) {
                    let mut fresh = format!("{var}__s");
                    let mut body_vars = BTreeSet::new();
                    body.collect_all_vars(&mut body_vars);
                    while free.contains(&fresh) || body_vars.contains(&fresh) {
                        fresh.push('s');
                    }
                    let renamed = body.subst(var, &Term::var(&fresh));
                    Formula::Exists {
                        var: fresh,
                        lo: lo2,
                        hi: hi2,
                        body: Box::new(renamed.subst_select(target_arr, store_idx, store_val, rp_fresh_arr)),
                    }
                } else {
                    Formula::Exists {
                        var: var.clone(),
                        lo: lo2,
                        hi: hi2,
                        body: Box::new(body.subst_select(target_arr, store_idx, store_val, rp_fresh_arr)),
                    }
                }
            }
        }
    }

    pub fn subst_push(&self, target_arr: &str, store_val: &Term) -> Formula {
        match self {
            Formula::True => Formula::True,
            Formula::False => Formula::False,
            Formula::Eq(a, b) => Formula::Eq(a.subst_push(target_arr, store_val), b.subst_push(target_arr, store_val)),
            Formula::Ne(a, b) => Formula::Ne(a.subst_push(target_arr, store_val), b.subst_push(target_arr, store_val)),
            Formula::Lt(a, b) => Formula::Lt(a.subst_push(target_arr, store_val), b.subst_push(target_arr, store_val)),
            Formula::Le(a, b) => Formula::Le(a.subst_push(target_arr, store_val), b.subst_push(target_arr, store_val)),
            Formula::Gt(a, b) => Formula::Gt(a.subst_push(target_arr, store_val), b.subst_push(target_arr, store_val)),
            Formula::Ge(a, b) => Formula::Ge(a.subst_push(target_arr, store_val), b.subst_push(target_arr, store_val)),
            Formula::Not(f) => Formula::not(f.subst_push(target_arr, store_val)),
            Formula::And(fs) => Formula::and(fs.iter().map(|f| f.subst_push(target_arr, store_val)).collect()),
            Formula::Or(fs) => Formula::or(fs.iter().map(|f| f.subst_push(target_arr, store_val)).collect()),
            Formula::Implies(a, b) => Formula::implies(
                a.subst_push(target_arr, store_val),
                b.subst_push(target_arr, store_val),
            ),
            Formula::Forall { var, lo, hi, body } => {
                let lo2 = lo.subst_push(target_arr, store_val);
                let hi2 = hi.subst_push(target_arr, store_val);
                let mut free = BTreeSet::new();
                store_val.collect_vars(&mut free);
                if free.contains(var) {
                    let mut fresh = format!("{var}__p");
                    let mut body_vars = BTreeSet::new();
                    body.collect_all_vars(&mut body_vars);
                    while free.contains(&fresh) || body_vars.contains(&fresh) {
                        fresh.push('p');
                    }
                    let renamed = body.subst(var, &Term::var(&fresh));
                    Formula::Forall {
                        var: fresh,
                        lo: lo2,
                        hi: hi2,
                        body: Box::new(renamed.subst_push(target_arr, store_val)),
                    }
                } else {
                    Formula::Forall {
                        var: var.clone(),
                        lo: lo2,
                        hi: hi2,
                        body: Box::new(body.subst_push(target_arr, store_val)),
                    }
                }
            }
            Formula::Exists { var, lo, hi, body } => {
                let lo2 = lo.subst_push(target_arr, store_val);
                let hi2 = hi.subst_push(target_arr, store_val);
                let mut free = BTreeSet::new();
                store_val.collect_vars(&mut free);
                if free.contains(var) {
                    let mut fresh = format!("{var}__p");
                    let mut body_vars = BTreeSet::new();
                    body.collect_all_vars(&mut body_vars);
                    while free.contains(&fresh) || body_vars.contains(&fresh) {
                        fresh.push('p');
                    }
                    let renamed = body.subst(var, &Term::var(&fresh));
                    Formula::Exists {
                        var: fresh,
                        lo: lo2,
                        hi: hi2,
                        body: Box::new(renamed.subst_push(target_arr, store_val)),
                    }
                } else {
                    Formula::Exists {
                        var: var.clone(),
                        lo: lo2,
                        hi: hi2,
                        body: Box::new(body.subst_push(target_arr, store_val)),
                    }
                }
            }
        }
    }

    pub fn subst_len(&self, target_arr: &str, repl_len: &Term) -> Formula {
        match self {
            Formula::True => Formula::True,
            Formula::False => Formula::False,
            Formula::Eq(a, b) => Formula::Eq(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Formula::Ne(a, b) => Formula::Ne(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Formula::Lt(a, b) => Formula::Lt(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Formula::Le(a, b) => Formula::Le(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Formula::Gt(a, b) => Formula::Gt(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Formula::Ge(a, b) => Formula::Ge(a.subst_len(target_arr, repl_len), b.subst_len(target_arr, repl_len)),
            Formula::Not(f) => Formula::not(f.subst_len(target_arr, repl_len)),
            Formula::And(fs) => Formula::and(fs.iter().map(|f| f.subst_len(target_arr, repl_len)).collect()),
            Formula::Or(fs) => Formula::or(fs.iter().map(|f| f.subst_len(target_arr, repl_len)).collect()),
            Formula::Implies(a, b) => Formula::implies(
                a.subst_len(target_arr, repl_len),
                b.subst_len(target_arr, repl_len),
            ),
            Formula::Forall { var, lo, hi, body } => Formula::Forall {
                var: var.clone(),
                lo: lo.subst_len(target_arr, repl_len),
                hi: hi.subst_len(target_arr, repl_len),
                body: Box::new(body.subst_len(target_arr, repl_len)),
            },
            Formula::Exists { var, lo, hi, body } => Formula::Exists {
                var: var.clone(),
                lo: lo.subst_len(target_arr, repl_len),
                hi: hi.subst_len(target_arr, repl_len),
                body: Box::new(body.subst_len(target_arr, repl_len)),
            },
        }
    }

    pub fn mentions_range_prod_slice(&self, target_arr: &str) -> bool {
        fn walk_t(t: &Term, target_arr: &str) -> bool {
            match t {
                Term::Int(_) | Term::Var(_) | Term::Len(_) => false,
                Term::Select { idx, .. } => walk_t(idx, target_arr),
                Term::Add(a, b)
                | Term::Sub(a, b)
                | Term::Mul(a, b)
                | Term::Div(a, b)
                | Term::Mod(a, b)
                | Term::BitAnd(a, b)
                | Term::BitOr(a, b)
                | Term::BitXor(a, b)
                | Term::Shl(a, b)
                | Term::Shr(a, b) => walk_t(a, target_arr) || walk_t(b, target_arr),
                Term::Ite { cond, then_t, else_t } => {
                    cond.mentions_range_prod_slice(target_arr)
                        || walk_t(then_t, target_arr)
                        || walk_t(else_t, target_arr)
                }
                Term::RangeCount { needle, lo, hi, .. } => {
                    walk_t(needle, target_arr) || walk_t(lo, target_arr) || walk_t(hi, target_arr)
                }
                Term::RangeProd { arr, lo, hi } => {
                    arr == target_arr || walk_t(lo, target_arr) || walk_t(hi, target_arr)
                }
                Term::Uninterp { args, .. } => args.iter().any(|a| walk_t(a, target_arr)),
            }
        }
        match self {
            Formula::True | Formula::False => false,
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => walk_t(a, target_arr) || walk_t(b, target_arr),
            Formula::Not(f) => f.mentions_range_prod_slice(target_arr),
            Formula::And(fs) | Formula::Or(fs) => {
                fs.iter().any(|f| f.mentions_range_prod_slice(target_arr))
            }
            Formula::Implies(a, b) => {
                a.mentions_range_prod_slice(target_arr) || b.mentions_range_prod_slice(target_arr)
            }
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => {
                walk_t(lo, target_arr)
                    || walk_t(hi, target_arr)
                    || body.mentions_range_prod_slice(target_arr)
            }
        }
    }

    pub fn mentions_specfn_or_range_slice(&self, target_arr: &str) -> bool {
        fn walk_t(t: &Term, target_arr: &str) -> bool {
            match t {
                Term::Int(_) | Term::Var(_) | Term::Len(_) => false,
                Term::Select { idx, .. } => walk_t(idx, target_arr),
                Term::Add(a, b)
                | Term::Sub(a, b)
                | Term::Mul(a, b)
                | Term::Div(a, b)
                | Term::Mod(a, b)
                | Term::BitAnd(a, b)
                | Term::BitOr(a, b)
                | Term::BitXor(a, b)
                | Term::Shl(a, b)
                | Term::Shr(a, b) => walk_t(a, target_arr) || walk_t(b, target_arr),
                Term::Ite { cond, then_t, else_t } => {
                    cond.mentions_specfn_or_range_slice(target_arr)
                        || walk_t(then_t, target_arr)
                        || walk_t(else_t, target_arr)
                }
                Term::RangeCount { arr, needle, lo, hi } => {
                    arr == target_arr
                        || walk_t(needle, target_arr)
                        || walk_t(lo, target_arr)
                        || walk_t(hi, target_arr)
                }
                Term::RangeProd { arr, lo, hi } => {
                    arr == target_arr || walk_t(lo, target_arr) || walk_t(hi, target_arr)
                }
                Term::Uninterp { name, args } => {
                    if let Some(rest) = name.strip_prefix("__specfn:") {
                        if rest.split(':').skip(1).any(|a| a == target_arr) {
                            return true;
                        }
                    }
                    args.iter().any(|a| walk_t(a, target_arr))
                }
            }
        }
        match self {
            Formula::True | Formula::False => false,
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => walk_t(a, target_arr) || walk_t(b, target_arr),
            Formula::Not(f) => f.mentions_specfn_or_range_slice(target_arr),
            Formula::And(fs) | Formula::Or(fs) => {
                fs.iter().any(|f| f.mentions_specfn_or_range_slice(target_arr))
            }
            Formula::Implies(a, b) => {
                a.mentions_specfn_or_range_slice(target_arr)
                    || b.mentions_specfn_or_range_slice(target_arr)
            }
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => {
                walk_t(lo, target_arr)
                    || walk_t(hi, target_arr)
                    || body.mentions_specfn_or_range_slice(target_arr)
            }
        }
    }

    pub fn collect_slices(&self, out: &mut BTreeSet<String>) {
        fn walk_t(t: &Term, out: &mut BTreeSet<String>) {
            match t {
                Term::Int(_) | Term::Var(_) => {}
                Term::Len(a) => {
                    out.insert(a.clone());
                }
                Term::Select { arr, idx } => {
                    out.insert(arr.clone());
                    walk_t(idx, out);
                }
                Term::Add(a, b)
                | Term::Sub(a, b)
                | Term::Mul(a, b)
                | Term::Div(a, b)
                | Term::Mod(a, b)
                | Term::BitAnd(a, b)
                | Term::BitOr(a, b)
                | Term::BitXor(a, b)
                | Term::Shl(a, b)
                | Term::Shr(a, b) => {
                    walk_t(a, out);
                    walk_t(b, out);
                }
                Term::Ite { cond, then_t, else_t } => {
                    cond.collect_slices(out);
                    walk_t(then_t, out);
                    walk_t(else_t, out);
                }
                Term::RangeCount { arr, needle, lo, hi } => {
                    out.insert(arr.clone());
                    walk_t(needle, out);
                    walk_t(lo, out);
                    walk_t(hi, out);
                }
                Term::RangeProd { arr, lo, hi } => {
                    out.insert(arr.clone());
                    walk_t(lo, out);
                    walk_t(hi, out);
                }
                Term::Uninterp { name, args } => {
                    if let Some(rest) = name.strip_prefix("__load_u64_le_") {
                        out.insert(rest.to_string());
                    } else if let Some(rest) = name.strip_prefix("__specfn:") {
                        for arr_arg in rest.split(':').skip(1) {
                            out.insert(arr_arg.to_string());
                        }
                    }
                    for a in args {
                        walk_t(a, out);
                    }
                }
            }
        }
        match self {
            Formula::True | Formula::False => {}
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => {
                walk_t(a, out);
                walk_t(b, out);
            }
            Formula::Not(f) => f.collect_slices(out),
            Formula::And(fs) | Formula::Or(fs) => {
                for f in fs {
                    f.collect_slices(out);
                }
            }
            Formula::Implies(a, b) => {
                a.collect_slices(out);
                b.collect_slices(out);
            }
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => {
                walk_t(lo, out);
                walk_t(hi, out);
                body.collect_slices(out);
            }
        }
    }

    pub fn mentions_specfn_slice(&self, target_arr: &str) -> bool {
        fn walk_t(t: &Term, target_arr: &str) -> bool {
            match t {
                Term::Int(_) | Term::Var(_) | Term::Len(_) => false,
                Term::Select { idx, .. } => walk_t(idx, target_arr),
                Term::Add(a, b)
                | Term::Sub(a, b)
                | Term::Mul(a, b)
                | Term::Div(a, b)
                | Term::Mod(a, b)
                | Term::BitAnd(a, b)
                | Term::BitOr(a, b)
                | Term::BitXor(a, b)
                | Term::Shl(a, b)
                | Term::Shr(a, b) => walk_t(a, target_arr) || walk_t(b, target_arr),
                Term::Ite { cond, then_t, else_t } => {
                    cond.mentions_specfn_slice(target_arr)
                        || walk_t(then_t, target_arr)
                        || walk_t(else_t, target_arr)
                }
                Term::RangeCount { needle, lo, hi, .. } => {
                    walk_t(needle, target_arr) || walk_t(lo, target_arr) || walk_t(hi, target_arr)
                }
                Term::RangeProd { lo, hi, .. } => {
                    walk_t(lo, target_arr) || walk_t(hi, target_arr)
                }
                Term::Uninterp { name, args } => {
                    if let Some(rest) = name.strip_prefix("__specfn:") {
                        if rest.split(':').skip(1).any(|a| a == target_arr) {
                            return true;
                        }
                    }
                    args.iter().any(|a| walk_t(a, target_arr))
                }
            }
        }
        match self {
            Formula::True | Formula::False => false,
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => walk_t(a, target_arr) || walk_t(b, target_arr),
            Formula::Not(f) => f.mentions_specfn_slice(target_arr),
            Formula::And(fs) | Formula::Or(fs) => {
                fs.iter().any(|f| f.mentions_specfn_slice(target_arr))
            }
            Formula::Implies(a, b) => {
                a.mentions_specfn_slice(target_arr) || b.mentions_specfn_slice(target_arr)
            }
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => {
                walk_t(lo, target_arr)
                    || walk_t(hi, target_arr)
                    || body.mentions_specfn_slice(target_arr)
            }
        }
    }

    pub fn collect_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Formula::True | Formula::False => {}
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => {
                a.collect_vars(out);
                b.collect_vars(out);
            }
            Formula::Not(f) => f.collect_vars(out),
            Formula::And(fs) | Formula::Or(fs) => {
                for f in fs {
                    f.collect_vars(out);
                }
            }
            Formula::Implies(a, b) => {
                a.collect_vars(out);
                b.collect_vars(out);
            }
            Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => {
                lo.collect_vars(out);
                hi.collect_vars(out);
                let mut inner = BTreeSet::new();
                body.collect_vars(&mut inner);
                inner.remove(var);
                out.extend(inner);
            }
        }
    }

    /// Collect ALL variable names occurring free OR bound (for Skolem/alpha-renaming freshness).
    pub fn collect_all_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Formula::True | Formula::False => {}
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => {
                a.collect_vars(out);
                b.collect_vars(out);
            }
            Formula::Not(f) => f.collect_all_vars(out),
            Formula::And(fs) | Formula::Or(fs) => {
                for f in fs {
                    f.collect_all_vars(out);
                }
            }
            Formula::Implies(a, b) => {
                a.collect_all_vars(out);
                b.collect_all_vars(out);
            }
            Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => {
                out.insert(var.clone());
                lo.collect_vars(out);
                hi.collect_vars(out);
                body.collect_all_vars(out);
            }
        }
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Term::Int(v) => write!(f, "{v}"),
            Term::Var(n) => write!(f, "{n}"),
            Term::Add(a, b) => write!(f, "({a} + {b})"),
            Term::Sub(a, b) => write!(f, "({a} - {b})"),
            Term::Mul(a, b) => write!(f, "({a} * {b})"),
            Term::Div(a, b) => write!(f, "({a} / {b})"),
            Term::Mod(a, b) => write!(f, "({a} % {b})"),
            Term::BitAnd(a, b) => write!(f, "({a} & {b})"),
            Term::BitOr(a, b) => write!(f, "({a} | {b})"),
            Term::BitXor(a, b) => write!(f, "({a} ^ {b})"),
            Term::Shl(a, b) => write!(f, "({a} << {b})"),
            Term::Shr(a, b) => write!(f, "({a} >> {b})"),
            Term::Select { arr, idx } => write!(f, "{arr}[{idx}]"),
            Term::Len(arr) => write!(f, "{arr}.len"),
            Term::Ite { cond, then_t, else_t } => write!(f, "(if {cond} then {then_t} else {else_t})"),
            Term::RangeCount { arr, needle, lo, hi } => {
                write!(f, "count({arr}[{lo}..{hi}], {needle})")
            }
            Term::RangeProd { arr, lo, hi } => {
                write!(f, "prod({arr}[{lo}..{hi}])")
            }
            Term::Uninterp { name, args } => {
                write!(f, "{name}(")?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{a}")?;
                }
                write!(f, ")")
            }
        }
    }
}

impl fmt::Display for Formula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Formula::True => write!(f, "true"),
            Formula::False => write!(f, "false"),
            Formula::Eq(a, b) => write!(f, "{a} == {b}"),
            Formula::Ne(a, b) => write!(f, "{a} != {b}"),
            Formula::Lt(a, b) => write!(f, "{a} < {b}"),
            Formula::Le(a, b) => write!(f, "{a} <= {b}"),
            Formula::Gt(a, b) => write!(f, "{a} > {b}"),
            Formula::Ge(a, b) => write!(f, "{a} >= {b}"),
            Formula::Not(a) => write!(f, "!({a})"),
            Formula::And(fs) => {
                for (i, sub) in fs.iter().enumerate() {
                    if i > 0 {
                        write!(f, " && ")?;
                    }
                    write!(f, "({sub})")?;
                }
                Ok(())
            }
            Formula::Or(fs) => {
                for (i, sub) in fs.iter().enumerate() {
                    if i > 0 {
                        write!(f, " || ")?;
                    }
                    write!(f, "({sub})")?;
                }
                Ok(())
            }
            Formula::Implies(a, b) => write!(f, "({a}) => ({b})"),
            Formula::Forall { var, lo, hi, body } => {
                write!(f, "forall {var} in {lo}..{hi}: ({body})")
            }
            Formula::Exists { var, lo, hi, body } => {
                write!(f, "exists {var} in {lo}..{hi}: ({body})")
            }
        }
    }
}
