//! Find the few facts that contradict each other in a large list of linear facts.
//!
//! Each fact is `l <= 0` or `l == 0`. A contradiction is a sum `k_1 * l_1 + k_2 * l_2 + ..` in which
//! all atoms cancel and the constant is positive, with `k_i >= 0` for each `<=`. The simplex method
//! finds one in exact fractions. The solver in `lia` eliminates one atom after the other, which
//! makes too many facts if the list is long, so it gets only the facts that this module selects.

use super::lin::{Atom, LinExpr};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

const MAX_ROWS: usize = 96;
const MAX_STEPS: usize = 400;

/// An exact fraction. Each operation gives `None` if a number does not fit in 128 bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Q {
    n: i128,
    d: i128,
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a as i128
}

impl Q {
    const ZERO: Q = Q { n: 0, d: 1 };
    const ONE: Q = Q { n: 1, d: 1 };

    fn new(n: i128, d: i128) -> Option<Q> {
        if d == 1 {
            return Some(Q { n, d });
        }
        let g = gcd(n, d);
        let (n, d) = (n / g, d / g);
        if d < 0 { Some(Q { n: n.checked_neg()?, d: d.checked_neg()? }) } else { Some(Q { n, d }) }
    }

    fn mul(self, o: Q) -> Option<Q> {
        if self.n == 0 || o.n == 0 {
            return Some(Q::ZERO);
        }
        Q::new(self.n.checked_mul(o.n)?, self.d.checked_mul(o.d)?)
    }

    fn sub(self, o: Q) -> Option<Q> {
        if o.n == 0 {
            return Some(self);
        }
        if self.d == o.d {
            return Q::new(self.n.checked_sub(o.n)?, self.d);
        }
        let n = self.n.checked_mul(o.d)?.checked_sub(o.n.checked_mul(self.d)?)?;
        Q::new(n, self.d.checked_mul(o.d)?)
    }

    fn inv(self) -> Option<Q> {
        Q::new(self.d, self.n).filter(|_| self.n != 0)
    }

    fn sign(self) -> Ordering {
        self.n.cmp(&0)
    }

    fn approx(self) -> f64 {
        self.n as f64 / self.d as f64
    }
}

struct Column {
    fact: usize,
    constant: Q,
    /// `(row, coefficient)`, with one row for each atom.
    coeffs: Vec<(usize, Q)>,
    size: f64,
}

/// The positions of facts that contradict each other, or `None` if the facts have a common solution
/// in the fractions, or if the search is too long.
pub(crate) fn contradiction(facts: &[(bool, &LinExpr)]) -> Option<Vec<usize>> {
    let mut row_of: BTreeMap<&Atom, usize> = BTreeMap::new();
    let mut cols: Vec<Column> = Vec::new();
    for (fact, (is_eq, l)) in facts.iter().enumerate() {
        // A fact with a number that does not fit cannot be selected. The other facts can.
        let Some(constant) = l.constant.to_i128() else { continue };
        let Some(nums) = l.coeffs.values().map(|c| c.to_i128()).collect::<Option<Vec<i128>>>() else {
            continue;
        };
        let mut coeffs = Vec::with_capacity(nums.len());
        for (a, n) in l.coeffs.keys().zip(nums) {
            let next = row_of.len();
            coeffs.push((*row_of.entry(a).or_insert(next), Q { n, d: 1 }));
        }
        let constant = Q { n: constant, d: 1 };
        let size = coeffs.iter().fold(1.0f64, |m, (_, c)| m.max(c.approx().abs()));
        if *is_eq {
            let neg = |q: Q| Q { n: -q.n, d: q.d };
            let coeffs = coeffs.iter().map(|&(r, c)| (r, neg(c))).collect();
            cols.push(Column { fact, constant: neg(constant), coeffs, size });
        }
        cols.push(Column { fact, constant, coeffs, size });
    }
    let m = row_of.len();
    if m > MAX_ROWS {
        return None;
    }
    // Maximize the constant of the sum, with all atoms at 0. `inv` is the inverse of the basis, and
    // `price[r]` is the change of the constant for one unit of atom `r`. A basis column `None` has
    // no fact: it must stay at 0.
    let mut inv: Vec<Vec<Q>> = (0..m)
        .map(|r| (0..m).map(|c| if r == c { Q::ONE } else { Q::ZERO }).collect())
        .collect();
    let mut basis: Vec<Option<usize>> = vec![None; m];
    let mut price = vec![Q::ZERO; m];
    for step in 0..MAX_STEPS {
        // The best gain first. After some steps, the first gain, because that rule always ends.
        let mut enter: Option<(f64, usize)> = None;
        for (j, col) in cols.iter().enumerate() {
            let mut gain = col.constant;
            for &(r, c) in &col.coeffs {
                gain = gain.sub(price[r].mul(c)?)?;
            }
            if gain.sign() == Ordering::Greater {
                let g = gain.approx() / col.size;
                if enter.is_none_or(|(best, _)| g > best) {
                    enter = Some((g, j));
                }
                if step > MAX_STEPS / 4 {
                    break;
                }
            }
        }
        let (_, j) = enter?;
        let mut dir = vec![Q::ZERO; m];
        for &(k, c) in &cols[j].coeffs {
            for (r, d) in dir.iter_mut().enumerate() {
                *d = d.sub(inv[r][k].mul(Q { n: -c.n, d: c.d })?)?;
            }
        }
        let leave = (0..m)
            .filter(|&r| match basis[r] {
                None => dir[r].n != 0,
                Some(_) => dir[r].sign() == Ordering::Greater,
            })
            .min_by_key(|&r| basis[r].map_or(0, |b| b + 1));
        let Some(p) = leave else {
            // Nothing stops the gain: this column and the basis columns that grow with it.
            let mut used: BTreeSet<usize> = (0..m)
                .filter(|&r| dir[r].n != 0)
                .filter_map(|r| basis[r].map(|b| cols[b].fact))
                .collect();
            used.insert(cols[j].fact);
            return Some(used.into_iter().collect());
        };
        let f = dir[p].inv()?;
        for x in &mut inv[p] {
            *x = x.mul(f)?;
        }
        let pivot = inv[p].clone();
        for (r, row) in inv.iter_mut().enumerate() {
            if r != p && dir[r].n != 0 {
                for (x, y) in row.iter_mut().zip(&pivot) {
                    *x = x.sub(dir[r].mul(*y)?)?;
                }
            }
        }
        basis[p] = Some(j);
        price = vec![Q::ZERO; m];
        for (r, b) in basis.iter().enumerate() {
            let Some(b) = b else { continue };
            let c = cols[*b].constant;
            for (x, y) in price.iter_mut().zip(&inv[r]) {
                *x = x.sub(y.mul(Q { n: -c.n, d: c.d })?)?;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact(constant: i128, terms: &[(&str, i128)]) -> LinExpr {
        terms.iter().fold(LinExpr::from_const(constant), |l, (x, c)| {
            l.add(&LinExpr::from_atom(Atom::Var(x.to_string())).scale(*c))
        })
    }

    #[test]
    fn finds_only_the_facts_that_contradict() {
        // `x <= y`, `z <= 5`, `y <= 3`, `x >= 4`
        let facts = [
            fact(0, &[("x", 1), ("y", -1)]),
            fact(-5, &[("z", 1)]),
            fact(-3, &[("y", 1)]),
            fact(4, &[("x", -1)]),
        ];
        let all: Vec<(bool, &LinExpr)> = facts.iter().map(|l| (false, l)).collect();
        assert_eq!(contradiction(&all), Some(vec![0, 2, 3]));
        // `x >= 3` has a solution.
        let weaker = fact(3, &[("x", -1)]);
        assert_eq!(contradiction(&[all[0], all[1], all[2], (false, &weaker)]), None);
    }

    #[test]
    fn uses_an_equality_in_both_directions() {
        let eq = fact(-7, &[("x", 1)]);
        let (low, high) = (fact(-6, &[("x", 1)]), fact(8, &[("x", -1)]));
        assert_eq!(contradiction(&[(true, &eq), (false, &low)]), Some(vec![0, 1]));
        assert_eq!(contradiction(&[(true, &eq), (false, &high)]), Some(vec![0, 1]));
    }
}
