//! Exact arbitrary-precision signed integer (`BigInt`, zero external dependencies)
//! for Flint's formal verification kernel (`flint-proof`).
//!
//! Canonical representation invariant:
//! - Any value fitting in `i128` (`i128::MIN..=i128::MAX`) MUST be stored as `BigInt::Small(v)`.
//! - `BigInt::Big(Box<BigParts>)` is ONLY used when the value is strictly outside `i128`,
//!   with `limbs` stored little-endian in base `2^32` and NO trailing `0` limbs.
//!
//! This guarantees `PartialEq`, `Eq`, and `Hash` are exact structural equality on integers,
//! while keeping 99.99%+ of LIA/Farkas arithmetic completely stack-resident with zero heap allocations.

use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct BigParts {
    neg: bool,
    limbs: Vec<u32>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum BigInt {
    Small(i128),
    Big(Box<BigParts>),
}

#[inline]
fn u128_gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn i128_to_limbs(v: i128) -> (bool, Vec<u32>) {
    if v == 0 {
        return (false, Vec::new());
    }
    let neg = v < 0;
    let mut mag = v.unsigned_abs();
    let mut limbs = Vec::with_capacity(4);
    while mag > 0 {
        limbs.push((mag & 0xFFFF_FFFF) as u32);
        mag >>= 32;
    }
    (neg, limbs)
}

impl BigInt {
    #[inline]
    pub fn zero() -> Self {
        Self::Small(0)
    }

    #[inline]
    pub fn one() -> Self {
        Self::Small(1)
    }

    #[inline]
    pub fn from_i128(v: i128) -> Self {
        Self::Small(v)
    }

    #[inline]
    pub fn from_u128(v: u128) -> Self {
        if let Ok(s) = i128::try_from(v) {
            Self::Small(s)
        } else {
            let mut m = v;
            let mut limbs = Vec::with_capacity(4);
            while m > 0 {
                limbs.push((m & 0xFFFF_FFFF) as u32);
                m >>= 32;
            }
            Self::Big(Box::new(BigParts { neg: false, limbs }))
        }
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        Self::Small(v as i128)
    }

    #[inline]
    pub fn from_usize(v: usize) -> Self {
        Self::Small(v as i128)
    }

    #[inline]
    pub fn u128_max() -> Self {
        Self::from_u128(u128::MAX)
    }

    #[inline]
    pub fn i128_min() -> Self {
        Self::Small(i128::MIN)
    }

    #[inline]
    pub fn i128_max() -> Self {
        Self::Small(i128::MAX)
    }

    #[inline]
    pub fn u64_max() -> Self {
        Self::Small(u64::MAX as i128)
    }

    pub fn pow2(n: u32) -> Self {
        if n < 127 {
            return Self::Small(1i128 << n);
        }
        let word = (n / 32) as usize;
        let bit = n % 32;
        let mut limbs = vec![0u32; word + 1];
        limbs[word] = 1u32 << bit;
        Self::from_parts(false, limbs)
    }

    fn from_parts(neg: bool, mut limbs: Vec<u32>) -> Self {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        if limbs.is_empty() {
            return Self::Small(0);
        }
        if limbs.len() <= 4 {
            let mut mag = 0u128;
            for (i, &w) in limbs.iter().enumerate() {
                mag |= (w as u128) << (32 * i);
            }
            if !neg {
                if let Ok(s) = i128::try_from(mag) {
                    return Self::Small(s);
                }
            } else if mag == (i128::MAX as u128) + 1 {
                return Self::Small(i128::MIN);
            } else if let Ok(s) = i128::try_from(mag) {
                return Self::Small(-s);
            }
        }
        Self::Big(Box::new(BigParts { neg, limbs }))
    }

    fn as_parts(&self) -> (bool, Vec<u32>) {
        match self {
            Self::Small(v) => i128_to_limbs(*v),
            Self::Big(b) => (b.neg, b.limbs.clone()),
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        matches!(self, Self::Small(0))
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        matches!(self, Self::Small(1))
    }

    #[inline]
    pub fn is_neg_one(&self) -> bool {
        matches!(self, Self::Small(-1))
    }

    #[inline]
    pub fn is_pos(&self) -> bool {
        match self {
            Self::Small(v) => *v > 0,
            Self::Big(b) => !b.neg,
        }
    }

    #[inline]
    pub fn is_neg(&self) -> bool {
        match self {
            Self::Small(v) => *v < 0,
            Self::Big(b) => b.neg,
        }
    }

    fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
        if a.len() != b.len() {
            return a.len().cmp(&b.len());
        }
        for i in (0..a.len()).rev() {
            if a[i] != b[i] {
                return a[i].cmp(&b[i]);
            }
        }
        Ordering::Equal
    }

    fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let av = *a.get(i).unwrap_or(&0) as u64;
            let bv = *b.get(i).unwrap_or(&0) as u64;
            let s = av + bv + carry;
            out.push((s & 0xFFFF_FFFF) as u32);
            carry = s >> 32;
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        out
    }

    fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0i64;
        for (i, &av) in a.iter().enumerate() {
            let bv = *b.get(i).unwrap_or(&0) as i64;
            let mut d = av as i64 - bv - borrow;
            if d < 0 {
                d += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u32);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    #[inline]
    pub fn abs(&self) -> Self {
        match self {
            Self::Small(v) => {
                if let Some(a) = v.checked_abs() {
                    Self::Small(a)
                } else {
                    Self::from_u128(v.unsigned_abs())
                }
            }
            Self::Big(b) => {
                if !b.neg {
                    self.clone()
                } else {
                    Self::from_parts(false, b.limbs.clone())
                }
            }
        }
    }

    #[inline]
    pub fn neg_val(&self) -> Self {
        match self {
            Self::Small(v) => {
                if let Some(n) = v.checked_neg() {
                    Self::Small(n)
                } else {
                    Self::from_u128(v.unsigned_abs())
                }
            }
            Self::Big(b) => Self::from_parts(!b.neg, b.limbs.clone()),
        }
    }

    #[inline]
    pub fn add(&self, other: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            if let Some(s) = a.checked_add(*b) {
                return Self::Small(s);
            }
        }
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let (aneg, alimbs) = self.as_parts();
        let (bneg, blimbs) = other.as_parts();
        if aneg == bneg {
            Self::from_parts(aneg, Self::add_mag(&alimbs, &blimbs))
        } else {
            match Self::cmp_mag(&alimbs, &blimbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self::from_parts(aneg, Self::sub_mag(&alimbs, &blimbs)),
                Ordering::Less => Self::from_parts(bneg, Self::sub_mag(&blimbs, &alimbs)),
            }
        }
    }

    #[inline]
    pub fn sub(&self, other: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            if let Some(d) = a.checked_sub(*b) {
                return Self::Small(d);
            }
        }
        self.add(&other.neg_val())
    }

    #[inline]
    pub fn mul(&self, other: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            if let Some(p) = a.checked_mul(*b) {
                return Self::Small(p);
            }
        }
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let (aneg, alimbs) = self.as_parts();
        let (bneg, blimbs) = other.as_parts();
        let mut out = vec![0u32; alimbs.len() + blimbs.len()];
        for i in 0..alimbs.len() {
            let mut carry = 0u64;
            let av = alimbs[i] as u64;
            for j in 0..blimbs.len() {
                let prod = av * (blimbs[j] as u64) + (out[i + j] as u64) + carry;
                out[i + j] = (prod & 0xFFFF_FFFF) as u32;
                carry = prod >> 32;
            }
            out[i + blimbs.len()] = carry as u32;
        }
        Self::from_parts(aneg ^ bneg, out)
    }

    fn div_rem_mag(n: &[u32], d: &[u32]) -> (Vec<u32>, Vec<u32>) {
        debug_assert!(!d.is_empty());
        if n.is_empty() || Self::cmp_mag(n, d) == Ordering::Less {
            return (Vec::new(), n.to_vec());
        }
        let mut q = Vec::new();
        let mut rem = Vec::new();
        for bit in (0..n.len() * 32).rev() {
            let mut c = ((n[bit / 32] >> (bit % 32)) & 1) as u64;
            for w in &mut rem {
                let v = ((*w as u64) << 1) | c;
                *w = v as u32;
                c = v >> 32;
            }
            if c > 0 {
                rem.push(c as u32);
            }
            while rem.last() == Some(&0) {
                rem.pop();
            }
            if Self::cmp_mag(&rem, d) != Ordering::Less {
                rem = Self::sub_mag(&rem, d);
                let (wi, bi) = (bit / 32, bit % 32);
                if q.len() <= wi {
                    q.resize(wi + 1, 0);
                }
                q[wi] |= 1u32 << bi;
            }
        }
        while q.last() == Some(&0) {
            q.pop();
        }
        (q, rem)
    }

    #[inline]
    pub fn div_rem_pos(&self, d: &Self) -> (Self, Self) {
        assert!(d.is_pos(), "BigInt::div_rem_pos requires positive divisor");
        if let (Self::Small(a), Self::Small(b)) = (self, d) {
            let q = a.div_euclid(*b);
            let r = a.rem_euclid(*b);
            return (Self::Small(q), Self::Small(r));
        }
        let (aneg, alimbs) = self.as_parts();
        let (_, dlimbs) = d.as_parts();
        let (q_limbs, r_limbs) = Self::div_rem_mag(&alimbs, &dlimbs);
        let q = Self::from_parts(false, q_limbs);
        let r = Self::from_parts(false, r_limbs);
        if aneg {
            if r.is_zero() {
                (q.neg_val(), Self::zero())
            } else {
                (q.add(&Self::one()).neg_val(), d.sub(&r))
            }
        } else {
            (q, r)
        }
    }

    #[inline]
    pub fn div_floor_pos(&self, d: &Self) -> Self {
        self.div_rem_pos(d).0
    }

    #[inline]
    pub fn div_ceil_pos(&self, d: &Self) -> Self {
        let (q, r) = self.div_rem_pos(d);
        if r.is_zero() {
            q
        } else {
            q.add(&Self::one())
        }
    }

    #[inline]
    pub fn div_exact(&self, d: &Self) -> Option<Self> {
        if d.is_zero() {
            return None;
        }
        if let (Self::Small(a), Self::Small(b)) = (self, d) {
            if *a == i128::MIN && *b == -1 {
                return Some(Self::from_u128(a.unsigned_abs()));
            }
            if *a % *b == 0 {
                return Some(Self::Small(*a / *b));
            }
            return None;
        }
        if self.is_zero() {
            return Some(Self::zero());
        }
        let (aneg, alimbs) = self.as_parts();
        let (dneg, dlimbs) = d.as_parts();
        let (q_limbs, r_limbs) = Self::div_rem_mag(&alimbs, &dlimbs);
        if !r_limbs.is_empty() {
            return None;
        }
        Some(Self::from_parts(aneg ^ dneg, q_limbs))
    }

    #[inline]
    pub fn div_trunc(&self, d: &Self) -> Option<Self> {
        if d.is_zero() {
            return None;
        }
        if let (Self::Small(a), Self::Small(b)) = (self, d) {
            if *a == i128::MIN && *b == -1 {
                return Some(Self::from_u128(a.unsigned_abs()));
            }
            return Some(Self::Small(*a / *b));
        }
        let (aneg, alimbs) = self.as_parts();
        let (dneg, dlimbs) = d.as_parts();
        let (q_limbs, _) = Self::div_rem_mag(&alimbs, &dlimbs);
        Some(Self::from_parts(aneg ^ dneg, q_limbs))
    }

    #[inline]
    pub fn rem_trunc(&self, d: &Self) -> Option<Self> {
        if d.is_zero() {
            return None;
        }
        if let (Self::Small(a), Self::Small(b)) = (self, d) {
            if *a == i128::MIN && *b == -1 {
                return Some(Self::Small(0));
            }
            return Some(Self::Small(*a % *b));
        }
        let (aneg, alimbs) = self.as_parts();
        let (_, dlimbs) = d.as_parts();
        let (_, r_limbs) = Self::div_rem_mag(&alimbs, &dlimbs);
        Some(Self::from_parts(aneg, r_limbs))
    }

    #[inline]
    pub fn gcd(&self, other: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            return Self::from_u128(u128_gcd(a.unsigned_abs(), b.unsigned_abs()));
        }
        let (_, mut a) = self.as_parts();
        let (_, mut b) = other.as_parts();
        while !b.is_empty() {
            let (_, r) = Self::div_rem_mag(&a, &b);
            a = b;
            b = r;
        }
        Self::from_parts(false, a)
    }

    #[inline]
    pub fn lcm(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let g = self.gcd(other);
        self.abs().div_exact(&g).unwrap().mul(&other.abs())
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        match self {
            Self::Small(v) => {
                let m = v.unsigned_abs();
                if m == 0 {
                    0
                } else {
                    128 - m.leading_zeros() as usize
                }
            }
            Self::Big(b) => {
                let top = *b.limbs.last().unwrap();
                (b.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize)
            }
        }
    }

    #[inline]
    pub fn bit_get(&self, bit: usize) -> bool {
        match self {
            Self::Small(v) => {
                if bit >= 128 {
                    false
                } else {
                    ((v.unsigned_abs() >> bit) & 1) != 0
                }
            }
            Self::Big(b) => {
                let wi = bit / 32;
                b.limbs.get(wi).is_some_and(|&w| ((w >> (bit % 32)) & 1) != 0)
            }
        }
    }

    #[inline]
    pub fn bitand_nn(&self, o: &Self) -> Self {
        debug_assert!(!self.is_neg() && !o.is_neg());
        if let (Self::Small(a), Self::Small(b)) = (self, o) {
            return Self::Small(*a & *b);
        }
        let (_, al) = self.as_parts();
        let (_, bl) = o.as_parts();
        let n = al.len().min(bl.len());
        Self::from_parts(false, (0..n).map(|i| al[i] & bl[i]).collect())
    }

    #[inline]
    pub fn bitor_nn(&self, o: &Self) -> Self {
        debug_assert!(!self.is_neg() && !o.is_neg());
        if let (Self::Small(a), Self::Small(b)) = (self, o) {
            return Self::Small(*a | *b);
        }
        let (_, al) = self.as_parts();
        let (_, bl) = o.as_parts();
        let n = al.len().max(bl.len());
        Self::from_parts(
            false,
            (0..n).map(|i| *al.get(i).unwrap_or(&0) | *bl.get(i).unwrap_or(&0)).collect(),
        )
    }

    #[inline]
    pub fn bitxor_nn(&self, o: &Self) -> Self {
        debug_assert!(!self.is_neg() && !o.is_neg());
        if let (Self::Small(a), Self::Small(b)) = (self, o) {
            return Self::Small(*a ^ *b);
        }
        let (_, al) = self.as_parts();
        let (_, bl) = o.as_parts();
        let n = al.len().max(bl.len());
        Self::from_parts(
            false,
            (0..n).map(|i| *al.get(i).unwrap_or(&0) ^ *bl.get(i).unwrap_or(&0)).collect(),
        )
    }

    #[inline]
    pub fn shl_nn(&self, bits: u32) -> Self {
        debug_assert!(!self.is_neg());
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        if let Self::Small(a) = self {
            let m = *a as u128;
            if bits < 128 && (m.leading_zeros() >= bits) {
                return Self::from_u128(m << bits);
            }
        }
        let (_, al) = self.as_parts();
        let word_sh = (bits / 32) as usize;
        let bit_sh = bits % 32;
        let mut out = vec![0u32; word_sh];
        let mut carry = 0u64;
        for &w in &al {
            let v = ((w as u64) << bit_sh) | carry;
            out.push((v & 0xFFFF_FFFF) as u32);
            carry = v >> 32;
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        Self::from_parts(false, out)
    }

    #[inline]
    pub fn shr_nn(&self, bits: u32) -> Self {
        debug_assert!(!self.is_neg());
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        if let Self::Small(a) = self {
            if bits >= 128 {
                return Self::Small(0);
            }
            return Self::Small(*a >> bits);
        }
        let (_, al) = self.as_parts();
        let word_sh = (bits / 32) as usize;
        let bit_sh = bits % 32;
        if word_sh >= al.len() {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(al.len() - word_sh);
        for i in word_sh..al.len() {
            let lo = al[i] >> bit_sh;
            let hi = if bit_sh > 0 {
                al.get(i + 1).copied().unwrap_or(0) << (32 - bit_sh)
            } else {
                0
            };
            out.push(lo | hi);
        }
        Self::from_parts(false, out)
    }

    #[inline]
    pub fn to_i128(&self) -> Option<i128> {
        match self {
            Self::Small(v) => Some(*v),
            Self::Big(_) => None,
        }
    }

    #[inline]
    pub fn to_u128(&self) -> Option<u128> {
        match self {
            Self::Small(v) => u128::try_from(*v).ok(),
            Self::Big(b) => {
                if b.neg || b.limbs.len() > 4 {
                    return None;
                }
                let mut mag = 0u128;
                for (i, &w) in b.limbs.iter().enumerate() {
                    mag |= (w as u128) << (32 * i);
                }
                Some(mag)
            }
        }
    }

    #[inline]
    pub fn to_u64(&self) -> Option<u64> {
        self.to_u128().and_then(|v| u64::try_from(v).ok())
    }

    #[inline]
    pub fn to_u32(&self) -> Option<u32> {
        self.to_u128().and_then(|v| u32::try_from(v).ok())
    }

    #[inline]
    pub fn to_usize(&self) -> Option<usize> {
        self.to_u128().and_then(|v| usize::try_from(v).ok())
    }

    pub fn to_decimal(&self) -> String {
        if let Self::Small(v) = self {
            return v.to_string();
        }
        let (neg, mut cur) = self.as_parts();
        if cur.is_empty() {
            return "0".to_string();
        }
        let mut chunks: Vec<u32> = Vec::new();
        while !cur.is_empty() {
            let mut rem = 0u64;
            for limb in cur.iter_mut().rev() {
                let val = (rem << 32) | (*limb as u64);
                *limb = (val / 1_000_000_000) as u32;
                rem = val % 1_000_000_000;
            }
            while cur.last() == Some(&0) {
                cur.pop();
            }
            chunks.push(rem as u32);
        }
        let mut s = String::new();
        if neg {
            s.push('-');
        }
        if let Some(&top) = chunks.last() {
            s.push_str(&top.to_string());
            for &c in chunks[..chunks.len() - 1].iter().rev() {
                s.push_str(&format!("{c:09}"));
            }
        }
        s
    }
}

impl Ord for BigInt {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a.cmp(b),
            (Self::Small(_), Self::Big(b)) => {
                if b.neg { Ordering::Greater } else { Ordering::Less }
            }
            (Self::Big(a), Self::Small(_)) => {
                if a.neg { Ordering::Less } else { Ordering::Greater }
            }
            (Self::Big(a), Self::Big(b)) => match (a.neg, b.neg) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => Self::cmp_mag(&a.limbs, &b.limbs),
                (true, true) => Self::cmp_mag(&b.limbs, &a.limbs),
            },
        }
    }
}

impl PartialOrd for BigInt {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Small(v) => write!(f, "{v}"),
            Self::Big(_) => f.write_str(&self.to_decimal()),
        }
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl From<i128> for BigInt {
    #[inline]
    fn from(v: i128) -> Self {
        Self::Small(v)
    }
}

impl From<u128> for BigInt {
    #[inline]
    fn from(v: u128) -> Self {
        Self::from_u128(v)
    }
}
