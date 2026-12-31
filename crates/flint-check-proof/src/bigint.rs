//! Exact arbitrary-precision signed integer (`BigInt`).
//!
//! Canonical invariant: every value in `i128::MIN..=i128::MAX` is stored inline in `Small(i128)`;
//! `Big(Box<BigMag>)` is used strictly outside `i128` with non-empty trimmed little-endian `u32` limbs.

use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct BigMag {
    neg: bool,
    limbs: Vec<u32>,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum BigInt {
    Small(i128),
    Big(Box<BigMag>),
}

impl BigInt {
    #[inline] pub(crate) fn zero() -> Self { Self::Small(0) }
    #[inline] pub(crate) fn one() -> Self { Self::Small(1) }
    #[inline] pub(crate) fn from_i128(v: i128) -> Self { Self::Small(v) }
    #[inline] pub(crate) fn from_u128(v: u128) -> Self {
        if let Ok(s) = i128::try_from(v) { return Self::Small(s); }
        let mut m = v;
        let mut limbs = Vec::with_capacity(4);
        while m > 0 { limbs.push((m & 0xFFFF_FFFF) as u32); m >>= 32; }
        Self::Big(Box::new(BigMag { neg: false, limbs }))
    }
    #[inline] pub(crate) fn u128_max() -> Self { Self::from_u128(u128::MAX) }
    #[inline] pub(crate) fn i128_min() -> Self { Self::Small(i128::MIN) }
    #[inline] pub(crate) fn i128_max() -> Self { Self::Small(i128::MAX) }
    #[inline] pub(crate) fn u64_max() -> Self { Self::Small(u64::MAX as i128) }
    pub(crate) fn pow2(k: u32) -> Self {
        if k < 127 { return Self::Small(1i128 << k); }
        Self::one().shl_nn(k)
    }
    fn from_parts(neg: bool, mut limbs: Vec<u32>) -> Self {
        while limbs.last() == Some(&0) { limbs.pop(); }
        if limbs.is_empty() { return Self::Small(0); }
        if limbs.len() <= 4 {
            let mag = limbs.iter().enumerate().fold(0u128, |a, (i, &w)| a | ((w as u128) << (32 * i)));
            if !neg {
                if let Ok(v) = i128::try_from(mag) { return Self::Small(v); }
            } else if mag == (i128::MAX as u128) + 1 {
                return Self::Small(i128::MIN);
            } else if let Ok(v) = i128::try_from(mag) {
                return Self::Small(-v);
            }
        }
        Self::Big(Box::new(BigMag { neg, limbs }))
    }
    fn to_parts(&self) -> (bool, Vec<u32>) {
        match self {
            Self::Small(0) => (false, Vec::new()),
            Self::Small(v) => {
                let mut m = v.unsigned_abs();
                let mut limbs = Vec::with_capacity(4);
                while m > 0 { limbs.push((m & 0xFFFF_FFFF) as u32); m >>= 32; }
                (*v < 0, limbs)
            }
            Self::Big(b) => (b.neg, b.limbs.clone()),
        }
    }
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        let s = s.trim();
        let (neg, d) = s.strip_prefix('-').map_or((false, s), |r| (true, r));
        if d.is_empty() || !d.bytes().all(|b| b.is_ascii_digit()) { return Err(format!("invalid int `{s}`")); }
        if d.len() <= 38 {
            if let Ok(v) = s.parse::<i128>() { return Ok(Self::Small(v)); }
        }
        let (mut acc, ten) = (Self::zero(), Self::Small(10));
        for b in d.bytes() { acc = acc.mul(&ten).add(&Self::Small((b - b'0') as i128)); }
        if neg && !acc.is_zero() { acc = acc.neg_val(); }
        Ok(acc)
    }
    #[inline] pub(crate) fn to_i128(&self) -> Option<i128> {
        match self { Self::Small(v) => Some(*v), Self::Big(_) => None }
    }
    pub(crate) fn to_decimal(&self) -> String {
        match self {
            Self::Small(v) => v.to_string(),
            Self::Big(b) => {
                let (mut cur, ten, mut digs) = (Self::from_parts(false, b.limbs.clone()), Self::Small(10), Vec::new());
                while !cur.is_zero() {
                    let (q, r) = cur.div_rem_pos(&ten);
                    digs.push((b'0' + r.to_i128().unwrap_or(0) as u8) as char);
                    cur = q;
                }
                if b.neg { digs.push('-'); }
                digs.into_iter().rev().collect()
            }
        }
    }
    #[inline] pub(crate) fn is_zero(&self) -> bool { matches!(self, Self::Small(0)) }
    #[inline] pub(crate) fn is_neg(&self) -> bool { match self { Self::Small(v) => *v < 0, Self::Big(b) => b.neg } }
    #[inline] pub(crate) fn is_pos(&self) -> bool { match self { Self::Small(v) => *v > 0, Self::Big(b) => !b.neg } }
    #[inline] pub(crate) fn neg_val(&self) -> Self {
        match self {
            Self::Small(v) => match v.checked_neg() {
                Some(nv) => Self::Small(nv),
                None => Self::from_u128(v.unsigned_abs()),
            },
            Self::Big(b) => Self::from_parts(!b.neg, b.limbs.clone()),
        }
    }
    fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering { a.len().cmp(&b.len()).then_with(|| a.iter().rev().cmp(b.iter().rev())) }
    fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let (n, mut out, mut c) = (a.len().max(b.len()), Vec::with_capacity(a.len().max(b.len()) + 1), 0u64);
        for i in 0..n { let s = *a.get(i).unwrap_or(&0) as u64 + *b.get(i).unwrap_or(&0) as u64 + c; out.push(s as u32); c = s >> 32; }
        if c > 0 { out.push(c as u32); }
        out
    }
    fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let (mut out, mut br) = (Vec::with_capacity(a.len()), 0i64);
        for (i, &av) in a.iter().enumerate() {
            let mut d = av as i64 - *b.get(i).unwrap_or(&0) as i64 - br;
            if d < 0 { d += 1i64 << 32; br = 1; } else { br = 0; }
            out.push(d as u32);
        }
        while out.last() == Some(&0) { out.pop(); }
        out
    }
    #[inline] pub(crate) fn add(&self, o: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, o) {
            if let Some(v) = a.checked_add(*b) { return Self::Small(v); }
        }
        let ((an, al), (bn, bl)) = (self.to_parts(), o.to_parts());
        if an == bn { Self::from_parts(an, Self::add_mag(&al, &bl)) }
        else { match Self::cmp_mag(&al, &bl) {
            Ordering::Equal => Self::zero(),
            Ordering::Greater => Self::from_parts(an, Self::sub_mag(&al, &bl)),
            Ordering::Less => Self::from_parts(bn, Self::sub_mag(&bl, &al)),
        }}
    }
    #[inline] pub(crate) fn sub(&self, o: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, o) {
            if let Some(v) = a.checked_sub(*b) { return Self::Small(v); }
        }
        self.add(&o.neg_val())
    }
    #[inline] pub(crate) fn mul(&self, o: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, o) {
            if let Some(v) = a.checked_mul(*b) { return Self::Small(v); }
        }
        if self.is_zero() || o.is_zero() { return Self::zero(); }
        let ((an, al), (bn, bl)) = (self.to_parts(), o.to_parts());
        let mut out = vec![0u32; al.len() + bl.len()];
        for (i, &a) in al.iter().enumerate() {
            let mut c = 0u64;
            for (j, &b) in bl.iter().enumerate() { let p = a as u64 * b as u64 + out[i + j] as u64 + c; out[i + j] = p as u32; c = p >> 32; }
            let mut k = i + bl.len();
            while c > 0 { let s = out[k] as u64 + c; out[k] = s as u32; c = s >> 32; k += 1; }
        }
        Self::from_parts(an != bn, out)
    }
    pub(crate) fn div_rem_pos(&self, d: &Self) -> (Self, Self) {
        assert!(d.is_pos());
        if let (Self::Small(a), Self::Small(b)) = (self, d) {
            return (Self::Small(a.div_euclid(*b)), Self::Small(a.rem_euclid(*b)));
        }
        let ((an, al), (_, dl)) = (self.to_parts(), d.to_parts());
        let (mut ql, mut rl): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
        for bit in (0..al.len() * 32).rev() {
            let mut c = ((al[bit / 32] >> (bit % 32)) & 1) as u64;
            for w in &mut rl { let v = ((*w as u64) << 1) | c; *w = v as u32; c = v >> 32; }
            if c > 0 { rl.push(c as u32); }
            while rl.last() == Some(&0) { rl.pop(); }
            if Self::cmp_mag(&rl, &dl) != Ordering::Less {
                rl = Self::sub_mag(&rl, &dl);
                let (wi, bi) = (bit / 32, bit % 32);
                if ql.len() <= wi { ql.resize(wi + 1, 0); }
                ql[wi] |= 1u32 << bi;
            }
        }
        let q = Self::from_parts(false, ql);
        let rem = Self::from_parts(false, rl);
        if an {
            if rem.is_zero() { (q.neg_val(), Self::zero()) } else { (q.add(&Self::one()).neg_val(), d.sub(&rem)) }
        } else { (q, rem) }
    }
    pub(crate) fn div_ceil_pos(&self, d: &Self) -> Self { let (q, r) = self.div_rem_pos(d); if r.is_zero() { q } else { q.add(&Self::one()) } }
    pub(crate) fn bit_len(&self) -> usize {
        match self {
            Self::Small(v) => {
                let m = v.unsigned_abs();
                if m == 0 { 0 } else { 128 - m.leading_zeros() as usize }
            }
            Self::Big(b) => {
                let top = *b.limbs.last().unwrap();
                (b.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize)
            }
        }
    }
    pub(crate) fn bit_get(&self, bit: usize) -> bool {
        match self {
            Self::Small(v) => bit < 128 && ((v.unsigned_abs() >> bit) & 1) != 0,
            Self::Big(b) => {
                let wi = bit / 32;
                b.limbs.get(wi).is_some_and(|&w| ((w >> (bit % 32)) & 1) != 0)
            }
        }
    }
    pub(crate) fn bitand_nn(&self, o: &Self) -> Self {
        assert!(!self.is_neg() && !o.is_neg());
        if let (Self::Small(a), Self::Small(b)) = (self, o) { return Self::Small(a & b); }
        let ((_, al), (_, bl)) = (self.to_parts(), o.to_parts());
        let n = al.len().min(bl.len());
        Self::from_parts(false, (0..n).map(|i| al[i] & bl[i]).collect())
    }
    pub(crate) fn bitor_nn(&self, o: &Self) -> Self {
        assert!(!self.is_neg() && !o.is_neg());
        if let (Self::Small(a), Self::Small(b)) = (self, o) { return Self::Small(a | b); }
        let ((_, al), (_, bl)) = (self.to_parts(), o.to_parts());
        let n = al.len().max(bl.len());
        Self::from_parts(false, (0..n).map(|i| *al.get(i).unwrap_or(&0) | *bl.get(i).unwrap_or(&0)).collect())
    }
    pub(crate) fn bitxor_nn(&self, o: &Self) -> Self {
        assert!(!self.is_neg() && !o.is_neg());
        if let (Self::Small(a), Self::Small(b)) = (self, o) { return Self::Small(a ^ b); }
        let ((_, al), (_, bl)) = (self.to_parts(), o.to_parts());
        let n = al.len().max(bl.len());
        Self::from_parts(false, (0..n).map(|i| *al.get(i).unwrap_or(&0) ^ *bl.get(i).unwrap_or(&0)).collect())
    }
    pub(crate) fn shl_nn(&self, bits: u32) -> Self {
        assert!(!self.is_neg());
        if self.is_zero() || bits == 0 { return self.clone(); }
        if let Self::Small(v) = self {
            let u = *v as u128;
            if bits < 127 && u.leading_zeros() > bits {
                return Self::Small((u << bits) as i128);
            }
        }
        let (_, al) = self.to_parts();
        let word_sh = (bits / 32) as usize;
        let bit_sh = bits % 32;
        let mut out = vec![0u32; word_sh];
        let mut carry = 0u64;
        for &w in &al {
            let v = ((w as u64) << bit_sh) | carry;
            out.push((v & 0xFFFF_FFFF) as u32);
            carry = v >> 32;
        }
        if carry > 0 { out.push(carry as u32); }
        Self::from_parts(false, out)
    }
    pub(crate) fn shr_nn(&self, bits: u32) -> Self {
        assert!(!self.is_neg());
        if self.is_zero() || bits == 0 { return self.clone(); }
        if let Self::Small(v) = self {
            return if bits >= 128 { Self::zero() } else { Self::Small((*v as u128 >> bits) as i128) };
        }
        let (_, al) = self.to_parts();
        let word_sh = (bits / 32) as usize;
        let bit_sh = bits % 32;
        if word_sh >= al.len() { return Self::zero(); }
        let mut out = Vec::with_capacity(al.len() - word_sh);
        for i in word_sh..al.len() {
            let lo = al[i] >> bit_sh;
            let hi = if bit_sh > 0 { al.get(i + 1).copied().unwrap_or(0) << (32 - bit_sh) } else { 0 };
            out.push(lo | hi);
        }
        Self::from_parts(false, out)
    }
}

impl Ord for BigInt {
    #[inline]
    fn cmp(&self, o: &Self) -> Ordering {
        match (self, o) {
            (Self::Small(a), Self::Small(b)) => a.cmp(b),
            (Self::Small(_), Self::Big(b)) => if b.neg { Ordering::Greater } else { Ordering::Less },
            (Self::Big(a), Self::Small(_)) => if a.neg { Ordering::Less } else { Ordering::Greater },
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
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.to_decimal()) }
}
