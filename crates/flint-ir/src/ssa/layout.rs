//! Memory layout of values.
//!
//! A struct has the C layout: each field has its natural size and alignment, in the order of the
//! source. An enum has 8-byte words: the tag, then the payload, in which each value starts at a
//! new word. Elements of arrays, slices and buffers have no space between them, other than the
//! padding at the end of a struct.

use super::*;

/// The position of a value, relative to the start of the struct or enum that contains it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MemOff {
    pub(super) bytes: u64,
    /// The value has a full 8-byte word, also if its type is smaller: the payload of an enum, and
    /// the contents of a `Box`.
    pub(super) full_word: bool,
}

impl MemOff {
    /// The number of the 8-byte word. Only for types with an alignment of 8 bytes.
    pub(super) fn word(self) -> u64 {
        assert!(self.bytes.is_multiple_of(8), "offset {} is not at a word", self.bytes);
        self.bytes / 8
    }
}

impl From<u64> for MemOff {
    fn from(word: u64) -> Self {
        MemOff { bytes: word * 8, full_word: true }
    }
}

/// The size and the alignment of a type that is a field of a struct or an element of an array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub size: u64,
    pub align: u64,
}

const WORD: Layout = Layout { size: 8, align: 8 };

/// Gives the layout of a field type.
pub fn field_layout(checked: &CheckedProgram, ty: &Ty) -> Layout {
    layout_rec(checked, ty, &mut BTreeSet::new())
}

/// Gives the layout of a struct. Its size is a multiple of its alignment.
pub fn struct_layout(checked: &CheckedProgram, sname: &str) -> Layout {
    field_layout(checked, &Ty::Struct(sname.to_string()))
}

fn layout_rec(checked: &CheckedProgram, ty: &Ty, open: &mut BTreeSet<String>) -> Layout {
    let same = |n: u64| Layout { size: n, align: n };
    match ty {
        Ty::Bool | Ty::U8 | Ty::I8 => same(1),
        Ty::U16 | Ty::I16 => same(2),
        Ty::U32 | Ty::I32 | Ty::F32 => same(4),
        Ty::Buf(_) => Layout { size: 24, align: 8 },
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => Layout { size: 16, align: 8 },
        Ty::Array(elem, len) => {
            let e = elem_layout_rec(checked, elem, open);
            Layout { size: e.size * *len as u64, align: e.align }
        }
        Ty::Struct(sn) => {
            // The checker refuses a struct that contains itself. Do not loop if one comes here.
            if !open.insert(format!("S:{sn}")) {
                return WORD;
            }
            let (mut end, mut align) = (0u64, 1u64);
            if let Some(info) = checked.structs.get(sn) {
                for (_, fty, _) in &info.fields {
                    let f = layout_rec(checked, fty, open);
                    end = end.next_multiple_of(f.align) + f.size;
                    align = align.max(f.align);
                }
            }
            open.remove(&format!("S:{sn}"));
            Layout { size: end.max(1).next_multiple_of(align), align }
        }
        Ty::Enum(en) => {
            Layout { size: enum_word_count_rec(checked, en, open) as u64 * 8, align: 8 }
        }
        _ => WORD,
    }
}

/// The layout of an element of a buffer, a slice or an array.
fn elem_layout_rec(checked: &CheckedProgram, ty: &Ty, open: &mut BTreeSet<String>) -> Layout {
    match ty {
        // An element with a known range uses 4 bytes.
        Ty::RefinedUsize { .. } => Layout { size: 4, align: 4 },
        _ => layout_rec(checked, ty, open),
    }
}

/// The distance in bytes between two elements of a buffer, a slice or an array.
pub fn buf_elem_bytes_checked(checked: &CheckedProgram, ty: &Ty) -> u64 {
    elem_layout_rec(checked, ty, &mut BTreeSet::new()).size
}

pub(super) fn struct_field_off(checked: &CheckedProgram, sname: &str, field_idx: usize) -> MemOff {
    let mut end = 0u64;
    for (i, (_, fty, _)) in checked.structs[sname].fields.iter().enumerate() {
        let f = field_layout(checked, fty);
        let start = end.next_multiple_of(f.align);
        if i == field_idx {
            return MemOff { bytes: start, full_word: false };
        }
        end = start + f.size;
    }
    panic!("struct `{sname}` has no field {field_idx}")
}

/// The number of words of memory that can hold the struct.
pub(super) fn struct_word_count_checked(checked: &CheckedProgram, sname: &str) -> usize {
    struct_layout(checked, sname).size.div_ceil(8) as usize
}

/// The number of words of memory that can hold the array.
pub(super) fn array_word_count_checked(checked: &CheckedProgram, elem: &Ty, len: usize) -> usize {
    (buf_elem_bytes_checked(checked, elem) * len as u64).div_ceil(8).max(1) as usize
}

/// The number of words of a value in the payload of an enum.
pub(super) fn field_ty_word_count_checked(checked: &CheckedProgram, ty: &Ty) -> usize {
    field_layout(checked, ty).size.div_ceil(8).max(1) as usize
}

/// The number of bytes of a value that has its own memory, such as the contents of a `Box`.
pub(super) fn ty_mem_bytes(checked: &CheckedProgram, ty: &Ty) -> u64 {
    field_ty_word_count_checked(checked, ty) as u64 * 8
}

pub(super) fn enum_word_count(checked: &CheckedProgram, ename: &str) -> usize {
    enum_word_count_rec(checked, ename, &mut BTreeSet::new())
}

fn enum_word_count_rec(checked: &CheckedProgram, en: &str, open: &mut BTreeSet<String>) -> usize {
    if !open.insert(format!("E:{en}")) {
        return 2;
    }
    let mut payload = 1; // A minimum of 2 words, for ABI compatibility.
    if let Some(info) = checked.enums.get(en) {
        for (_, tys, _) in &info.variants {
            let words = tys
                .iter()
                .map(|t| layout_rec(checked, t, open).size.div_ceil(8).max(1) as usize)
                .sum();
            payload = payload.max(words);
        }
    }
    open.remove(&format!("E:{en}"));
    1 + payload
}

/// The parts of a struct that a copy must move: `(offset, size)`, with a size of 1, 2, 4 or 8.
/// Gives `None` if there are more than 8, or if the struct contains an array.
fn copy_parts(checked: &CheckedProgram, sname: &str, base: u64, out: &mut Vec<(u64, u64)>) -> Option<()> {
    for (fi, (_, fty, _)) in checked.structs.get(sname)?.fields.iter().enumerate() {
        let off = base + struct_field_off(checked, sname, fi).bytes;
        match fty {
            Ty::Struct(inner) => copy_parts(checked, inner, off, out)?,
            Ty::Array(_, _) => return None,
            _ => {
                let size = field_layout(checked, fty).size;
                if size < 8 {
                    out.push((off, size));
                } else {
                    out.extend((0..size / 8).map(|w| (off + w * 8, 8)));
                }
            }
        }
        if out.len() > 8 {
            return None;
        }
    }
    Some(())
}

impl<'a> FnBuilder<'a> {
    /// Loads `size` bytes (1, 2, 4 or 8) from `ptr + off`, which is a multiple of `size`.
    fn emit_load_bytes(&mut self, ptr: ValId, off: u64, size: u64) -> ValId {
        let idx = self.const_i64(off / size);
        let dst = self.new_val();
        self.emit(match size {
            1 => SsaInst::MemLoadU8 { dst, ptr, idx },
            2 => SsaInst::MemLoadU16 { dst, ptr, idx },
            4 => SsaInst::MemLoadU32 { dst, ptr, idx },
            _ => SsaInst::MemLoadU64 { dst, ptr, idx },
        });
        dst
    }

    fn emit_store_bytes(&mut self, ptr: ValId, off: u64, size: u64, val: ValId) {
        let idx = self.const_i64(off / size);
        self.emit(match size {
            1 => SsaInst::MemStoreU8 { ptr, idx, val },
            2 => SsaInst::MemStoreU16 { ptr, idx, val },
            4 => SsaInst::MemStoreU32 { ptr, idx, val },
            _ => SsaInst::MemStoreU64 { ptr, idx, val },
        });
    }

    /// Copies exactly `n` bytes.
    fn emit_copy_bytes(&mut self, dst: ValId, src: ValId, n: u64) {
        let mut off = 0;
        while off < n {
            let size = [8, 4, 2, 1].into_iter().find(|s| off + s <= n).unwrap();
            let v = self.emit_load_bytes(src, off, size);
            self.emit_store_bytes(dst, off, size, v);
            off += size;
        }
    }

    /// Exchanges `n` bytes. The two places can be the same.
    pub(super) fn emit_swap_bytes(&mut self, a: ValId, b: ValId, n: u64) {
        let mut off = 0;
        while off < n {
            let size = [8, 4, 2, 1].into_iter().find(|s| off + s <= n).unwrap();
            let from_a = self.emit_load_bytes(a, off, size);
            let from_b = self.emit_load_bytes(b, off, size);
            self.emit_store_bytes(a, off, size, from_b);
            self.emit_store_bytes(b, off, size, from_a);
            off += size;
        }
    }

    /// Sets exactly `n` bytes to zero.
    pub(super) fn emit_zero_bytes(&mut self, dst: ValId, n: u64) {
        let z = self.const_i64(0);
        let mut off = 0;
        while off < n {
            let size = [8, 4, 2, 1].into_iter().find(|s| off + s <= n).unwrap();
            self.emit_store_bytes(dst, off, size, z);
            off += size;
        }
    }

    /// Copies a struct. A small one is copied field by field, so that a local variable can stay in
    /// registers.
    pub(super) fn emit_copy_struct(&mut self, dst: ValId, src: ValId, sname: &str) {
        let mut parts = Vec::new();
        if copy_parts(self.checked, sname, 0, &mut parts).is_none() {
            return self.emit_copy_bytes(dst, src, struct_layout(self.checked, sname).size);
        }
        for (off, size) in parts {
            let v = self.emit_load_bytes(src, off, size);
            self.emit_store_bytes(dst, off, size, v);
        }
    }

    pub(super) fn emit_copy_array(&mut self, dst: ValId, src: ValId, elem: &Ty, len: usize) {
        self.emit_copy_bytes(dst, src, self.buf_elem_bytes(elem) * len as u64);
    }

    /// Copies a value of any type except a scalar that is smaller than 8 bytes.
    pub(super) fn emit_copy_value(&mut self, dst: ValId, src: ValId, ty: &Ty) {
        match ty {
            Ty::Struct(sn) => self.emit_copy_struct(dst, src, sn),
            Ty::Array(elem, len) => self.emit_copy_array(dst, src, elem, *len),
            _ => self.emit_copy_words(dst, src, field_ty_word_count_checked(self.checked, ty)),
        }
    }

    /// Loads a scalar field.
    pub(super) fn emit_load_field(&mut self, ptr: ValId, off: MemOff, ty: &Ty) -> ValId {
        let size = if off.full_word { 8 } else { field_layout(self.checked, ty).size };
        let raw = self.emit_load_bytes(ptr, off.bytes, size);
        match ty {
            Ty::I8 | Ty::I16 | Ty::I32 if size < 8 => self.emit_int_norm(raw, ty),
            _ => self.unpack_field_from_u64(ty, raw),
        }
    }

    /// Stores a scalar field.
    pub(super) fn emit_store_field(&mut self, ptr: ValId, off: MemOff, ty: &Ty, val: ValId) {
        let size = if off.full_word { 8 } else { field_layout(self.checked, ty).size };
        // A store of fewer than 8 bytes ignores the other bits.
        let raw = match ty {
            Ty::U8 | Ty::U16 | Ty::U32 | Ty::I8 | Ty::I16 | Ty::I32 if size < 8 => val,
            _ => self.pack_field_to_u64(ty, val),
        };
        self.emit_store_bytes(ptr, off.bytes, size, raw);
    }
}
