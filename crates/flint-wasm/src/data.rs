//! The data section: static bytes, without the zeros that memory begins with.

use crate::enc::{put_sleb32, put_uleb};

/// A run of zeros is left out if it is longer than this. (A segment of its own costs up to ten
/// bytes, and short runs compress better than segments do.)
const LONGEST_KEPT_RUN: usize = 24;

/// Splits `blob`, which begins at `base`, into the pieces that have to be written.
///
/// The memory is the module's own and not an import, so all of it is zero before the segments are
/// copied in. Nothing copies them again: `__flint_reset_heap` only resets the heap.
fn pieces(blob: &[u8], base: u32) -> Vec<(u32, &[u8])> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(start) = blob[at..].iter().position(|&b| b != 0).map(|n| at + n) {
        let (mut end, mut zeros) = (start, 0);
        for (i, &b) in blob.iter().enumerate().skip(start) {
            if b != 0 {
                (end, zeros) = (i + 1, 0);
            } else {
                zeros += 1;
                if zeros > LONGEST_KEPT_RUN {
                    break;
                }
            }
        }
        out.push((base + start as u32, &blob[start..end]));
        at = end;
    }
    out
}

/// The payload of the data section for `blob` at `base`; nothing if it is all zeros.
pub fn data_section(blob: &[u8], base: u32) -> Option<Vec<u8>> {
    let pieces = pieces(blob, base);
    if pieces.is_empty() {
        return None;
    }
    let mut sec = Vec::new();
    put_uleb(&mut sec, pieces.len() as u32);
    for (addr, bytes) in pieces {
        sec.extend_from_slice(&[0x00, 0x41]); // active, at i32.const
        put_sleb32(&mut sec, addr as i32);
        sec.push(0x0B);
        put_uleb(&mut sec, bytes.len() as u32);
        sec.extend_from_slice(bytes);
    }
    Some(sec)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Memory as it is after the segments of `blob` are copied in.
    fn loaded(blob: &[u8]) -> Vec<u8> {
        let mut memory = vec![0; 16 + blob.len()];
        for (addr, bytes) in pieces(blob, 16) {
            assert!(bytes[0] != 0 && bytes[bytes.len() - 1] != 0);
            memory[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
        }
        memory.split_off(16)
    }

    #[test]
    fn long_runs_of_zeros_are_left_out() {
        let mut blob = vec![1, 2, 0, 0, 3];
        blob.extend([0; 1000]);
        blob.extend([4, 0, 5]);
        blob.extend([0; LONGEST_KEPT_RUN]);
        blob.push(6);
        blob.extend([0; 70000]);
        assert_eq!(loaded(&blob), blob);
        assert_eq!(pieces(&blob, 16).len(), 2);
        assert!(data_section(&blob, 1024).unwrap().len() < 60);
    }

    #[test]
    fn zeros_alone_need_no_section() {
        assert!(data_section(&[0; 983040], 1024).is_none());
        assert!(data_section(&[], 1024).is_none());
    }

    #[test]
    fn a_blob_without_zeros_is_one_segment() {
        let blob = [7; 300];
        assert_eq!(pieces(&blob, 16), vec![(16, &blob[..])]);
        assert_eq!(loaded(&blob), blob);
    }
}
