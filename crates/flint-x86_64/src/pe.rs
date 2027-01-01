//! Windows x86-64 PE32+ executables.

use crate::enc::{Label, X64Asm};
use flint_core::pe::{self, PeExe, Subsystem};

pub fn build_exe(asm: X64Asm, entry: Label, subsystem: Subsystem) -> Result<Vec<u8>, String> {
    let entry = asm.label_offset(entry).ok_or("entry label not bound")?;
    let imports = crate::win_libs::split_imports(&asm.imports)?;
    let unwind = asm.unwind.clone();
    let exe = PeExe {
        imports: &imports,
        text_len: asm.code.len(),
        rodata_len: asm.rodata.len(),
        entry: entry as u64,
        unwind: &unwind,
        subsystem,
    };
    pe::build_exe(exe, |text, rodata, slots| {
        let (code, constants, _) = asm.finalize_with_slots(text, rodata, |i| slots[i])?;
        Ok((code, constants))
    })
}
