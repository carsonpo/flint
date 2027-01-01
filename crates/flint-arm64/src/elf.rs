//! Linux ARM64 ELF64 dynamic executables.

use crate::enc::{Asm, Label};
use flint_core::elf::{self, ElfExe, AARCH64};

pub fn build_exe(
    mut asm: Asm,
    entry_label: Label,
    extra_libs: &[String],
) -> Result<Vec<u8>, String> {
    let entry = asm.label_offset(entry_label).ok_or("entry label not bound")?;
    let imports = asm.imports.clone();
    let rodata = std::mem::take(&mut asm.rodata);
    let exe = ElfExe {
        imports: &imports,
        extra_libs,
        text_len: asm.predicted_text_size(),
        rodata_len: rodata.len(),
        entry: entry as u64,
        symbols: asm
            .symbols
            .iter()
            .filter_map(|(name, lbl)| Some((name.clone(), asm.label_offset(*lbl)? as u64)))
            .collect(),
    };
    elf::build_exe(&AARCH64, exe, |text_va, rodata_va, got_va| {
        Ok((asm.finalize(text_va, rodata_va, got_va)?, rodata))
    })
}
