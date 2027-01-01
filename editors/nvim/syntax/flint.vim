" Vim / Neovim syntax file for Flint (.fl)
" Install into ~/.config/nvim/syntax/flint.vim (or ~/.vim/syntax/flint.vim)

if exists("b:current_syntax")
  finish
endif

" Comments
syn match   flintDocComment  "///.*$" contains=@Spell
syn match   flintComment     "//.*$" contains=@Spell
syn region  flintBlockComment start="/\*" end="\*/" contains=flintBlockComment,@Spell

" Strings & byte literals
syn region  flintRawString2  start=+r##"+ end=+"##+
syn region  flintRawString1  start=+r#"+ end=+"#+
syn region  flintRawString0  start=+r"+ end=+"+
syn match   flintEscape      contained "\\[ntr0\\\"']"
syn region  flintString      start=+"+ skip=+\\\\\|\\"+ end=+"+ contains=flintEscape
syn match   flintByteLit     +b'\(\\[ntr0'\\]\|[^'\\]\)'+

" Attributes & loop labels
syn match   flintAttribute   "@[A-Za-z_][A-Za-z0-9_]*"
syn match   flintLabel       "'[A-Za-z_][A-Za-z0-9_]*"

" Keywords
syn keyword flintKeyword     fn extern use as const struct enum impl let with provide test
syn keyword flintControl     if else while for in match return break continue defer scope spawn check
syn keyword flintModifier    pub mut inout move linear
syn keyword flintProof       requires ensures invariant decreases forall theorem lemma use_lemma opaque reveal by_cases induction intro step assert sorry spec proof omega simp
syn keyword flintBoolean     true false
syn keyword flintSelf        self result

" Algebraic Effects
syn keyword flintEffect      Alloc Fs Clock Env Args Net Thread Tasks Unsafe Ffi Cuda

" Types (primitives, containers, portable & fixed SIMD)
syn keyword flintType        bool void str Str
syn keyword flintType        u8 u16 u32 u64 usize i8 i16 i32 i64 isize f32 f64
syn keyword flintType        Slice Buf BufU8 BufU16 BufU32 BufU64 BufI32 BufI64 BufF32 BufF64
syn keyword flintType        u8xN u8x16 u8x16Mask u8x32 u8x64 f32xN f32x4 f32x8 f32x16 f64xN f64x2 f64x4 f64x8
syn keyword flintType        Target Cpu

" Built-in functions
syn keyword flintBuiltin     select consume fma sqrt abs min max
syn keyword flintBuiltin     f32_to_bits f32_from_bits f64_to_bits f64_from_bits
syn keyword flintBuiltin     now_ns print_u64 print_f64 print_str

" Numbers
syn match   flintHex         "\<0[xX][0-9a-fA-F_]\+\>"
syn match   flintBin         "\<0[bB][01_]\+\>"
syn match   flintFloat       "\<[0-9][0-9_]*\(\.[0-9][0-9_]*\([eE][+-]\?[0-9_]\+\)\?\|[eE][+-]\?[0-9_]\+\)\(f32\|f64\)\?\>"
syn match   flintInt         "\<[0-9][0-9_]*\(u8\|u16\|u32\|u64\|usize\|i8\|i16\|i32\|i64\|isize\|f32\|f64\)\?\>"

" Diagnostic codes (F101..F401)
syn match   flintDiagCode    "\<F[0-9]\{3\}\>"

" Highlight links
hi def link flintDocComment   SpecialComment
hi def link flintComment      Comment
hi def link flintBlockComment Comment
hi def link flintRawString2   String
hi def link flintRawString1   String
hi def link flintRawString0   String
hi def link flintString       String
hi def link flintByteLit      Character
hi def link flintEscape       SpecialChar
hi def link flintAttribute    PreProc
hi def link flintLabel        Label
hi def link flintKeyword      Keyword
hi def link flintControl      Conditional
hi def link flintModifier     StorageClass
hi def link flintProof        Special
hi def link flintBoolean      Boolean
hi def link flintSelf         Constant
hi def link flintEffect       Macro
hi def link flintType         Type
hi def link flintBuiltin      Function
hi def link flintHex          Number
hi def link flintBin          Number
hi def link flintFloat        Float
hi def link flintInt          Number
hi def link flintDiagCode     Constant

let b:current_syntax = "flint"
