; Tree-sitter highlight queries for Flint (.fl) in Zed

; Comments
(line_comment) @comment
(block_comment) @comment

; Strings & byte literals
(string_literal) @string
(raw_string_literal) @string
(byte_literal) @string.special

; Numbers & booleans
(integer_literal) @number
(float_literal) @number.float
(boolean_literal) @boolean

; Attributes (`@export`, `@inline`, `@cfg`, ...)
(attribute
  "@" @attribute
  name: (identifier) @attribute)

; Keywords & MVS modifiers
[
  "fn"
  "extern"
  "use"
  "as"
  "const"
  "struct"
  "enum"
  "impl"
  "let"
  "with"
  "provide"
  "test"
] @keyword

[
  "if"
  "else"
  "while"
  "for"
  "in"
  "match"
  "return"
  "break"
  "continue"
  "defer"
  "scope"
  "spawn"
  "check"
] @keyword.control

[
  "pub"
  "mut"
  "inout"
  "move"
  "linear"
] @keyword.modifier

; Lean-style formal verification clauses
[
  "requires"
  "ensures"
  "invariant"
  "decreases"
  "forall"
  "theorem"
  "spec"
  "proof"
] @keyword.directive

; Algebraic effects inside `with { ... }` / `provide { ... }`
(effect_list
  (identifier) @type.builtin)

; Declarations
(function_declaration
  name: (identifier) @function)

(struct_declaration
  name: (identifier) @type)

(enum_declaration
  name: (identifier) @type)

(enum_variant
  name: (identifier) @variant)

(const_declaration
  name: (identifier) @constant)

(parameter
  name: (identifier) @variable.parameter)

(field_declaration
  name: (identifier) @property)

; Calls & member access
(call_expression
  callee: (identifier) @function.call)

(method_call_expression
  method: (identifier) @function.method.call)

(field_expression
  field: (identifier) @property)

; Primitive, container, and SIMD types
((type_identifier) @type.builtin
  (#match? @type.builtin "^(bool|void|str|Str|u8|u16|u32|u64|usize|i8|i16|i32|i64|isize|f32|f64|Slice|Buf|BufU8|BufU16|BufU32|BufU64|BufI32|BufI64|BufF32|BufF64|u8xN|u8x16|u8x16Mask|u8x32|u8x64|f32xN|f32x4|f32x8|f32x16|f64xN|f64x2|f64x4|f64x8|Target|Cpu)$"))

(type_identifier) @type

; Loop labels
(loop_label) @label

; Operators & punctuation
[
  "::"
  ".."
  "..="
  "->"
  "=>"
  "=="
  "!="
  "<="
  ">="
  "&&"
  "||"
  "<<"
  ">>"
  "+"
  "-"
  "*"
  "/"
  "%"
  "&"
  "|"
  "^"
  "!"
  "<"
  ">"
  "="
] @operator

[
  "("
  ")"
  "["
  "]"
  "{"
  "}"
] @punctuation.bracket

[
  ","
  "."
  ":"
  ";"
] @punctuation.delimiter
