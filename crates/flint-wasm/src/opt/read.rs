//! From the bytes of a function body to a tree.

use super::ir::*;

/// What the reader needs to know of the module: the parameters and result of each function.
pub type Signature = (Vec<Ty>, Ty);

struct Frame {
    op: Op,
    ty: Ty,
    /// Where the operands of this frame begin in `Reader::stack`.
    base: usize,
    /// For `If`: the condition and, after `else`, the first arm.
    done: Vec<Expr>,
    label: Label,
}

struct Reader<'a> {
    code: &'a [u8],
    pos: usize,
    sigs: &'a [Signature],
    func: Func,
    stack: Vec<Expr>,
    frames: Vec<Frame>,
}

/// Reads `bytes`, the body (local declarations and code) of a function with signature `sig`.
pub fn read_body(bytes: &[u8], sig: &Signature, sigs: &[Signature]) -> Result<Func, String> {
    let func = Func {
        params: sig.0.clone(),
        result: sig.1,
        locals: sig.0.clone(),
        body: Expr::nop(),
        next_label: 1,
    };
    let mut r = Reader { code: bytes, pos: 0, sigs, func, stack: Vec::new(), frames: Vec::new() };
    for _ in 0..r.uleb() {
        let n = r.uleb() as usize;
        let ty = Ty::from_byte(r.byte())?;
        r.func.locals.extend(std::iter::repeat_n(ty, n));
    }
    r.frames.push(Frame { op: Op::Block(FUNCTION), ty: sig.1, base: 0, done: Vec::new(), label: FUNCTION });
    while !r.frames.is_empty() {
        r.instruction()?;
    }
    Ok(r.func)
}

impl Reader<'_> {
    fn byte(&mut self) -> u8 {
        self.pos += 1;
        self.code[self.pos - 1]
    }

    fn uleb(&mut self) -> u32 {
        let (mut v, mut shift) = (0u32, 0);
        loop {
            let b = self.byte();
            v |= u32::from(b & 0x7F) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return v;
            }
        }
    }

    fn sleb(&mut self) -> i64 {
        let (mut v, mut shift) = (0i64, 0);
        loop {
            let b = self.byte();
            v |= i64::from(b & 0x7F) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return if shift < 64 && b & 0x40 != 0 { v | (-1i64 << shift) } else { v };
            }
        }
    }

    /// Takes the value on top of the stack. If statements came after it, it goes through a local,
    /// so that it is still computed before them.
    fn pop(&mut self) -> Expr {
        let base = self.frames.last().map_or(0, |f| f.base);
        let Some(at) = self.stack[base..].iter().rposition(|e| e.ty.is_value()) else {
            return Expr::unreachable();
        };
        let at = base + at;
        if at + 1 == self.stack.len() {
            return self.stack.pop().unwrap();
        }
        let ty = self.stack[at].ty;
        let tmp = self.func.new_local(ty);
        let value = self.stack[at].take();
        self.stack[at] = Expr::set(tmp, value);
        Expr::get(tmp, ty)
    }

    fn push(&mut self, op: Op, ty: Ty, operands: usize) {
        let mut args: Vec<Expr> = (0..operands).map(|_| self.pop()).collect();
        args.reverse();
        self.stack.push(Expr::new(op, ty, args));
    }

    fn target(&mut self) -> (Label, Ty) {
        let depth = self.uleb() as usize;
        let f = &self.frames[self.frames.len() - 1 - depth];
        (f.label, if matches!(f.op, Op::Loop(_)) { Ty::None } else { f.ty })
    }

    /// The statements of the innermost frame, which ends here.
    fn statements(&mut self, ty: Ty) -> Vec<Expr> {
        let base = self.frames.last().unwrap().base;
        if ty.is_value() && self.stack[base..].last().is_none_or(|e| e.ty != Ty::Never) {
            let v = self.pop();
            self.stack.push(v);
        }
        self.stack.split_off(base)
    }

    /// Code that control never gets to is read past, up to the end of its frame.
    fn skip_dead_code(&mut self) -> Result<(), String> {
        let mut depth = 0;
        loop {
            match self.code[self.pos] {
                0x02..=0x04 => {
                    depth += 1;
                    self.pos += 2;
                    continue;
                }
                0x05 if depth == 0 => return Ok(()),
                0x0B if depth == 0 => return Ok(()),
                0x0B => depth -= 1,
                _ => {}
            }
            self.immediates()?;
        }
    }

    /// Steps over one instruction that opens no frame.
    fn immediates(&mut self) -> Result<(), String> {
        match self.byte() {
            0x0C | 0x0D | 0x10 | 0x20..=0x24 | 0x3F | 0x40 => {
                self.uleb();
            }
            0x28..=0x3E => {
                self.uleb();
                self.uleb();
            }
            0x41 | 0x42 => {
                self.sleb();
            }
            0x43 => self.pos += 4,
            0x44 => self.pos += 8,
            0x00 | 0x01 | 0x05 | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 => {}
            0xFC => self.pos += if self.uleb() == 0x0A { 2 } else { 1 },
            0xFD => match self.uleb() {
                0x00 | 0x0B => {
                    self.uleb();
                    self.uleb();
                }
                0x0D => self.pos += 16,
                0x1F | 0x21 => self.pos += 1,
                _ => {}
            },
            other => return Err(format!("wasm optimizer: unknown instruction {other:#x}")),
        }
        Ok(())
    }

    fn instruction(&mut self) -> Result<(), String> {
        let op = self.byte();
        match op {
            0x00 => self.push(Op::Unreachable, Ty::Never, 0),
            0x01 => {}
            0x02..=0x04 => {
                let b = self.byte();
                let ty = Ty::from_byte(b)?;
                let done = if op == 0x04 { vec![self.pop()] } else { Vec::new() };
                let label = self.func.new_label();
                let op = [Op::Block(label), Op::Loop(label), Op::If][op as usize - 2];
                self.frames.push(Frame { op, ty, base: self.stack.len(), done, label });
            }
            0x05 => {
                let (label, ty) = self.frames.last().map(|f| (f.label, f.ty)).unwrap();
                let arm = Expr::block(label, ty, self.statements(ty));
                let label = self.func.new_label();
                let f = self.frames.last_mut().unwrap();
                f.done.push(arm);
                f.label = label;
            }
            0x0B => {
                let ty = self.frames.last().unwrap().ty;
                let statements = self.statements(ty);
                let f = self.frames.pop().unwrap();
                let e = match f.op {
                    Op::If => {
                        let mut args = f.done;
                        args.push(Expr::block(f.label, ty, statements));
                        Expr::new(Op::If, ty, args)
                    }
                    op => Expr::new(op, ty, statements),
                };
                if self.frames.is_empty() {
                    self.func.body = e;
                    return Ok(());
                }
                self.stack.push(e);
            }
            0x0C => {
                let (l, ty) = self.target();
                self.push(Op::Br(l), Ty::Never, usize::from(ty.is_value()));
            }
            0x0D => {
                let (l, ty) = self.target();
                if ty.is_value() {
                    return Err("wasm optimizer: br_if with a value".to_string());
                }
                self.push(Op::BrIf(l), Ty::None, 1);
            }
            0x0F => self.push(Op::Br(FUNCTION), Ty::Never, usize::from(self.func.result.is_value())),
            0x10 => {
                let f = self.uleb();
                let (params, result) = &self.sigs[f as usize];
                self.push(Op::Call(f), *result, params.len());
            }
            0x1A => self.push(Op::Drop, Ty::None, 1),
            0x1B => {
                self.push(Op::Select, Ty::None, 3);
                let e = self.stack.last_mut().unwrap();
                e.ty = e.args[0].ty;
            }
            0x20 => {
                let l = self.uleb();
                self.push(Op::Get(l), self.func.locals[l as usize], 0);
            }
            0x21 => {
                let l = self.uleb();
                self.push(Op::Set(l), Ty::None, 1);
            }
            0x22 => {
                let l = self.uleb();
                self.push(Op::Tee(l), self.func.locals[l as usize], 1);
            }
            0x23 => {
                // (All the globals are i32.)
                let g = self.uleb();
                self.push(Op::GlobalGet(g), Ty::I32, 0);
            }
            0x24 => {
                let g = self.uleb();
                self.push(Op::GlobalSet(g), Ty::None, 1);
            }
            0x28..=0x35 => {
                let (align, off) = (self.uleb() as u8, self.uleb());
                let ty = match op {
                    0x28 | 0x2C..=0x2F => Ty::I32,
                    0x2A => Ty::F32,
                    0x2B => Ty::F64,
                    _ => Ty::I64,
                };
                self.push(Op::Load { op, align, off }, ty, 1);
            }
            0x36..=0x3E => {
                let (align, off) = (self.uleb() as u8, self.uleb());
                self.push(Op::Store { op, align, off }, Ty::None, 2);
            }
            0x3F => {
                self.uleb();
                self.push(Op::MemSize, Ty::I32, 0);
            }
            0x40 => {
                self.uleb();
                self.push(Op::MemGrow, Ty::I32, 1);
            }
            0x41 => {
                let v = self.sleb() as i32;
                self.push(Op::I32(v), Ty::I32, 0);
            }
            0x42 => {
                let v = self.sleb();
                self.push(Op::I64(v), Ty::I64, 0);
            }
            0x43 => {
                let b = self.code[self.pos..self.pos + 4].try_into().unwrap();
                self.pos += 4;
                self.push(Op::F32(u32::from_le_bytes(b)), Ty::F32, 0);
            }
            0x44 => {
                let b = self.code[self.pos..self.pos + 8].try_into().unwrap();
                self.pos += 8;
                self.push(Op::F64(u64::from_le_bytes(b)), Ty::F64, 0);
            }
            0xFC => match self.uleb() {
                0x0A => {
                    self.pos += 2;
                    self.push(Op::MemCopy, Ty::None, 3);
                }
                0x0B => {
                    self.pos += 1;
                    self.push(Op::MemFill, Ty::None, 3);
                }
                other => return Err(format!("wasm optimizer: unknown instruction 0xfc {other:#x}")),
            },
            0xFD => self.simd()?,
            _ => {
                let Some((n, _, ty)) = num_sig(op) else {
                    return Err(format!("wasm optimizer: unknown instruction {op:#x}"));
                };
                self.push(Op::Num(op), ty, n);
            }
        }
        if self.stack.last().is_some_and(|e| e.ty == Ty::Never)
            && self.stack.len() > self.frames.last().unwrap().base
        {
            self.skip_dead_code()?;
        }
        Ok(())
    }

    fn simd(&mut self) -> Result<(), String> {
        let op = self.uleb();
        match op {
            0x00 | 0x0B => {
                let (align, off) = (self.uleb() as u8, self.uleb());
                if op == 0 {
                    self.push(Op::SimdLoad { align, off }, Ty::V128, 1);
                } else {
                    self.push(Op::SimdStore { align, off }, Ty::None, 2);
                }
            }
            0x0D => {
                let lanes = self.code[self.pos..self.pos + 16].try_into().unwrap();
                self.pos += 16;
                self.push(Op::Shuffle(lanes), Ty::V128, 2);
            }
            0x1F | 0x21 => {
                let lane = self.byte();
                self.push(Op::SimdLane(op, lane), if op == 0x1F { Ty::F32 } else { Ty::F64 }, 1);
            }
            // splats
            0x0F | 0x10 | 0x13 | 0x14 => self.push(Op::Simd(op), Ty::V128, 1),
            // any_true, bitmask
            0x53 | 0x64 => self.push(Op::Simd(op), Ty::I32, 1),
            // swizzle, eq, and/or/xor, narrow, shifts, and arithmetic on i8x16, i16x8, f32x4, f64x2
            0x0E | 0x23 | 0x4E | 0x50 | 0x51 | 0x66 | 0x6D | 0x6E | 0x71 | 0x8C | 0x8E | 0x91
            | 0x95 | 0xE4..=0xE9 | 0xF0..=0xF5 => self.push(Op::Simd(op), Ty::V128, 2),
            _ => return Err(format!("wasm optimizer: unknown instruction 0xfd {op:#x}")),
        }
        Ok(())
    }
}
