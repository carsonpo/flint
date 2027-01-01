//! Recursive-descent parser for Flint types, expressions, blocks, and proof scripts.

use crate::CmpOp;
use std::collections::{BTreeMap, BTreeSet};

use super::ast::{
    AstArg, AstBin, AstBlock, AstExpr, AstMatchArm, AstPat, AstStmt, EnumSchema, IntTy, ParamKind,
    ParsedStruct, REVEAL, RawTy, Step, extract_ast_field_chain,
};
use super::lex::Tok;
use super::lift::LiftCtx;

pub(super) struct Sp {
    pub(super) toks: Vec<Tok>,
    pub(super) i: usize,
    pub(super) struct_names: BTreeSet<String>,
    pub(super) enums: BTreeMap<String, EnumSchema>,
    pub(super) type_params: Vec<String>,
}

impl Sp {
    pub(super) fn peek(&self) -> &Tok { self.toks.get(self.i).unwrap_or(&Tok::Eof) }
    pub(super) fn peek_at(&self, off: usize) -> &Tok { self.toks.get(self.i + off).unwrap_or(&Tok::Eof) }
    pub(super) fn next(&mut self) -> Tok { let t = self.peek().clone(); if self.i < self.toks.len() { self.i += 1; } t }
    pub(super) fn eat(&mut self, t: &Tok) -> bool { if self.peek() == t { self.i += 1; true } else { false } }
    pub(super) fn eat_kw(&mut self, k: &str) -> bool {
        if matches!(self.peek(), Tok::Ident(s) if s == k) { self.i += 1; true } else { false }
    }
    pub(super) fn expect(&mut self, t: &Tok) -> Result<(), String> {
        if self.eat(t) { Ok(()) } else { Err(format!("source parse: expected `{t:?}`, got `{:?}`", self.peek())) }
    }
    /// `reveal f(..)`. `reveal` is not a reserved word.
    fn at_reveal(&self) -> bool {
        matches!(self.peek(), Tok::Ident(w) if w == "reveal")
            && matches!(self.peek_at(1), Tok::Ident(_))
            && matches!(self.peek_at(2), Tok::LParen)
    }
    pub(super) fn expect_ident(&mut self) -> Result<String, String> {
        match self.next() { Tok::Ident(s) => Ok(s), o => Err(format!("source parse: expected ident, got `{o:?}`")) }
    }
    pub(super) fn skip_balanced_braces(&mut self) {
        if !self.eat(&Tok::LBrace) { return; }
        let mut d = 1usize;
        while d > 0 && !matches!(self.peek(), Tok::Eof) {
            match self.next() { Tok::LBrace => d += 1, Tok::RBrace => d -= 1, _ => {} }
        }
    }

    pub(super) fn eat_gt(&mut self) -> bool {
        match self.peek() {
            Tok::Gt => { self.i += 1; true }
            Tok::Shr => { self.toks[self.i] = Tok::Gt; true }
            _ => false,
        }
    }
    pub(super) fn expect_gt(&mut self) -> Result<(), String> {
        if self.eat_gt() { Ok(()) } else { Err(format!("source parse: expected `Gt`, got `{:?}`", self.peek())) }
    }
    pub(super) fn parse_raw_type(&mut self) -> Result<RawTy, String> {
        if self.eat(&Tok::LBracket) {
            let n = match self.next() {
                Tok::Int(v) => v.to_i128().filter(|&x| x >= 0).ok_or("array len")? as usize,
                _ => return Err("expected array len".into()),
            };
            self.expect(&Tok::RBracket)?;
            let inner = self.parse_raw_type()?;
            return Ok(RawTy::Array(n, Box::new(inner)));
        }
        if self.eat(&Tok::LParen) {
            self.expect(&Tok::RParen)?;
            return Ok(RawTy::Void);
        }
        let name = self.expect_ident()?;
        if matches!(name.as_str(), "void" | "unit") {
            return Ok(RawTy::Void);
        }
        if self.eat(&Tok::Lt) {
            let mut args = Vec::new();
            if !self.eat_gt() {
                loop {
                    args.push(self.parse_raw_type()?);
                    if !self.eat(&Tok::Comma) {
                        self.expect_gt()?;
                        break;
                    }
                    if self.eat_gt() {
                        break;
                    }
                }
            }
            if name == "Slice" && args.len() == 1 {
                return Ok(RawTy::Slice(Box::new(args.remove(0))));
            }
            if name == "Buf" && args.len() == 1 {
                return Ok(RawTy::Buf(Box::new(args.remove(0))));
            }
            return Ok(RawTy::Generic { name, args });
        }
        if self.eat_kw("in") {
            let lo = match self.next() { Tok::Int(v) => v, _ => return Err("expected refined lo".into()) };
            let inc = if self.eat(&Tok::DotDotEq) { true } else { self.expect(&Tok::DotDot)?; false };
            let hi = match self.next() { Tok::Int(v) => v, _ => return Err("expected refined hi".into()) };
            let hi_inc = if inc { hi } else { hi.sub(&crate::BigInt::one()) };
            return Ok(RawTy::Refined { base: name, lo, hi: hi_inc });
        }
        Ok(RawTy::Named(name))
    }

    pub(super) fn parse_strict_type(
        &mut self,
        structs: &BTreeMap<String, ParsedStruct>,
        enums: &BTreeMap<String, EnumSchema>,
    ) -> Result<(ParamKind, String), String> {
        if self.eat(&Tok::LBracket) {
            let n = match self.next() { Tok::Int(v) => v.to_i128().filter(|&x| x >= 0).ok_or("array len")? as usize, _ => return Err("expected array len".into()) };
            self.expect(&Tok::RBracket)?;
            let et = self.expect_ident()?;
            if self.type_params.iter().any(|tp| tp == &et) {
                return Ok((ParamKind::OpaqueArray(n, et.clone()), format!("[{n}]{et}")));
            }
            let eit = IntTy::from_name(&et).ok_or_else(|| format!("unsupported array element type `{et}`"))?;
            return Ok((ParamKind::Array(n, eit), format!("[{n}]{et}")));
        }
        let name = self.expect_ident()?;
        if (name == "Slice" || name == "Buf") && self.eat(&Tok::Lt) {
            let et = self.expect_ident()?;
            self.expect_gt()?;
            if self.type_params.iter().any(|tp| tp == &et) {
                if name == "Buf" {
                    return Ok((ParamKind::OpaqueBuf(et.clone()), format!("Buf<{et}>")));
                }
                return Ok((ParamKind::OpaqueSlice(et.clone()), format!("Slice<{et}>")));
            }
            let eit = IntTy::from_name(&et).ok_or_else(|| format!("unsupported {name} element type `{et}`"))?;
            return Ok((ParamKind::Slice(eit), format!("{name}<{et}>")));
        }
        if name == "Option" && self.eat(&Tok::Lt) {
            let et = self.expect_ident()?;
            self.expect_gt()?;
            let eit = IntTy::from_name(&et).ok_or_else(|| format!("unsupported Option payload type `{et}`"))?;
            return Ok((ParamKind::Enum(EnumSchema::option(eit)), format!("Option<{et}>")));
        }
        if name == "Result" && self.eat(&Tok::Lt) {
            let tt = self.expect_ident()?;
            self.expect(&Tok::Comma)?;
            let et = self.expect_ident()?;
            self.expect_gt()?;
            let tit = IntTy::from_name(&tt).ok_or_else(|| format!("unsupported Result Ok type `{tt}`"))?;
            let eit = IntTy::from_name(&et).ok_or_else(|| format!("unsupported Result Err type `{et}`"))?;
            return Ok((ParamKind::Enum(EnumSchema::result(tit, eit)), format!("Result<{tt}, {et}>")));
        }
        if self.type_params.iter().any(|tp| tp == &name) {
            return Ok((ParamKind::TypeParam(name.clone()), name));
        }
        if structs.contains_key(&name) {
            return Ok((ParamKind::Struct(name.clone()), name));
        }
        if let Some(es) = enums.get(&name) {
            return Ok((ParamKind::Enum(es.clone()), name));
        }
        let ty = IntTy::from_name(&name).ok_or_else(|| format!("unsupported type `{name}` (not in strict integer/bool allowlist)"))?;
        if self.eat_kw("in") {
            let lo = match self.next() { Tok::Int(v) => v, _ => return Err("expected refined lo".into()) };
            let inc = if self.eat(&Tok::DotDotEq) { true } else { self.expect(&Tok::DotDot)?; false };
            let hi = match self.next() { Tok::Int(v) => v, _ => return Err("expected refined hi".into()) };
            let hi_inc = if inc { hi.clone() } else { hi.sub(&crate::BigInt::one()) };
            let (blo, bhi) = ty.bounds();
            if lo < blo || hi_inc > bhi || lo > hi_inc { return Err("refined bounds out of base integer range".into()); }
            return Ok((ParamKind::Scalar { ty, lo: lo.clone(), hi: hi_inc }, format!("{name} in {lo}..{hi}")));
        }
        let (lo, hi) = ty.bounds();
        Ok((ParamKind::Scalar { ty, lo, hi }, name))
    }

    fn parse_pat(&mut self) -> Result<AstPat, String> {
        match self.next() {
            Tok::Int(v) => Ok(AstPat::Int(v)),
            Tok::Byte(b) => Ok(AstPat::Int(crate::BigInt::from_i128(i128::from(b)))),
            Tok::Ident(s) if s == "_" => Ok(AstPat::Wildcard),
            Tok::Ident(s) if s == "true" => Ok(AstPat::Bool(true)),
            Tok::Ident(s) if s == "false" => Ok(AstPat::Bool(false)),
            Tok::Ident(first) => {
                if self.eat(&Tok::ColonColon) {
                    if self.eat(&Tok::Lt) {
                        let mut d = 1usize;
                        while d > 0 && !matches!(self.peek(), Tok::Eof) {
                            match self.next() {
                                Tok::Lt => d += 1,
                                Tok::Gt => d -= 1,
                                Tok::Shr => d = d.saturating_sub(2),
                                _ => {}
                            }
                        }
                        self.expect(&Tok::ColonColon)?;
                    }
                    let variant = self.expect_ident()?;
                    let mut binds = Vec::new();
                    if self.eat(&Tok::LParen) {
                        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                            binds.push(self.parse_pat()?);
                            if !self.eat(&Tok::Comma) { break; }
                        }
                        self.expect(&Tok::RParen)?;
                    }
                    return Ok(AstPat::Variant { enum_name: first, variant, binds });
                }
                if self.eat(&Tok::LParen) {
                    let mut binds = Vec::new();
                    while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                        binds.push(self.parse_pat()?);
                        if !self.eat(&Tok::Comma) { break; }
                    }
                    self.expect(&Tok::RParen)?;
                    return Ok(AstPat::Variant { enum_name: String::new(), variant: first, binds });
                }
                if first == "None" {
                    return Ok(AstPat::Variant { enum_name: String::new(), variant: first, binds: Vec::new() });
                }
                Ok(AstPat::Bind(first))
            }
            o => Err(format!("unexpected token `{o:?}` in match pattern")),
        }
    }

    fn parse_match(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let scrutinee = Box::new(self.parse_expr(structs)?);
        self.expect(&Tok::LBrace)?;
        let mut arms = Vec::new();
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            let pat = self.parse_pat()?;
            let guard = if self.eat_kw("if") {
                Some(self.parse_or(structs)?)
            } else {
                None
            };
            self.expect(&Tok::FatArrow)?;
            let body = if matches!(self.peek(), Tok::LBrace) {
                AstExpr::Block(self.parse_block(structs)?)
            } else {
                self.parse_expr(structs)?
            };
            arms.push(AstMatchArm { pat, guard, body });
            let _ = self.eat(&Tok::Comma);
        }
        self.expect(&Tok::RBrace)?;
        Ok(AstExpr::Match { scrutinee, arms })
    }

    fn parse_call_args(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<Vec<AstArg>, String> {
        let mut args = Vec::new();
        if !self.eat(&Tok::RParen) {
            loop {
                if matches!(self.peek(), Tok::RParen) { self.next(); break; }
                let is_inout = self.eat_kw("inout");
                if !is_inout { let _ = self.eat_kw("move"); }
                let expr = self.parse_expr(structs)?;
                args.push(AstArg { is_inout, expr });
                if !self.eat(&Tok::Comma) { self.expect(&Tok::RParen)?; break; }
            }
        }
        Ok(args)
    }

    fn parse_quantifier(&mut self, is_exists: bool, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let var = self.expect_ident()?;
        if !self.eat_kw("in") { return Err("expected `in` after quantifier variable".into()); }
        let lo = Box::new(self.parse_add(structs)?);
        let inc = if self.eat(&Tok::DotDotEq) { true } else { self.expect(&Tok::DotDot)?; false };
        let hi = Box::new(self.parse_add(structs)?);
        self.expect(&Tok::Colon)?;
        let body = Box::new(self.parse_expr(structs)?);
        if is_exists {
            Ok(AstExpr::Exists { var, lo, hi, inc, body })
        } else {
            Ok(AstExpr::Forall { var, lo, hi, inc, body })
        }
    }

    fn parse_optional_by_witness(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<Vec<AstExpr>, String> {
        let has_by_witness = matches!(self.peek(), Tok::Ident(s) if s == "by" || s == "with")
            && matches!(self.peek_at(1), Tok::Ident(w) if w == "witness");
        if !has_by_witness {
            return Ok(Vec::new());
        }
        self.next(); // `by` or `with`
        self.next(); // `witness`
        let mut ws = vec![self.parse_expr(structs)?];
        while self.eat(&Tok::Comma) {
            ws.push(self.parse_expr(structs)?);
        }
        Ok(ws)
    }

    pub(super) fn parse_expr(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> { self.parse_imp(structs) }
    fn parse_imp(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        if self.eat_kw("forall") {
            return self.parse_quantifier(false, structs);
        }
        if matches!(self.peek(), Tok::Ident(s) if s == "exists")
            && matches!(self.peek_at(1), Tok::Ident(_))
            && matches!(self.peek_at(2), Tok::Ident(i) if i == "in")
        {
            self.next();
            return self.parse_quantifier(true, structs);
        }
        let lhs = self.parse_or(structs)?;
        if self.eat(&Tok::FatArrow) {
            let rhs = self.parse_imp(structs)?;
            return Ok(AstExpr::Implies(Box::new(lhs), Box::new(rhs)));
        }
        Ok(lhs)
    }
    fn parse_or(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut lhs = self.parse_and(structs)?;
        while self.eat(&Tok::OrOr) { lhs = AstExpr::Logic { is_and: false, a: Box::new(lhs), b: Box::new(self.parse_and(structs)?) }; }
        Ok(lhs)
    }
    fn parse_and(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut lhs = self.parse_cmp(structs)?;
        while self.eat(&Tok::AndAnd) { lhs = AstExpr::Logic { is_and: true, a: Box::new(lhs), b: Box::new(self.parse_cmp(structs)?) }; }
        Ok(lhs)
    }
    fn parse_cmp(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let lhs = self.parse_bitor(structs)?;
        let op = match self.peek() {
            Tok::EqEq => Some(CmpOp::Eq), Tok::Ne => Some(CmpOp::Ne), Tok::Lt => Some(CmpOp::Lt),
            Tok::Le => Some(CmpOp::Le), Tok::Gt => Some(CmpOp::Gt), Tok::Ge => Some(CmpOp::Ge), _ => None,
        };
        if let Some(op) = op {
            self.next();
            let rhs = self.parse_bitor(structs)?;
            return Ok(AstExpr::Cmp(op, Box::new(lhs), Box::new(rhs)));
        }
        Ok(lhs)
    }
    fn parse_bitor(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut lhs = self.parse_bitxor(structs)?;
        while self.eat(&Tok::Pipe) { lhs = AstExpr::Bin(AstBin::BitOr, Box::new(lhs), Box::new(self.parse_bitxor(structs)?)); }
        Ok(lhs)
    }
    fn parse_bitxor(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut lhs = self.parse_bitand(structs)?;
        while self.eat(&Tok::Caret) { lhs = AstExpr::Bin(AstBin::BitXor, Box::new(lhs), Box::new(self.parse_bitand(structs)?)); }
        Ok(lhs)
    }
    fn parse_bitand(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut lhs = self.parse_shift(structs)?;
        while self.eat(&Tok::Amp) { lhs = AstExpr::Bin(AstBin::BitAnd, Box::new(lhs), Box::new(self.parse_shift(structs)?)); }
        Ok(lhs)
    }
    fn parse_shift(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut lhs = self.parse_add(structs)?;
        loop {
            let op = if self.eat(&Tok::Shr) { AstBin::Shr } else if self.eat(&Tok::Shl) { AstBin::Shl } else { break; };
            lhs = AstExpr::Bin(op, Box::new(lhs), Box::new(self.parse_add(structs)?));
        }
        Ok(lhs)
    }
    fn parse_add(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut lhs = self.parse_mul(structs)?;
        loop {
            let op = if self.eat(&Tok::Plus) { AstBin::Add } else if self.eat(&Tok::Minus) { AstBin::Sub } else { break; };
            lhs = AstExpr::Bin(op, Box::new(lhs), Box::new(self.parse_mul(structs)?));
        }
        Ok(lhs)
    }
    fn parse_mul(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut lhs = self.parse_unary(structs)?;
        loop {
            let op = if self.eat(&Tok::Star) { AstBin::Mul } else if self.eat(&Tok::Slash) { AstBin::Div } else if self.eat(&Tok::Percent) { AstBin::Mod } else { break; };
            lhs = AstExpr::Bin(op, Box::new(lhs), Box::new(self.parse_unary(structs)?));
        }
        Ok(lhs)
    }
    fn parse_unary(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        if self.eat(&Tok::Bang) { return Ok(AstExpr::Not(Box::new(self.parse_unary(structs)?))); }
        if self.eat(&Tok::Minus) { return Ok(AstExpr::Neg(Box::new(self.parse_unary(structs)?))); }
        self.parse_postfix(structs)
    }
    fn parse_postfix(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        let mut e = self.parse_atom(structs)?;
        loop {
            if self.eat(&Tok::Dot) {
                let fld = self.expect_ident()?;
                if self.eat(&Tok::LParen) {
                    let args = self.parse_call_args(structs)?;
                    e = AstExpr::MethodCall { recv: Box::new(e), method: fld, args };
                } else {
                    e = AstExpr::Field(Box::new(e), fld);
                }
            } else if self.eat(&Tok::LBracket) {
                let idx = self.parse_expr(structs)?;
                if self.eat(&Tok::DotDot) {
                    let hi = self.parse_expr(structs)?;
                    self.expect(&Tok::RBracket)?;
                    e = AstExpr::SliceRange(Box::new(e), Box::new(idx), Box::new(hi));
                } else {
                    self.expect(&Tok::RBracket)?;
                    e = AstExpr::Index(Box::new(e), Box::new(idx));
                }
            } else if self.eat_kw("as") {
                let ty = self.expect_ident()?;
                e = AstExpr::Cast(Box::new(e), ty);
            } else { break; }
        }
        Ok(e)
    }
    fn parse_atom(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstExpr, String> {
        match self.next() {
            Tok::Int(v) => Ok(AstExpr::Int(v)),
            Tok::Byte(b) => Ok(AstExpr::Byte(b)),
            Tok::LParen => { let e = self.parse_expr(structs)?; self.expect(&Tok::RParen)?; Ok(e) }
            Tok::Ident(name) if name == "true" => Ok(AstExpr::Bool(true)),
            Tok::Ident(name) if name == "false" => Ok(AstExpr::Bool(false)),
            Tok::Ident(name) if name == "forall" => self.parse_quantifier(false, structs),
            Tok::Ident(name)
                if name == "exists"
                    && matches!(self.peek(), Tok::Ident(_))
                    && matches!(self.peek_at(1), Tok::Ident(i) if i == "in") =>
            {
                self.parse_quantifier(true, structs)
            }
            Tok::Ident(name) if name == "match" => self.parse_match(structs),
            Tok::Ident(name) if name == "if" => {
                if self.eat_kw("let") {
                    let pat = self.parse_pat()?;
                    self.expect(&Tok::Eq)?;
                    let scrutinee = Box::new(self.parse_expr(structs)?);
                    let then_b = self.parse_block(structs)?;
                    let else_b = if self.eat_kw("else") {
                        if matches!(self.peek(), Tok::Ident(s) if s == "if") {
                            let nested = self.parse_atom(structs)?;
                            Some(AstBlock { stmts: Vec::new(), tail: Some(Box::new(nested)) })
                        } else { Some(self.parse_block(structs)?) }
                    } else { None };
                    return Ok(AstExpr::IfLet { pat, scrutinee, then_b, else_b });
                }
                let cond = Box::new(self.parse_expr(structs)?);
                let then_b = self.parse_block(structs)?;
                let else_b = if self.eat_kw("else") {
                    if matches!(self.peek(), Tok::Ident(s) if s == "if") {
                        let nested = self.parse_atom(structs)?;
                        Some(AstBlock { stmts: Vec::new(), tail: Some(Box::new(nested)) })
                    } else { Some(self.parse_block(structs)?) }
                } else { None };
                Ok(AstExpr::If { cond, then_b, else_b })
            }
            Tok::LBracket => {
                let mut elems = Vec::new();
                while !self.eat(&Tok::RBracket) {
                    elems.push(self.parse_expr(structs)?);
                    if elems.len() == 1 && self.eat(&Tok::Semi) {
                        let Tok::Int(n) = self.next() else { return Err("expected the length of an array".into()) };
                        self.expect(&Tok::RBracket)?;
                        let n = n.to_i128().and_then(|n| usize::try_from(n).ok()).ok_or("bad array length")?;
                        return Ok(AstExpr::ArrayRepeat(Box::new(elems.remove(0)), n));
                    }
                    if !self.eat(&Tok::Comma) { self.expect(&Tok::RBracket)?; break; }
                }
                Ok(AstExpr::ArrayLit(elems))
            }
            Tok::LBrace => {
                self.i -= 1;
                Ok(AstExpr::Block(self.parse_block(structs)?))
            }
            Tok::Ident(name) => {
                if name == "Buf" && matches!(self.peek(), Tok::Lt) {
                    let save_i = self.i;
                    self.next(); // `<`
                    if let Tok::Ident(et) = self.next() {
                        if self.eat(&Tok::Gt) && self.eat(&Tok::ColonColon) {
                            let sub = self.expect_ident()?;
                            let full = format!("Buf<{et}>::{sub}");
                            if self.eat(&Tok::LParen) {
                                let args = self.parse_call_args(structs)?;
                                return Ok(AstExpr::Call { callee: full, type_args: Vec::new(), args });
                            }
                            return Ok(AstExpr::Var(full));
                        }
                    }
                    self.i = save_i;
                }
                if self.eat(&Tok::ColonColon) {
                    let mut type_args = Vec::new();
                    if self.eat(&Tok::Lt) {
                        if !self.eat_gt() {
                            loop {
                                type_args.push(self.parse_raw_type()?);
                                if !self.eat(&Tok::Comma) {
                                    self.expect_gt()?;
                                    break;
                                }
                                if self.eat_gt() {
                                    break;
                                }
                            }
                        }
                        if self.eat(&Tok::LParen) {
                            let args = self.parse_call_args(structs)?;
                            return Ok(AstExpr::Call { callee: name, type_args, args });
                        }
                        self.expect(&Tok::ColonColon)?;
                    }
                    let sub = self.expect_ident()?;
                    let full = if name == "Buf" && type_args.len() == 1 {
                        if let super::ast::RawTy::Named(ref et) = type_args[0] {
                            let f = format!("Buf<{et}>::{sub}");
                            type_args.clear();
                            f
                        } else {
                            format!("{name}::{sub}")
                        }
                    } else {
                        format!("{name}::{sub}")
                    };
                    if self.eat(&Tok::LParen) {
                        let args = self.parse_call_args(structs)?;
                        return Ok(AstExpr::Call { callee: full, type_args, args });
                    }
                    if self.enums.contains_key(&name) || name == "Option" || name == "Result" {
                        return Ok(AstExpr::EnumLit { enum_name: name, variant: sub, payloads: Vec::new() });
                    }
                    return Ok(AstExpr::Var(full));
                }
                if self.struct_names.contains(&name) && self.eat(&Tok::LBrace) {
                    let mut fields = Vec::new();
                    while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                        let fnm = self.expect_ident()?;
                        self.expect(&Tok::Colon)?;
                        let fval = self.parse_expr(structs)?;
                        fields.push((fnm, fval));
                        if !self.eat(&Tok::Comma) { break; }
                    }
                    self.expect(&Tok::RBrace)?;
                    return Ok(AstExpr::StructLit { name, fields });
                }
                if self.eat(&Tok::LParen) {
                    let args = self.parse_call_args(structs)?;
                    if name == "min" && args.len() == 2 && !args[0].is_inout && !args[1].is_inout {
                        return Ok(AstExpr::Min(Box::new(args[0].expr.clone()), Box::new(args[1].expr.clone())));
                    }
                    if name == "max" && args.len() == 2 && !args[0].is_inout && !args[1].is_inout {
                        return Ok(AstExpr::Max(Box::new(args[0].expr.clone()), Box::new(args[1].expr.clone())));
                    }
                    if name == "old" && args.len() == 1 && !args[0].is_inout {
                        fn make_old_expr(e: &AstExpr) -> Result<AstExpr, String> {
                            match e {
                                AstExpr::Var(v) => Ok(AstExpr::Old(v.clone())),
                                AstExpr::Field(_, _) => {
                                    let (root, path) = extract_ast_field_chain(e)
                                        .ok_or_else(|| "`old(...)` requires parameter name or field path".to_string())?;
                                    Ok(AstExpr::OldPath(root, path))
                                }
                                AstExpr::Index(base, idx) => {
                                    let old_base = make_old_expr(base)?;
                                    Ok(AstExpr::Index(Box::new(old_base), idx.clone()))
                                }
                                AstExpr::MethodCall { recv, method, args }
                                    if (method == "as_slice" || method == "slice") && args.is_empty() =>
                                {
                                    let old_recv = make_old_expr(recv)?;
                                    Ok(AstExpr::MethodCall {
                                        recv: Box::new(old_recv),
                                        method: method.clone(),
                                        args: Vec::new(),
                                    })
                                }
                                _ => Err("`old(...)` requires parameter name, field path, or indexed buffer".into()),
                            }
                        }
                        return make_old_expr(&args[0].expr);
                    }
                    return Ok(AstExpr::Call { callee: name, type_args: Vec::new(), args });
                }
                Ok(AstExpr::Var(name))
            }
            o => Err(format!("unexpected token `{o:?}` in expression")),
        }
    }

    pub(super) fn parse_block_with_enums(
        &mut self,
        structs: &BTreeMap<String, ParsedStruct>,
        enums: &BTreeMap<String, EnumSchema>,
    ) -> Result<AstBlock, String> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        let mut tail = None;
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            while self.eat(&Tok::Semi) {}
            if matches!(self.peek(), Tok::RBrace) { break; }
            if self.eat_kw("let") {
                let _ = self.eat_kw("mut");
                let name = self.expect_ident()?;
                let ty = if self.eat(&Tok::Colon) { Some(self.parse_strict_type(structs, enums)?.0) } else { None };
                self.expect(&Tok::Eq)?;
                let init = self.parse_expr_with_enums(structs, enums)?;
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::Let { name, ty, init });
            } else if self.eat_kw("return") {
                let val = if matches!(self.peek(), Tok::RBrace | Tok::Semi) { None } else { Some(self.parse_expr_with_enums(structs, enums)?) };
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::Return(val));
            } else if let Tok::Label(lbl) = self.peek().clone() {
                self.next();
                self.expect(&Tok::Colon)?;
                if self.eat_kw("while") {
                    stmts.push(self.parse_while_rest(Some(lbl), structs)?);
                } else if self.eat_kw("for") {
                    stmts.push(self.parse_for_rest(Some(lbl), structs)?);
                } else {
                    return Err(format!("expected `while` or `for` after loop label `'{lbl}`"));
                }
            } else if self.eat_kw("while") {
                stmts.push(self.parse_while_rest(None, structs)?);
            } else if self.eat_kw("for") {
                stmts.push(self.parse_for_rest(None, structs)?);
            } else if self.eat_kw("break") {
                let lbl = if let Tok::Label(l) = self.peek().clone() { self.next(); Some(l) } else { None };
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::Break(lbl));
            } else if self.eat_kw("continue") {
                let lbl = if let Tok::Label(l) = self.peek().clone() { self.next(); Some(l) } else { None };
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::Continue(lbl));
            } else if self.eat_kw("if") {
                if self.eat_kw("let") {
                    let pat = self.parse_pat()?;
                    self.expect(&Tok::Eq)?;
                    let scrutinee = self.parse_expr_with_enums(structs, enums)?;
                    let then_b = self.parse_block_with_enums(structs, enums)?;
                    let else_b = if self.eat_kw("else") {
                        if matches!(self.peek(), Tok::Ident(s) if s == "if") {
                            let nested = self.parse_atom(structs)?;
                            Some(AstBlock { stmts: Vec::new(), tail: Some(Box::new(nested)) })
                        } else { Some(self.parse_block_with_enums(structs, enums)?) }
                    } else { None };
                    let had_semi = self.eat(&Tok::Semi);
                    if !had_semi && matches!(self.peek(), Tok::RBrace) {
                        tail = Some(Box::new(AstExpr::IfLet { pat, scrutinee: Box::new(scrutinee), then_b, else_b }));
                        break;
                    }
                    stmts.push(AstStmt::IfLet { pat, scrutinee, then_b, else_b });
                    continue;
                }
                let cond = self.parse_expr_with_enums(structs, enums)?;
                let then_b = self.parse_block_with_enums(structs, enums)?;
                let else_b = if self.eat_kw("else") {
                    if matches!(self.peek(), Tok::Ident(s) if s == "if") {
                        let nested = self.parse_atom(structs)?;
                        Some(AstBlock { stmts: Vec::new(), tail: Some(Box::new(nested)) })
                    } else { Some(self.parse_block_with_enums(structs, enums)?) }
                } else { None };
                let had_semi = self.eat(&Tok::Semi);
                if !had_semi && matches!(self.peek(), Tok::RBrace) {
                    tail = Some(Box::new(AstExpr::If { cond: Box::new(cond), then_b, else_b }));
                    break;
                }
                stmts.push(AstStmt::If { cond, then_b, else_b });
            } else if self.eat_kw("assert") {
                let p = self.parse_expr_with_enums(structs, enums)?;
                let witnesses = self.parse_optional_by_witness(structs)?;
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::Assert { pred: p, witnesses });
            } else if matches!(self.peek(), Tok::Ident(s) if s == "witness")
                && !matches!(
                    self.peek_at(1),
                    Tok::LParen
                        | Tok::Eq
                        | Tok::Dot
                        | Tok::LBracket
                        | Tok::ColonColon
                        | Tok::Semi
                        | Tok::RBrace
                        | Tok::RParen
                        | Tok::Comma
                        | Tok::Plus
                        | Tok::Star
                        | Tok::Slash
                        | Tok::Percent
                        | Tok::EqEq
                        | Tok::Ne
                        | Tok::Lt
                        | Tok::Le
                        | Tok::Gt
                        | Tok::Ge
                        | Tok::AndAnd
                        | Tok::OrOr
                        | Tok::Amp
                        | Tok::Pipe
                        | Tok::Caret
                        | Tok::Shl
                        | Tok::Shr
                        | Tok::FatArrow
                        | Tok::Eof
                )
            {
                self.next();
                let mut exprs = vec![self.parse_expr_with_enums(structs, enums)?];
                while self.eat(&Tok::Comma) {
                    exprs.push(self.parse_expr_with_enums(structs, enums)?);
                }
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::Witness(exprs));
            } else if self.eat_kw("check") {
                let c = self.parse_expr_with_enums(structs, enums)?;
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::Check(c));
            } else if self.at_reveal() || matches!(self.peek(), Tok::Ident(w) if w == "use_lemma") {
                let prefix = if self.at_reveal() { REVEAL } else { "" };
                self.next();
                let name = format!("{prefix}{}", self.expect_ident()?);
                self.expect(&Tok::LParen)?;
                let mut args = Vec::new();
                if !self.eat(&Tok::RParen) {
                    loop { args.push(self.parse_expr_with_enums(structs, enums)?); if !self.eat(&Tok::Comma) { break; } }
                    self.expect(&Tok::RParen)?;
                }
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::UseLemma { name, args });
            } else if matches!(self.peek(), Tok::Ident(_)) && matches!(self.peek_at(1), Tok::Eq) {
                let name = self.expect_ident()?;
                self.expect(&Tok::Eq)?;
                let val = self.parse_expr_with_enums(structs, enums)?;
                let _ = self.eat(&Tok::Semi);
                stmts.push(AstStmt::AssignVar { name, val });
            } else {
                let expr = self.parse_expr_with_enums(structs, enums)?;
                if let AstExpr::Index(base, idx) = &expr {
                    if self.eat(&Tok::Eq) {
                        let val = self.parse_expr_with_enums(structs, enums)?;
                        let _ = self.eat(&Tok::Semi);
                        match base.as_ref() {
                            AstExpr::Var(arr) => {
                                stmts.push(AstStmt::AssignIdx { arr: arr.clone(), idx: (**idx).clone(), val });
                            }
                            AstExpr::Field(_, _) => {
                                let Some((root, path)) = extract_ast_field_chain(base) else {
                                    return Err("indexed assignment requires named array or struct buffer field".into());
                                };
                                stmts.push(AstStmt::AssignFieldIdx { base: root, path, idx: (**idx).clone(), val });
                            }
                            _ => return Err("indexed assignment requires named array or struct buffer field".into()),
                        }
                        continue;
                    }
                }
                if let AstExpr::Field(_, _) = &expr {
                    if self.eat(&Tok::Eq) {
                        let Some((root, path)) = extract_ast_field_chain(&expr) else {
                            return Err("field assignment requires named struct var or field path".into());
                        };
                        let val = self.parse_expr_with_enums(structs, enums)?;
                        let _ = self.eat(&Tok::Semi);
                        stmts.push(AstStmt::AssignField { base: root, path, val });
                        continue;
                    }
                }
                let had_semi = self.eat(&Tok::Semi);
                if !had_semi && matches!(self.peek(), Tok::RBrace) {
                    tail = Some(Box::new(expr));
                    break;
                }
                stmts.push(AstStmt::Expr(expr));
            }
        }
        self.expect(&Tok::RBrace)?;
        Ok(AstBlock { stmts, tail })
    }

    fn parse_while_rest(&mut self, label: Option<String>, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstStmt, String> {
        let cond = self.parse_expr(structs)?;
        let mut invariants = Vec::new();
        let mut decreases = None;
        while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
            if self.eat_kw("invariant") { invariants.push(self.parse_expr(structs)?); }
            else if self.eat_kw("decreases") { decreases = Some(self.parse_expr(structs)?); }
            else { return Err(format!("unexpected token `{:?}` in while header", self.peek())); }
        }
        let body = self.parse_block(structs)?;
        Ok(AstStmt::While { label, cond, invariants, decreases, body })
    }

    fn parse_for_rest(&mut self, label: Option<String>, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstStmt, String> {
        let var = self.expect_ident()?;
        if !self.eat_kw("in") { return Err("expected `in` in `for`".into()); }
        let lo = self.parse_expr(structs)?;
        if matches!(self.peek(), Tok::DotDotEq) {
            return Err("`for` range loops use exclusive `..` (not `..=`)".into());
        }
        self.expect(&Tok::DotDot)?;
        let hi = self.parse_expr(structs)?;
        let mut invariants = Vec::new();
        while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
            if self.eat_kw("invariant") { invariants.push(self.parse_expr(structs)?); }
            else { return Err(format!("unexpected token `{:?}` in for header", self.peek())); }
        }
        let body = self.parse_block(structs)?;
        Ok(AstStmt::ForRange { label, var, lo, hi, invariants, body })
    }

    pub(super) fn parse_expr_with_enums(
        &mut self,
        structs: &BTreeMap<String, ParsedStruct>,
        _enums: &BTreeMap<String, EnumSchema>,
    ) -> Result<AstExpr, String> {
        self.parse_expr(structs)
    }

    pub(super) fn parse_block(&mut self, structs: &BTreeMap<String, ParsedStruct>) -> Result<AstBlock, String> {
        let enums = self.enums.clone();
        self.parse_block_with_enums(structs, &enums)
    }

    pub(super) fn parse_proof_steps(&mut self, lctx: &LiftCtx, structs: &BTreeMap<String, ParsedStruct>) -> Result<Vec<Step>, String> {
        let mut lctx = lctx.clone();
        self.expect(&Tok::LBrace)?;
        let mut steps = Vec::new();
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            while self.eat(&Tok::Semi) {}
            if matches!(self.peek(), Tok::RBrace) { break; }
            let kw = self.expect_ident()?;
            match kw.as_str() {
                "omega" | "simp" | "induction_chunk16" => steps.push(Step::Omega),
                "sorry" => steps.push(Step::Sorry),
                "intro" => {
                    let v = self.expect_ident()?;
                    lctx.local_names.insert(v.clone());
                    steps.push(Step::Intro(v));
                }
                "witness" => {
                    let e = self.parse_expr(structs)?;
                    let mut reqs = Vec::new();
                    lctx.collect_spec_call_reqs(&e, &mut reqs)?;
                    let req_opt = if reqs.is_empty() { None } else { Some(crate::Formula::and_f(reqs)) };
                    steps.push(Step::Witness(lctx.lift_term(&e)?, req_opt));
                }
                "assert" => {
                    let e = self.parse_expr(structs)?;
                    let wexprs = self.parse_optional_by_witness(structs)?;
                    let mut reqs = Vec::new();
                    lctx.collect_spec_call_reqs(&e, &mut reqs)?;
                    let mut ws = Vec::with_capacity(wexprs.len());
                    for we in &wexprs {
                        lctx.collect_spec_call_reqs(we, &mut reqs)?;
                        ws.push(lctx.lift_term(we)?);
                    }
                    let req_opt = if reqs.is_empty() { None } else { Some(crate::Formula::and_f(reqs)) };
                    steps.push(Step::Assert(lctx.lift_formula(&e)?, ws, req_opt));
                }
                "use_lemma" | "reveal" => {
                    let prefix = if kw == "reveal" { REVEAL } else { "" };
                    let lname = format!("{prefix}{}", self.expect_ident()?);
                    self.expect(&Tok::LParen)?;
                    let mut args = Vec::new();
                    let mut reqs = Vec::new();
                    if !self.eat(&Tok::RParen) {
                        loop {
                            let e = self.parse_expr(structs)?;
                            lctx.collect_spec_call_reqs(&e, &mut reqs)?;
                            args.push(lctx.lift_term(&e)?);
                            if !self.eat(&Tok::Comma) { break; }
                        }
                        self.expect(&Tok::RParen)?;
                    }
                    let req_opt = if reqs.is_empty() { None } else { Some(crate::Formula::and_f(reqs)) };
                    steps.push(Step::UseLemma(lname, args, req_opt));
                }
                "by_cases" => {
                    let e = self.parse_expr(structs)?;
                    let mut reqs = Vec::new();
                    lctx.collect_spec_call_reqs(&e, &mut reqs)?;
                    let req_opt = if reqs.is_empty() { None } else { Some(crate::Formula::and_f(reqs)) };
                    let cond = lctx.lift_formula(&e)?;
                    if matches!(self.peek(), Tok::LBrace) {
                        let tb = self.parse_proof_steps(&lctx, structs)?;
                        if !self.eat_kw("else") { return Err("braced `by_cases` requires `else`".into()); }
                        let eb = self.parse_proof_steps(&lctx, structs)?;
                        steps.push(Step::ByCases(cond, req_opt, tb, Some(eb)));
                    } else {
                        steps.push(Step::ByCases(cond, req_opt, Vec::new(), None));
                    }
                }
                "induction" => {
                    let var = self.expect_ident()?;
                    let base = self.parse_proof_steps(&lctx, structs)?;
                    if !self.eat_kw("step") { return Err("`induction` requires `step { ... }`".into()); }
                    let step = self.parse_proof_steps(&lctx, structs)?;
                    steps.push(Step::Induction(var, base, step));
                }
                other => return Err(format!("unknown proof step `{other}`")),
            }
        }
        self.expect(&Tok::RBrace)?;
        Ok(steps)
    }
}
