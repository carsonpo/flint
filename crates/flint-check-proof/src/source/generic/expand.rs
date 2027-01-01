//! Monomorphization state, AST-level type inference, template instantiation, and call rewriting.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::BigInt;

use super::super::lift::{arm_join, literal_range, union, value_arms};
use super::super::ast::{
    AstBin, AstBlock, AstExpr, AstPat, AstStmt, FnContract, IntTy, ParsedGenericFn, ParsedPureFn,
    ParsedSource, RawTy,
};
use super::subst::{parse_instantiated_proof_steps, subst_ast_block, subst_ast_expr, subst_raw_ty};
use super::types::{
    format_raw_ty, has_unresolved_raw, int_ty_to_raw_ty, is_bare_int_ast, lower_concrete_param_ty,
    lower_concrete_ret_ty, mangle_generic_name, normalize_raw_ty, param_kind_to_raw_ty,
    raw_ty_depth, ret_ty_to_raw_ty, unify_raw,
};

pub(super) const MAX_CHECKER_MONO_INSTANTIATIONS: usize = 4096;
pub(super) const MAX_CHECKER_MONO_DEPTH: usize = 32;

pub(super) type RawGenericStructDef = (Vec<String>, Vec<(String, RawTy)>);

#[derive(Clone, Debug)]
pub(super) struct UnprovenGenericFn {
    pub(super) type_params: Vec<String>,
    pub(super) params: Vec<(String, RawTy)>,
    pub(super) ret_ty: RawTy,
    pub(super) body_start: usize,
}

#[derive(Clone, Debug)]
pub(super) struct UnprovenGenericMethod {
    pub(super) impl_tparams: Vec<String>,
    pub(super) fn_tparams: Vec<String>,
    pub(super) params: Vec<(String, RawTy)>,
    pub(super) ret_ty: RawTy,
    pub(super) body_start: usize,
}

pub(super) struct MonoState<'a> {
    pub(super) parsed: &'a mut ParsedSource,
    /// All concrete function signatures `(param_tys, ret_ty)` for type inference.
    pub(super) fn_sigs: BTreeMap<String, (Vec<RawTy>, RawTy)>,
    /// All concrete method signatures `(param_tys, ret_ty)` for type inference.
    pub(super) method_sigs: BTreeMap<(String, String), (Vec<RawTy>, RawTy)>,
    /// All concrete struct field types.
    pub(super) struct_fields: BTreeMap<String, Vec<(String, RawTy)>>,
    /// All generic struct definitions: `name -> (type_params, fields)`.
    pub(super) generic_structs: BTreeMap<String, RawGenericStructDef>,
    /// The names of the types with a `linear` declaration.
    pub(super) linear_types: BTreeSet<String>,
    /// Top-level `const` types.
    pub(super) const_tys: BTreeMap<String, RawTy>,
    /// Generic verified templates (or templates transitively calling them).
    pub(super) verified_templates: BTreeMap<String, ParsedGenericFn>,
    /// All unproven generic free functions (with token start of their body `{`).
    pub(super) unproven_generic_fns: BTreeMap<String, UnprovenGenericFn>,
    /// All generic impl/method templates: `(type_name, method_name) -> template`.
    pub(super) generic_methods: BTreeMap<(String, String), UnprovenGenericMethod>,
    /// Queued `(fn_name, concrete_args)` calls to unproven generics discovered inside verified ASTs.
    pub(super) pending_unproven_calls: VecDeque<(String, Vec<RawTy>)>,
    pub(super) instantiated_templates: BTreeSet<String>,
    pub(super) instantiated_names: BTreeSet<String>,
    pub(super) worklist: VecDeque<String>,
}

impl<'a> MonoState<'a> {
    fn is_linear(&self, ty: &RawTy) -> bool {
        match ty {
            RawTy::Buf(_) => true,
            RawTy::Named(n) => self.linear_types.contains(n),
            RawTy::Generic { name, args } => {
                name == "Box" || self.linear_types.contains(name) || args.iter().any(|a| self.is_linear(a))
            }
            _ => false,
        }
    }

    /// The type of `.pop()` on a buffer of `elem`: an `Option` for a linear element, because an
    /// empty buffer has no such value to give.
    pub(super) fn popped_ty(&self, elem: &RawTy) -> RawTy {
        if self.is_linear(elem) {
            RawTy::Generic { name: "Option".to_string(), args: vec![elem.clone()] }
        } else {
            elem.clone()
        }
    }

    /// The type of `whole`, a value that `parts` give together: operands of an operator (the wider
    /// integer type wins; at equal width, the signed one) or, for `arms`, the type that contains
    /// them all. An expression of literals only has no type unless `bare` is set.
    fn joined_ty(&self, arms: bool, parts: &[&AstExpr], whole: &AstExpr, env: &BTreeMap<String, RawTy>, bare: bool) -> Option<RawTy> {
        if !bare && literal_range(whole).is_some() {
            return None;
        }
        let tys: Vec<Option<RawTy>> = parts.iter().map(|e| self.infer_ast_ty(e, env, bare)).collect();
        let first_known = || tys.iter().flatten().next().cloned();
        let (mut typed, mut lits): (Option<IntTy>, Option<(BigInt, BigInt)>) = (None, None);
        for (e, t) in parts.iter().zip(&tys) {
            if let Some(r) = literal_range(e) {
                lits = Some(match lits { Some(p) => union(p, r), None => r });
                continue;
            }
            let int = match t { Some(RawTy::Named(n)) => IntTy::from_name(n).filter(|t| *t != IntTy::Bool), _ => None };
            let Some(t) = int else { return first_known(); };
            typed = Some(match typed {
                None => t,
                Some(p) if arms => arm_join(p, t),
                Some(p) if (t.bits(), t.is_signed()) > (p.bits(), p.is_signed()) => t,
                Some(p) => p,
            });
        }
        let ty = match (typed, lits) {
            (Some(t), Some((lo, hi))) if arms && !t.contains_range(&lo, &hi) => {
                arm_join(t, if lo.is_neg() { IntTy::I64 } else { IntTy::U64 })
            }
            (Some(t), _) => t,
            (None, Some((lo, _))) if lo.is_neg() => IntTy::I64,
            (None, Some(_)) => IntTy::U64,
            (None, None) => return first_known(),
        };
        Some(RawTy::Named(ty.as_str().to_string()))
    }

    fn infer_ast_ty(&self, e: &AstExpr, env: &BTreeMap<String, RawTy>, include_bare_int: bool) -> Option<RawTy> {
        match e {
            AstExpr::Byte(_) => Some(RawTy::Named("u8".into())),
            AstExpr::Int(v) => {
                if !include_bare_int {
                    return None;
                }
                if *v > BigInt::u64_max() {
                    Some(RawTy::Named("u128".to_string()))
                } else {
                    Some(RawTy::Named("u64".to_string()))
                }
            }
            AstExpr::Bool(_) => Some(RawTy::Named("bool".to_string())),
            AstExpr::Var(n) | AstExpr::Old(n) => {
                env.get(n).cloned().or_else(|| self.const_tys.get(n).cloned())
            }
            AstExpr::OldPath(root, path) => {
                let mut cur = env.get(root)?.clone();
                for seg in path {
                    if let RawTy::Named(sn) = cur {
                        cur = self.struct_fields.get(&sn)?.iter().find(|(n, _)| n == seg)?.1.clone();
                    } else {
                        return None;
                    }
                }
                Some(cur)
            }
            AstExpr::Field(base, f) => {
                let bt = self.infer_ast_ty(base, env, include_bare_int)?;
                match (&bt, f.as_str()) {
                    (RawTy::Slice(_) | RawTy::Buf(_) | RawTy::Array(_, _), "len")
                    | (RawTy::Buf(_), "cap") => Some(RawTy::Named("usize".to_string())),
                    (RawTy::Named(s), "len") if s == "str" => Some(RawTy::Named("usize".to_string())),
                    (RawTy::Named(sn), fname) => {
                        self.struct_fields.get(sn)?.iter().find(|(n, _)| n == fname).map(|(_, t)| t.clone())
                    }
                    (RawTy::Generic { name: sn, args: sargs }, fname) => {
                        let (tps, fs) = self.generic_structs.get(sn)?;
                        if tps.len() != sargs.len() {
                            return None;
                        }
                        let subst: BTreeMap<String, RawTy> =
                            tps.iter().cloned().zip(sargs.iter().cloned()).collect();
                        let (_, ft) = fs.iter().find(|(n, _)| n == fname)?;
                        Some(subst_raw_ty(ft, &subst))
                    }
                    _ => None,
                }
            }
            AstExpr::Index(base, _) => match self.infer_ast_ty(base, env, include_bare_int)? {
                RawTy::Slice(et) | RawTy::Buf(et) | RawTy::Array(_, et) => Some(*et),
                RawTy::Named(s) if s == "str" => Some(RawTy::Named("u8".to_string())),
                _ => None,
            },
            AstExpr::SliceRange(base, _, _) => match self.infer_ast_ty(base, env, include_bare_int)? {
                RawTy::Slice(et) | RawTy::Buf(et) | RawTy::Array(_, et) => Some(RawTy::Slice(et)),
                RawTy::Named(s) if s == "str" => Some(RawTy::Slice(Box::new(RawTy::Named("u8".to_string())))),
                other => Some(other),
            },
            AstExpr::Cast(_, ty_name) => Some(RawTy::Named(ty_name.clone())),
            AstExpr::Neg(inner) => match inner.as_ref() {
                AstExpr::Int(v) => {
                    if !include_bare_int {
                        return None;
                    }
                    if *v > BigInt::from_i128(1i128 << 63) {
                        Some(RawTy::Named("i128".to_string()))
                    } else {
                        Some(RawTy::Named("i64".to_string()))
                    }
                }
                _ => self.infer_ast_ty(inner, env, include_bare_int),
            },
            AstExpr::Not(inner) => match self.infer_ast_ty(inner, env, include_bare_int) {
                Some(RawTy::Named(n)) if n == "bool" || IntTy::from_name(&n).is_some() => {
                    Some(RawTy::Named(n))
                }
                _ => None,
            },
            AstExpr::Cmp(..) | AstExpr::Logic { .. } | AstExpr::Implies(..) | AstExpr::Forall { .. } | AstExpr::Exists { .. } => {
                Some(RawTy::Named("bool".to_string()))
            }
            AstExpr::Bin(AstBin::Shl | AstBin::Shr, a, _) => self.joined_ty(false, &[a], e, env, include_bare_int),
            AstExpr::Bin(_, a, b) => self.joined_ty(false, &[a, b], e, env, include_bare_int),
            AstExpr::Min(a, b) | AstExpr::Max(a, b) => self.joined_ty(true, &[a, b], e, env, include_bare_int),
            AstExpr::If { .. } | AstExpr::IfLet { .. } | AstExpr::Match { .. } => {
                self.joined_ty(true, &value_arms(e), e, env, include_bare_int)
            }
            AstExpr::StructLit { name, .. } => Some(RawTy::Named(name.clone())),
            AstExpr::EnumLit { enum_name, .. } => Some(RawTy::Named(enum_name.clone())),
            AstExpr::ArrayLit(_) | AstExpr::ArrayRepeat(..) => None,
            AstExpr::Call { callee, type_args, args } => match callee.as_str() {
                "cmp_ord" => Some(RawTy::Named("i32".to_string())),
                "u8xN::lanes" => Some(RawTy::Named("usize".to_string())),
                "trailing_zeros" => Some(RawTy::Named("u64".to_string())),
                "Buf::new" | "Buf::with_cap" | "Buf::zeros" => {
                    type_args.first().map(|t| RawTy::Buf(Box::new(normalize_raw_ty(t))))
                }
                "BufU8::new" | "BufU8::with_cap" | "BufU8::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("u8".to_string()))))
                }
                "BufU16::new" | "BufU16::with_cap" | "BufU16::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("u16".to_string()))))
                }
                "BufU32::new" | "BufU32::with_cap" | "BufU32::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("u32".to_string()))))
                }
                "BufU64::new" | "BufU64::with_cap" | "BufU64::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("u64".to_string()))))
                }
                "BufU128::new" | "BufU128::with_cap" | "BufU128::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("u128".to_string()))))
                }
                "BufUsize::new" | "BufUsize::with_cap" | "BufUsize::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("usize".to_string()))))
                }
                "BufI8::new" | "BufI8::with_cap" | "BufI8::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("i8".to_string()))))
                }
                "BufI16::new" | "BufI16::with_cap" | "BufI16::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("i16".to_string()))))
                }
                "BufI32::new" | "BufI32::with_cap" | "BufI32::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("i32".to_string()))))
                }
                "BufI64::new" | "BufI64::with_cap" | "BufI64::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("i64".to_string()))))
                }
                "BufI128::new" | "BufI128::with_cap" | "BufI128::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("i128".to_string()))))
                }
                "BufF32::new" | "BufF32::with_cap" | "BufF32::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("f32".to_string()))))
                }
                "BufF64::new" | "BufF64::with_cap" | "BufF64::zeros" => {
                    Some(RawTy::Buf(Box::new(RawTy::Named("f64".to_string()))))
                }
                "Some" | "Option::Some" if args.len() == 1 => {
                    let inner = self.infer_ast_ty(&args[0].expr, env, include_bare_int)?;
                    Some(RawTy::Generic { name: "Option".to_string(), args: vec![inner] })
                }
                _ => {
                    if let Some(rest) = callee.strip_prefix("Buf<") {
                        if let Some((et, meth)) = rest.split_once(">::") {
                            if matches!(meth, "new" | "with_cap" | "zeros") {
                                return Some(RawTy::Buf(Box::new(RawTy::Named(et.to_string()))));
                            }
                        }
                    }
                    if let Some((_, r)) = self.fn_sigs.get(callee) {
                        return Some(r.clone());
                    }
                    if let Some((tn, mn)) = callee.split_once("::") {
                        if let Some((_, r)) = self.method_sigs.get(&(tn.to_string(), mn.to_string())) {
                            return Some(r.clone());
                        }
                    }
                    if let Some(ug) = self.unproven_generic_fns.get(callee) {
                        let mut subst = BTreeMap::new();
                        if !type_args.is_empty() && type_args.len() == ug.type_params.len() {
                            for (tp, ta) in ug.type_params.iter().zip(type_args.iter()) {
                                subst.insert(tp.clone(), normalize_raw_ty(ta));
                            }
                        } else {
                            for (a, (_, pty)) in args.iter().zip(ug.params.iter()) {
                                if !is_bare_int_ast(&a.expr) {
                                    if let Some(at) = self.infer_ast_ty(&a.expr, env, false) {
                                        unify_raw(pty, &at, &ug.type_params, &mut subst);
                                    }
                                }
                            }
                            if include_bare_int {
                                for (a, (_, pty)) in args.iter().zip(ug.params.iter()) {
                                    if let Some(at) = self.infer_ast_ty(&a.expr, env, true) {
                                        unify_raw(pty, &at, &ug.type_params, &mut subst);
                                    }
                                }
                            }
                        }
                        if ug.type_params.iter().all(|tp| subst.contains_key(tp)) {
                            return Some(subst_raw_ty(&ug.ret_ty, &subst));
                        }
                    }
                    None
                }
            },
            AstExpr::MethodCall { recv, method, .. } => {
                let rt = self.infer_ast_ty(recv, env, include_bare_int)?;
                match (method.as_str(), &rt) {
                    ("as_slice" | "slice", RawTy::Buf(et) | RawTy::Slice(et) | RawTy::Array(_, et)) => {
                        Some(RawTy::Slice(et.clone()))
                    }
                    ("pop", RawTy::Buf(et)) => Some(self.popped_ty(et)),
                    ("pop_opt", RawTy::Buf(et)) => {
                        Some(RawTy::Generic { name: "Option".to_string(), args: vec![(**et).clone()] })
                    }
                    ("as_bytes", RawTy::Named(s)) if s == "str" => {
                        Some(RawTy::Slice(Box::new(RawTy::Named("u8".to_string()))))
                    }
                    ("load_u32_le", _) => Some(RawTy::Named("u32".to_string())),
                    ("load_u64_le", _) => Some(RawTy::Named("u64".to_string())),
                    ("is_some" | "is_none" | "is_ok" | "is_err", _) => Some(RawTy::Named("bool".to_string())),
                    (_, RawTy::Named(sn)) => self.method_sigs.get(&(sn.clone(), method.clone())).map(|(_, r)| r.clone()),
                    _ => None,
                }
            }
            AstExpr::Block(b) => b.tail.as_deref().and_then(|t| self.infer_ast_ty(t, env, include_bare_int)),
        }
    }

    pub(super) fn instantiate_verified_template(&mut self, name: &str, raw_args: &[RawTy]) -> Result<String, String> {
        let norm_args: Vec<RawTy> = raw_args.iter().map(normalize_raw_ty).collect();
        let depth = 1 + norm_args.iter().map(raw_ty_depth).max().unwrap_or(0);
        if depth > MAX_CHECKER_MONO_DEPTH {
            return Err(format!("source-binding FAIL: generic instantiation depth limit exceeded for `{name}`"));
        }
        let mangled = mangle_generic_name(name, &norm_args);
        self.instantiated_templates.insert(name.to_string());
        if self.instantiated_names.contains(&mangled) {
            return Ok(mangled);
        }
        if self.instantiated_names.len() >= MAX_CHECKER_MONO_INSTANTIATIONS {
            return Err(format!("source-binding FAIL: generic instantiation limit exceeded for `{name}`"));
        }
        let Some(tmpl) = self.verified_templates.get(name).cloned() else {
            return Ok(name.to_string());
        };
        if tmpl.type_params.len() != norm_args.len() {
            return Err(format!(
                "source-binding FAIL: generic fn `{name}` expects {} type arg(s), got {}",
                tmpl.type_params.len(),
                norm_args.len()
            ));
        }

        // Strictly validate every concrete type argument against the verified allowlist!
        for (tp, carg) in tmpl.type_params.iter().zip(norm_args.iter()) {
            if let Err(reason) = lower_concrete_param_ty(carg, &self.parsed.structs, &self.parsed.enums) {
                return Err(format!(
                    "source-binding FAIL: verified generic fn `{name}` instantiated with `{tp} = {}`: {reason}",
                    format_raw_ty(carg)
                ));
            }
        }

        self.instantiated_names.insert(mangled.clone());
        let subst: BTreeMap<String, RawTy> = tmpl
            .type_params
            .iter()
            .cloned()
            .zip(norm_args.iter().cloned())
            .collect();

        let mut params = Vec::with_capacity(tmpl.params.len());
        let mut param_raws = Vec::with_capacity(tmpl.params.len());
        let mut sig_parts = Vec::with_capacity(tmpl.params.len());
        for (pn, pty, is_io) in &tmpl.params {
            let ct = subst_raw_ty(pty, &subst);
            let (pk, ty_s) = lower_concrete_param_ty(&ct, &self.parsed.structs, &self.parsed.enums)
                .map_err(|e| format!("source-binding FAIL: generic fn `{mangled}` param `{pn}`: {e}"))?;
            sig_parts.push(if *is_io { format!("inout {pn}: {ty_s}") } else { format!("{pn}: {ty_s}") });
            params.push((pn.clone(), pk, *is_io));
            param_raws.push(ct);
        }
        let concrete_ret_raw = subst_raw_ty(&tmpl.ret_ty, &subst);
        let (ret_ty, ret_sig) = lower_concrete_ret_ty(&concrete_ret_raw, &self.parsed.structs, &self.parsed.enums)
            .map_err(|e| format!("source-binding FAIL: generic fn `{mangled}` return type: {e}"))?;

        let mut requires = Vec::with_capacity(tmpl.requires.len());
        for r in &tmpl.requires {
            requires.push(subst_ast_expr(r, &subst, &self.parsed.structs, &self.parsed.enums)?);
        }
        let mut ensures = Vec::with_capacity(tmpl.ensures.len());
        for e in &tmpl.ensures {
            ensures.push(subst_ast_expr(e, &subst, &self.parsed.structs, &self.parsed.enums)?);
        }
        let decreases = match &tmpl.decreases {
            Some(d) => Some(subst_ast_expr(d, &subst, &self.parsed.structs, &self.parsed.enums)?),
            None => None,
        };

        let contract = FnContract {
            display_name: mangled.clone(),
            short_name: mangled.clone(),
            params: params.clone(),
            ret_ty: ret_ty.clone(),
            has_effects: tmpl.has_effects,
            has_proof: tmpl.has_proof,
            requires: requires.clone(),
            ensures: ensures.clone(),
            decreases: decreases.clone(),
        };

        self.fn_sigs.insert(mangled.clone(), (param_raws, concrete_ret_raw));
        self.parsed.fn_contracts.insert(mangled.clone(), contract);
        self.parsed.fn_names.insert(mangled.clone());
        self.parsed.generic_instance_origins.insert(mangled.clone(), name.to_string());

        let is_verified = tmpl.has_proof || !tmpl.ensures.is_empty() || tmpl.decreases.is_some();
        if is_verified {
            self.parsed.verified_fn_names.insert(mangled.clone());
        }

        if !tmpl.has_proof {
            if tmpl.decreases.is_some() {
                return Err(format!("source-binding FAIL: `decreases` on generic fn `{mangled}` requires a `proof` block"));
            }
            if is_verified {
                self.parsed.fn_parse_reasons.insert(mangled.clone(), "fn missing proof block".into());
            }
            return Ok(mangled);
        }
        if tmpl.has_disallowed_effects {
            self.parsed.fn_parse_reasons.insert(mangled.clone(), "verified fn may only declare `with {}` or `with { Alloc }`".into());
            return Ok(mangled);
        }

        let body = match &tmpl.body {
            Ok(b) => subst_ast_block(b, &subst, &self.parsed.structs, &self.parsed.enums)?,
            Err(reason) => {
                self.parsed.fn_parse_reasons.insert(mangled.clone(), reason.clone());
                return Ok(mangled);
            }
        };

        let steps = parse_instantiated_proof_steps(
            &tmpl.proof_toks,
            &subst,
            &params,
            &ret_ty,
            self.parsed,
        )?;

        self.parsed.pure_fns.insert(
            mangled.clone(),
            ParsedPureFn {
                display_name: mangled.clone(),
                type_params: Vec::new(),
                param_sig: sig_parts.join(", "),
                ret_sig,
                params,
                ret_ty,
                requires,
                ensures,
                decreases,
                body,
                steps,
            },
        );
        self.worklist.push_back(mangled.clone());
        Ok(mangled)
    }

    fn rewrite_ast_block(
        &mut self,
        blk: &mut AstBlock,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
    ) -> Result<(), String> {
        let saved = env.clone();
        for s in &mut blk.stmts {
            self.rewrite_ast_stmt(s, env)?;
        }
        if let Some(t) = &mut blk.tail {
            self.rewrite_ast_expr(t, env, expected)?;
        }
        *env = saved;
        Ok(())
    }

    fn rewrite_ast_stmt(&mut self, s: &mut AstStmt, env: &mut BTreeMap<String, RawTy>) -> Result<(), String> {
        match s {
            AstStmt::Let { name, ty, init } => {
                let exp = ty.as_ref().map(param_kind_to_raw_ty);
                self.rewrite_ast_expr(init, env, exp.as_ref())?;
                if let Some(t) = exp.or_else(|| self.infer_ast_ty(init, env, true)) {
                    env.insert(name.clone(), t);
                }
            }
            AstStmt::AssignVar { name, val } => {
                let exp = env.get(name).cloned();
                self.rewrite_ast_expr(val, env, exp.as_ref())?;
            }
            AstStmt::AssignField { base, path, val } => {
                let exp = self.infer_ast_ty(&AstExpr::OldPath(base.clone(), path.clone()), env, false);
                self.rewrite_ast_expr(val, env, exp.as_ref())?;
            }
            AstStmt::AssignIdx { arr, idx, val } => {
                let us = RawTy::Named("usize".to_string());
                self.rewrite_ast_expr(idx, env, Some(&us))?;
                let exp = env.get(arr).and_then(|t| match t {
                    RawTy::Buf(et) | RawTy::Slice(et) | RawTy::Array(_, et) => Some((**et).clone()),
                    _ => None,
                });
                self.rewrite_ast_expr(val, env, exp.as_ref())?;
            }
            AstStmt::AssignFieldIdx { idx, val, .. } => {
                let us = RawTy::Named("usize".to_string());
                self.rewrite_ast_expr(idx, env, Some(&us))?;
                self.rewrite_ast_expr(val, env, None)?;
            }
            AstStmt::Return(Some(v)) => {
                let ret_exp = env.get("__ret__").cloned();
                self.rewrite_ast_expr(v, env, ret_exp.as_ref())?;
            }
            AstStmt::Return(None) | AstStmt::Break(_) | AstStmt::Continue(_) => {}
            AstStmt::If { cond, then_b, else_b } => {
                let bt = RawTy::Named("bool".to_string());
                self.rewrite_ast_expr(cond, env, Some(&bt))?;
                self.rewrite_ast_block(then_b, env, None)?;
                if let Some(eb) = else_b {
                    self.rewrite_ast_block(eb, env, None)?;
                }
            }
            AstStmt::IfLet { scrutinee, then_b, else_b, .. } => {
                self.rewrite_ast_expr(scrutinee, env, None)?;
                self.rewrite_ast_block(then_b, env, None)?;
                if let Some(eb) = else_b {
                    self.rewrite_ast_block(eb, env, None)?;
                }
            }
            AstStmt::While { cond, invariants, decreases, body, .. } => {
                let bt = RawTy::Named("bool".to_string());
                self.rewrite_ast_expr(cond, env, Some(&bt))?;
                for inv in invariants {
                    self.rewrite_ast_expr(inv, env, Some(&bt))?;
                }
                if let Some(d) = decreases {
                    self.rewrite_ast_expr(d, env, None)?;
                }
                self.rewrite_ast_block(body, env, None)?;
            }
            AstStmt::ForRange { var, lo, hi, invariants, body, .. } => {
                let us = RawTy::Named("usize".to_string());
                let bt = RawTy::Named("bool".to_string());
                self.rewrite_ast_expr(lo, env, Some(&us))?;
                self.rewrite_ast_expr(hi, env, Some(&us))?;
                let saved = env.clone();
                env.insert(var.clone(), us);
                for inv in invariants {
                    self.rewrite_ast_expr(inv, env, Some(&bt))?;
                }
                self.rewrite_ast_block(body, env, None)?;
                *env = saved;
            }
            AstStmt::Check(e) | AstStmt::Expr(e) => self.rewrite_ast_expr(e, env, None)?,
            AstStmt::Assert { pred, witnesses } => {
                let bt = RawTy::Named("bool".to_string());
                self.rewrite_ast_expr(pred, env, Some(&bt))?;
                for w in witnesses {
                    self.rewrite_ast_expr(w, env, None)?;
                }
            }
            AstStmt::Witness(ws) => {
                for w in ws {
                    self.rewrite_ast_expr(w, env, None)?;
                }
            }
            AstStmt::UseLemma { args, .. } => {
                for a in args {
                    self.rewrite_ast_expr(a, env, None)?;
                }
            }
        }
        Ok(())
    }

    fn rewrite_ast_expr(
        &mut self,
        e: &mut AstExpr,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
    ) -> Result<(), String> {
        match e {
            AstExpr::Field(b, _) | AstExpr::Neg(b) | AstExpr::Not(b) | AstExpr::Cast(b, _) => {
                self.rewrite_ast_expr(b, env, None)?;
            }
            AstExpr::Index(b, i) => {
                self.rewrite_ast_expr(b, env, None)?;
                let us = RawTy::Named("usize".to_string());
                self.rewrite_ast_expr(i, env, Some(&us))?;
            }
            AstExpr::SliceRange(b, lo, hi) => {
                self.rewrite_ast_expr(b, env, None)?;
                let us = RawTy::Named("usize".to_string());
                self.rewrite_ast_expr(lo, env, Some(&us))?;
                self.rewrite_ast_expr(hi, env, Some(&us))?;
            }
            AstExpr::Bin(_, a, b) | AstExpr::Min(a, b) | AstExpr::Max(a, b) => {
                self.rewrite_ast_expr(a, env, expected)?;
                let rexp = self.infer_ast_ty(a, env, false).or_else(|| expected.cloned());
                self.rewrite_ast_expr(b, env, rexp.as_ref())?;
            }
            AstExpr::Cmp(_, a, b) => {
                self.rewrite_ast_expr(a, env, None)?;
                let rexp = self.infer_ast_ty(a, env, false);
                self.rewrite_ast_expr(b, env, rexp.as_ref())?;
            }
            AstExpr::Logic { a, b, .. } | AstExpr::Implies(a, b) => {
                let bt = RawTy::Named("bool".to_string());
                self.rewrite_ast_expr(a, env, Some(&bt))?;
                self.rewrite_ast_expr(b, env, Some(&bt))?;
            }
            AstExpr::Forall { var, lo, hi, body, .. } | AstExpr::Exists { var, lo, hi, body, .. } => {
                let us = RawTy::Named("usize".to_string());
                let bt = RawTy::Named("bool".to_string());
                self.rewrite_ast_expr(lo, env, Some(&us))?;
                self.rewrite_ast_expr(hi, env, Some(&us))?;
                let saved = env.clone();
                env.insert(var.clone(), us);
                self.rewrite_ast_expr(body, env, Some(&bt))?;
                *env = saved;
            }
            AstExpr::MethodCall { recv, args, .. } => {
                self.rewrite_ast_expr(recv, env, None)?;
                for a in args {
                    self.rewrite_ast_expr(&mut a.expr, env, None)?;
                }
            }
            AstExpr::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    self.rewrite_ast_expr(fe, env, None)?;
                }
            }
            AstExpr::ArrayRepeat(v, _) => self.rewrite_ast_expr(v, env, None)?,
            AstExpr::EnumLit { payloads, .. } | AstExpr::ArrayLit(payloads) => {
                for pe in payloads {
                    self.rewrite_ast_expr(pe, env, None)?;
                }
            }
            AstExpr::Match { scrutinee, arms } => {
                self.rewrite_ast_expr(scrutinee, env, None)?;
                let scr_ty = self.infer_ast_ty(scrutinee, env, false);
                for arm in arms {
                    let saved = env.clone();
                    if let Some(ref st) = scr_ty {
                        self.bind_ast_pat(&arm.pat, st, env);
                    }
                    if let Some(g) = &mut arm.guard {
                        let bt = RawTy::Named("bool".to_string());
                        self.rewrite_ast_expr(g, env, Some(&bt))?;
                    }
                    self.rewrite_ast_expr(&mut arm.body, env, expected)?;
                    *env = saved;
                }
            }
            AstExpr::If { cond, then_b, else_b } => {
                let bt = RawTy::Named("bool".to_string());
                self.rewrite_ast_expr(cond, env, Some(&bt))?;
                self.rewrite_ast_block(then_b, env, expected)?;
                if let Some(eb) = else_b {
                    self.rewrite_ast_block(eb, env, expected)?;
                }
            }
            AstExpr::IfLet { pat, scrutinee, then_b, else_b } => {
                self.rewrite_ast_expr(scrutinee, env, None)?;
                let saved = env.clone();
                if let Some(st) = self.infer_ast_ty(scrutinee, env, false) {
                    self.bind_ast_pat(pat, &st, env);
                }
                self.rewrite_ast_block(then_b, env, expected)?;
                *env = saved;
                if let Some(eb) = else_b {
                    self.rewrite_ast_block(eb, env, expected)?;
                }
            }
            AstExpr::Block(b) => self.rewrite_ast_block(b, env, expected)?,
            AstExpr::Call { callee, type_args, args } => {
                if let Some(tmpl) = self.verified_templates.get(callee.as_str()).cloned() {
                    let had_explicit = !type_args.is_empty();
                    let cargs: Vec<RawTy> = if had_explicit {
                        type_args.iter().map(normalize_raw_ty).collect()
                    } else {
                        let mut subst = BTreeMap::new();
                        if let Some(exp) = expected {
                            unify_raw(&tmpl.ret_ty, exp, &tmpl.type_params, &mut subst);
                        }
                        for (a, (_, pty, _)) in args.iter_mut().zip(tmpl.params.iter()) {
                            let pexp = subst_raw_ty(pty, &subst);
                            let pexp_opt = if has_unresolved_raw(&pexp, &tmpl.type_params) {
                                None
                            } else {
                                Some(pexp)
                            };
                            self.rewrite_ast_expr(&mut a.expr, env, pexp_opt.as_ref())?;
                            if !is_bare_int_ast(&a.expr) {
                                if let Some(at) = self.infer_ast_ty(&a.expr, env, false) {
                                    unify_raw(pty, &at, &tmpl.type_params, &mut subst);
                                }
                            }
                        }
                        for (a, (_, pty, _)) in args.iter().zip(tmpl.params.iter()) {
                            if let Some(at) = self.infer_ast_ty(&a.expr, env, true) {
                                unify_raw(pty, &at, &tmpl.type_params, &mut subst);
                            }
                        }
                        let mut cargs = Vec::with_capacity(tmpl.type_params.len());
                        for tp in &tmpl.type_params {
                            if let Some(t) = subst.get(tp) {
                                cargs.push(t.clone());
                            } else {
                                return Err(format!(
                                    "cannot infer concrete type argument `{tp}` for call to generic verified function `{callee}`"
                                ));
                            }
                        }
                        cargs
                    };
                    let mangled = self.instantiate_verified_template(callee, &cargs)?;
                    if had_explicit {
                        let ptys = self.fn_sigs.get(&mangled).map(|(ps, _)| ps.clone());
                        for (i, a) in args.iter_mut().enumerate() {
                            let pe = ptys.as_ref().and_then(|ps| ps.get(i));
                            self.rewrite_ast_expr(&mut a.expr, env, pe)?;
                        }
                    }
                    *callee = mangled;
                    type_args.clear();
                    return Ok(());
                }
                if let Some(ug) = self.unproven_generic_fns.get(callee.as_str()).cloned() {
                    let mut subst = BTreeMap::new();
                    if !type_args.is_empty() && type_args.len() == ug.type_params.len() {
                        for (tp, ta) in ug.type_params.iter().zip(type_args.iter()) {
                            subst.insert(tp.clone(), normalize_raw_ty(ta));
                        }
                    } else {
                        if let Some(exp) = expected {
                            unify_raw(&ug.ret_ty, exp, &ug.type_params, &mut subst);
                        }
                        for (a, (_, pty)) in args.iter_mut().zip(ug.params.iter()) {
                            self.rewrite_ast_expr(&mut a.expr, env, None)?;
                            if !is_bare_int_ast(&a.expr) {
                                if let Some(at) = self.infer_ast_ty(&a.expr, env, false) {
                                    unify_raw(pty, &at, &ug.type_params, &mut subst);
                                }
                            }
                        }
                        for (a, (_, pty)) in args.iter().zip(ug.params.iter()) {
                            if let Some(at) = self.infer_ast_ty(&a.expr, env, true) {
                                unify_raw(pty, &at, &ug.type_params, &mut subst);
                            }
                        }
                    }
                    let mut cargs = Vec::with_capacity(ug.type_params.len());
                    for tp in &ug.type_params {
                        if let Some(t) = subst.get(tp) {
                            cargs.push(t.clone());
                        } else {
                            return Err(format!(
                                "cannot infer concrete type argument `{tp}` for call to generic function `{callee}`"
                            ));
                        }
                    }
                    self.pending_unproven_calls.push_back((callee.clone(), cargs));
                    return Ok(());
                }
                let ptys = self.fn_sigs.get(callee.as_str()).map(|(ps, _)| ps.clone());
                for (i, a) in args.iter_mut().enumerate() {
                    let pe = ptys.as_ref().and_then(|ps| ps.get(i));
                    self.rewrite_ast_expr(&mut a.expr, env, pe)?;
                }
            }
            AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_) | AstExpr::Var(_) | AstExpr::Old(_) | AstExpr::OldPath(_, _) => {}
        }
        Ok(())
    }

    fn bind_ast_pat(&self, pat: &AstPat, ty: &RawTy, env: &mut BTreeMap<String, RawTy>) {
        match pat {
            AstPat::Bind(name) if name != "_" => {
                env.insert(name.clone(), ty.clone());
            }
            AstPat::Variant { variant, binds, .. } => match ty {
                RawTy::Generic { name, args } if name == "Option" && args.len() == 1 => {
                    if variant == "Some" {
                        if let Some(b0) = binds.first() {
                            self.bind_ast_pat(b0, &args[0], env);
                        }
                    }
                }
                RawTy::Generic { name, args } if name == "Result" && args.len() == 2 => {
                    if variant == "Ok" {
                        if let Some(b0) = binds.first() {
                            self.bind_ast_pat(b0, &args[0], env);
                        }
                    } else if variant == "Err" {
                        if let Some(b0) = binds.first() {
                            self.bind_ast_pat(b0, &args[1], env);
                        }
                    }
                }
                RawTy::Named(en) => {
                    if let Some(schema) = self.parsed.enums.get(en) {
                        if let Some((_, ptys)) = schema.variant_info(variant) {
                            for (b, pt) in binds.iter().zip(ptys.iter()) {
                                self.bind_ast_pat(b, &int_ty_to_raw_ty(*pt), env);
                            }
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    pub(super) fn rewrite_pure_fn(&mut self, fname: &str) -> Result<(), String> {
        let Some(mut pf) = self.parsed.pure_fns.remove(fname) else {
            return Ok(());
        };
        let mut env: BTreeMap<String, RawTy> = BTreeMap::new();
        for (pn, pk, _) in &pf.params {
            env.insert(pn.clone(), param_kind_to_raw_ty(pk));
        }
        let ret_raw = ret_ty_to_raw_ty(&pf.ret_ty);
        if !matches!(ret_raw, RawTy::Void) {
            env.insert("__ret__".to_string(), ret_raw.clone());
        }
        let bt = RawTy::Named("bool".to_string());
        for r in &mut pf.requires {
            self.rewrite_ast_expr(r, &mut env, Some(&bt))?;
        }
        let prev_res = env.insert("result".to_string(), ret_raw.clone());
        for e in &mut pf.ensures {
            self.rewrite_ast_expr(e, &mut env, Some(&bt))?;
        }
        if let Some(old) = prev_res {
            env.insert("result".to_string(), old);
        } else {
            env.remove("result");
        }
        if let Some(d) = &mut pf.decreases {
            self.rewrite_ast_expr(d, &mut env, None)?;
        }
        let ret_exp = if matches!(ret_raw, RawTy::Void) { None } else { Some(ret_raw) };
        self.rewrite_ast_block(&mut pf.body, &mut env, ret_exp.as_ref())?;
        // Sync updated contracts in fn_contracts too!
        if let Some(fc) = self.parsed.fn_contracts.get_mut(fname) {
            fc.requires = pf.requires.clone();
            fc.ensures = pf.ensures.clone();
            fc.decreases = pf.decreases.clone();
        }
        self.parsed.pure_fns.insert(fname.to_string(), pf);
        Ok(())
    }
}
