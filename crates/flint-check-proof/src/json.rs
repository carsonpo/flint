//! Minimal zero-dependency, zero-copy (`Cow<'a, str>`) JSON parser + fast top-level VC splitter.

use std::borrow::Cow;
use std::rc::Rc;

use crate::bigint::BigInt;

#[derive(Debug)]
pub(crate) enum Json<'a> {
    Null,
    Bool(bool),
    Int(i128),
    Str(Cow<'a, str>),
    Arr(Vec<Json<'a>>),
    Obj(Vec<(Cow<'a, str>, Json<'a>)>),
    /// `{"$":n}`: entry `n` of the `defs` list of the same verification condition.
    Ref(Rc<Json<'a>>),
}

impl<'a> Json<'a> {
    /// The value that this value stands for. All other functions use it, so the checker cannot see
    /// if a part of the trace is shared.
    #[inline]
    pub(crate) fn real(&self) -> &Json<'a> {
        let mut v = self;
        while let Json::Ref(r) = v { v = r; }
        v
    }
    #[inline]
    pub(crate) fn opt(&self, k: &str) -> Option<&Json<'a>> {
        if let Json::Obj(fs) = self.real() {
            fs.iter().find(|(n, _)| n.as_ref() == k).map(|(_, v)| v)
        } else {
            None
        }
    }
    #[inline]
    pub(crate) fn get(&self, k: &str) -> Result<&Json<'a>, String> {
        self.opt(k).ok_or_else(|| format!("missing key `{k}`"))
    }
    #[inline]
    pub(crate) fn s(&self) -> Result<&str, String> {
        if let Json::Str(s) = self.real() { Ok(s.as_ref()) } else { Err("expected string".into()) }
    }
    #[inline]
    pub(crate) fn b(&self) -> Result<bool, String> {
        if let Json::Bool(b) = self.real() { Ok(*b) } else { Err("expected bool".into()) }
    }
    #[inline]
    pub(crate) fn u(&self) -> Result<usize, String> {
        if let Json::Int(v) = self.real() { usize::try_from(*v).map_err(|_| "bad usize".into()) } else { Err("expected usize".into()) }
    }
    #[inline]
    pub(crate) fn a(&self) -> Result<&[Json<'a>], String> {
        if let Json::Arr(a) = self.real() { Ok(a) } else { Err("expected array".into()) }
    }
    #[inline]
    pub(crate) fn big(&self) -> Result<BigInt, String> {
        match self.real() {
            Json::Str(s) => BigInt::parse(s.as_ref()),
            Json::Int(v) => Ok(BigInt::from_i128(*v)),
            _ => Err("expected int".into()),
        }
    }
}

pub(crate) struct Jp<'a> {
    raw: &'a str,
    b: &'a [u8],
    i: usize,
    /// The entries of `defs` that are complete.
    defs: Vec<Rc<Json<'a>>>,
    /// `false` after the first `{`.
    at_root: bool,
}

impl<'a> Jp<'a> {
    #[inline]
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    #[inline]
    fn next(&mut self) -> Result<u8, String> {
        self.b.get(self.i).copied().inspect(|_| { self.i += 1; }).ok_or_else(|| "unexpected EOF".into())
    }
    #[inline]
    fn expect(&mut self, ch: u8) -> Result<(), String> {
        self.ws();
        let c = self.next()?;
        if c == ch { Ok(()) } else { Err(format!("expected `{}`", ch as char)) }
    }
    fn parse_str(&mut self) -> Result<Cow<'a, str>, String> {
        self.expect(b'"')?;
        let start = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let end = self.i;
                self.i += 1;
                return Ok(Cow::Borrowed(&self.raw[start..end]));
            }
            if c == b'\\' {
                let mut s = String::from(&self.raw[start..self.i]);
                loop {
                    match self.next()? {
                        b'"' => return Ok(Cow::Owned(s)),
                        b'\\' => match self.next()? {
                            b'"' => s.push('"'),
                            b'\\' => s.push('\\'),
                            b'/' => s.push('/'),
                            b'n' => s.push('\n'),
                            b'r' => s.push('\r'),
                            b't' => s.push('\t'),
                            b'u' if self.i + 4 <= self.b.len() => {
                                let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "bad utf8")?;
                                self.i += 4;
                                s.push(char::from_u32(u32::from_str_radix(hex, 16).map_err(|_| "bad \\u")?).ok_or("bad unicode")?);
                            }
                            _ => return Err("invalid escape".into()),
                        },
                        _ => {
                            self.i -= 1;
                            let st = self.i;
                            while self.i < self.b.len() && !matches!(self.b[self.i], b'"' | b'\\') {
                                self.i += 1;
                            }
                            s.push_str(&self.raw[st..self.i]);
                        }
                    }
                }
            }
            self.i += 1;
        }
        Err("unexpected EOF".into())
    }
    fn skip_str(&mut self) -> Result<(), String> {
        self.expect(b'"')?;
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'"' => {
                    self.i += 1;
                    return Ok(());
                }
                b'\\' => {
                    self.i += 1;
                    match self.next()? {
                        b'"' | b'\\' | b'/' | b'n' | b'r' | b't' => {}
                        b'u' if self.i + 4 <= self.b.len() => {
                            self.i += 4;
                        }
                        _ => return Err("invalid escape".into()),
                    }
                }
                _ => self.i += 1,
            }
        }
        Err("unexpected EOF".into())
    }
    fn skip_val(&mut self) -> Result<(), String> {
        self.ws();
        match *self.b.get(self.i).ok_or("unexpected EOF")? {
            b'"' => self.skip_str(),
            b'{' | b'[' => {
                let mut depth = 0usize;
                while self.i < self.b.len() {
                    match self.b[self.i] {
                        b'"' => self.skip_str()?,
                        b'{' | b'[' => {
                            depth += 1;
                            self.i += 1;
                        }
                        b'}' | b']' => {
                            depth -= 1;
                            self.i += 1;
                            if depth == 0 {
                                return Ok(());
                            }
                        }
                        _ => self.i += 1,
                    }
                }
                Err("unexpected EOF".into())
            }
            b't' if self.b[self.i..].starts_with(b"true") => { self.i += 4; Ok(()) }
            b'f' if self.b[self.i..].starts_with(b"false") => { self.i += 5; Ok(()) }
            b'n' if self.b[self.i..].starts_with(b"null") => { self.i += 4; Ok(()) }
            b'-' | b'0'..=b'9' => {
                if self.b[self.i] == b'-' { self.i += 1; }
                let st = self.i;
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() { self.i += 1; }
                if self.i == st { return Err("bad int".into()); }
                Ok(())
            }
            c => Err(format!("unexpected char `{}`", c as char)),
        }
    }
    fn parse_defs(&mut self) -> Result<(), String> {
        self.expect(b'[')?;
        loop {
            let v = self.parse_val()?;
            self.defs.push(Rc::new(v));
            self.ws();
            match self.next()? {
                b',' => {}
                b']' => return Ok(()),
                _ => return Err("expected , or ]".into()),
            }
        }
    }
    fn parse_val(&mut self) -> Result<Json<'a>, String> {
        self.ws();
        match *self.b.get(self.i).ok_or("unexpected EOF")? {
            b'"' => Ok(Json::Str(self.parse_str()?)),
            b'{' => {
                let root = std::mem::replace(&mut self.at_root, false);
                self.i += 1;
                self.ws();
                let mut fs = Vec::new();
                if self.b.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(fs));
                }
                loop {
                    let k = self.parse_str()?;
                    self.expect(b':')?;
                    if root && fs.is_empty() && k == "defs" {
                        self.parse_defs()?;
                        self.expect(b',')?;
                        continue;
                    }
                    if k == "$" {
                        if !fs.is_empty() { return Err("`$` must be the only key".into()); }
                        let n = self.parse_val()?.u()?;
                        self.expect(b'}')?;
                        // An entry can refer only to the entries before it: there is no cycle.
                        let def = self.defs.get(n).ok_or_else(|| format!("`defs` has no entry {n} before this reference"))?;
                        return Ok(Json::Ref(Rc::clone(def)));
                    }
                    fs.push((k, self.parse_val()?));
                    self.ws();
                    match self.next()? {
                        b',' => {}
                        b'}' => return Ok(Json::Obj(fs)),
                        _ => return Err("expected , or }".into()),
                    }
                }
            }
            b'[' => {
                self.i += 1;
                self.ws();
                let mut a = Vec::new();
                if self.b.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Json::Arr(a));
                }
                loop {
                    a.push(self.parse_val()?);
                    self.ws();
                    match self.next()? {
                        b',' => {}
                        b']' => return Ok(Json::Arr(a)),
                        _ => return Err("expected , or ]".into()),
                    }
                }
            }
            b't' if self.b[self.i..].starts_with(b"true") => { self.i += 4; Ok(Json::Bool(true)) }
            b'f' if self.b[self.i..].starts_with(b"false") => { self.i += 5; Ok(Json::Bool(false)) }
            b'n' if self.b[self.i..].starts_with(b"null") => { self.i += 4; Ok(Json::Null) }
            b'-' | b'0'..=b'9' => {
                let st = self.i;
                if self.b[self.i] == b'-' { self.i += 1; }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() { self.i += 1; }
                Ok(Json::Int(self.raw[st..self.i].parse().map_err(|_| "int overflow")?))
            }
            c => Err(format!("unexpected char `{}`", c as char)),
        }
    }
}

/// Parse one JSON value. If it is an object that starts with `"defs":[..]`, `{"$":n}` in the
/// rest of it, and in later entries of the list, means entry `n`.
pub(crate) fn parse_json(raw: &str) -> Result<Json<'_>, String> {
    let mut jp = Jp { raw, b: raw.as_bytes(), i: 0, defs: Vec::new(), at_root: true };
    let root = jp.parse_val()?;
    jp.ws();
    if jp.i != jp.b.len() {
        return Err("trailing bytes".into());
    }
    Ok(root)
}

pub(crate) struct RawBundle<'a> {
    pub(crate) format: Cow<'a, str>,
    pub(crate) source_sha256: Option<Cow<'a, str>>,
    pub(crate) vc_slices: Vec<&'a str>,
}

/// Fast linear top-level splitter for a trace bundle JSON object: extracts `format`,
/// `source_sha256`, and raw `&str` slices for each element of `"vcs"` so worker threads can
/// parse and verify every VC in parallel without ever materializing a full-file DOM.
pub(crate) fn parse_bundle_shell(raw: &str) -> Result<RawBundle<'_>, String> {
    let mut jp = Jp { raw, b: raw.as_bytes(), i: 0, defs: Vec::new(), at_root: true };
    jp.expect(b'{')?;
    jp.ws();
    let mut format: Option<Cow<'_, str>> = None;
    let mut source_sha256: Option<Cow<'_, str>> = None;
    let mut vc_slices: Option<Vec<&str>> = None;
    if jp.b.get(jp.i) == Some(&b'}') {
        jp.i += 1;
    } else {
        loop {
            let k = jp.parse_str()?;
            jp.expect(b':')?;
            match k.as_ref() {
                "format" => {
                    if format.is_none() {
                        format = Some(jp.parse_str()?);
                    } else {
                        jp.skip_val()?;
                    }
                }
                "source_sha256" => {
                    jp.ws();
                    if jp.b.get(jp.i) == Some(&b'"') {
                        let s = jp.parse_str()?;
                        if source_sha256.is_none() {
                            source_sha256 = Some(s);
                        }
                    } else {
                        jp.skip_val()?;
                    }
                }
                "vcs" => {
                    jp.expect(b'[')?;
                    jp.ws();
                    let mut slices = Vec::new();
                    if jp.b.get(jp.i) == Some(&b']') {
                        jp.i += 1;
                    } else {
                        loop {
                            jp.ws();
                            let st = jp.i;
                            jp.skip_val()?;
                            let en = jp.i;
                            slices.push(&raw[st..en]);
                            jp.ws();
                            match jp.next()? {
                                b',' => {}
                                b']' => break,
                                _ => return Err("expected , or ]".into()),
                            }
                        }
                    }
                    if vc_slices.is_none() {
                        vc_slices = Some(slices);
                    }
                }
                _ => jp.skip_val()?,
            }
            jp.ws();
            match jp.next()? {
                b',' => {}
                b'}' => break,
                _ => return Err("expected , or }".into()),
            }
        }
    }
    jp.ws();
    if jp.i != jp.b.len() {
        return Err("trailing bytes".into());
    }
    let format = format.ok_or_else(|| "missing key `format`".to_string())?;
    let vc_slices = vc_slices.ok_or_else(|| "missing key `vcs`".to_string())?;
    Ok(RawBundle { format, source_sha256, vc_slices })
}
