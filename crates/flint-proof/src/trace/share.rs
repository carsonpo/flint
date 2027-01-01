//! Writes each repeated part of a proof condition one time.
//!
//! The result of `write_*` is compact JSON in which the same term can occur hundreds of times.
//! `share` gives the same JSON value with a list of definitions at its start:
//!
//! ```text
//! {"defs":[{"k":"var","n":"some_long_name"},{"k":"add","a":{"$":0},"b":{"$":0}}], ... {"$":1} ...}
//! ```
//!
//! `{"$":n}` means entry `n` of `defs`. An entry refers only to earlier entries. Thus a reader can
//! replace the references in one pass, and the value has no cycle.

use std::collections::HashMap;
use std::fmt::Write;

/// A part shorter than this stays in its place: a reference would save little and hide a name.
const MIN_LEN: usize = 24;

/// A container (`{..}` or `[..]`). Its text has a hole for each container in it.
struct Node {
    text: String,
    /// The position of each hole in `text`, and the node that fills it.
    holes: Vec<(usize, u32)>,
    /// The number of holes, in different nodes, that this node fills.
    uses: u32,
    /// The length with no references.
    len: usize,
    is_obj: bool,
}

struct Open {
    /// Where the text of this container that is not yet in `text` starts.
    from: usize,
    text: String,
    holes: Vec<(usize, u32)>,
    len: usize,
}

/// `json` must be one compact JSON object that has no key `defs` or `$`.
pub(super) fn share(json: &str) -> String {
    let bytes = json.as_bytes();
    let mut nodes: Vec<Node> = Vec::new();
    let mut ids: HashMap<(String, Vec<(usize, u32)>), u32> = HashMap::new();
    let mut open: Vec<Open> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while bytes[i] != b'"' {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'{' | b'[' => {
                if let Some(o) = open.last_mut() {
                    o.text.push_str(&json[o.from..i]);
                }
                open.push(Open { from: i, text: String::new(), holes: Vec::new(), len: 0 });
            }
            b'}' | b']' => {
                let mut o = open.pop().expect("a closing bracket has an opening one");
                o.text.push_str(&json[o.from..=i]);
                let len = o.len + o.text.len();
                let key = (o.text, o.holes);
                let id = match ids.get(&key) {
                    Some(&id) => id,
                    None => {
                        for &(_, child) in &key.1 {
                            nodes[child as usize].uses += 1;
                        }
                        let id = nodes.len() as u32;
                        nodes.push(Node {
                            text: key.0.clone(),
                            holes: key.1.clone(),
                            uses: 0,
                            len,
                            is_obj: bytes[i] == b'}',
                        });
                        ids.insert(key, id);
                        id
                    }
                };
                let Some(parent) = open.last_mut() else {
                    return write(&nodes, id);
                };
                parent.holes.push((parent.text.len(), id));
                parent.len += len;
                parent.from = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    unreachable!("`json` is one object")
}

fn write(nodes: &[Node], root: u32) -> String {
    // A child has a smaller id than its parent, so the definitions are in a correct order.
    let mut refs: Vec<Option<u32>> = vec![None; nodes.len()];
    let mut defs = String::new();
    let mut n = 0;
    for (id, node) in nodes.iter().enumerate() {
        if node.uses >= 2 && node.len >= MIN_LEN && node.is_obj {
            if n > 0 {
                defs.push(',');
            }
            put(nodes, &refs, id as u32, &mut defs);
            refs[id] = Some(n);
            n += 1;
        }
    }
    let mut body = String::new();
    put(nodes, &refs, root, &mut body);
    if n == 0 {
        return body;
    }
    format!("{{\"defs\":[{defs}],{}", &body[1..])
}

fn put(nodes: &[Node], refs: &[Option<u32>], id: u32, out: &mut String) {
    if let Some(n) = refs[id as usize] {
        let _ = write!(out, "{{\"$\":{n}}}");
        return;
    }
    let node = &nodes[id as usize];
    let mut from = 0;
    for &(at, child) in &node.holes {
        out.push_str(&node.text[from..at]);
        put(nodes, refs, child, out);
        from = at;
    }
    out.push_str(&node.text[from..]);
}

#[cfg(test)]
mod tests {
    use super::share;

    #[test]
    fn a_repeated_part_is_written_one_time() {
        let v = r#"{"k":"var","n":"a_long_name"}"#;
        let sum = format!(r#"{{"k":"add","a":{v},"b":{v}}}"#);
        assert_eq!(
            share(&format!(r#"{{"hyps":[{sum}],"goal":{sum}}}"#)),
            format!(r#"{{"defs":[{v},{{"k":"add","a":{{"$":0}},"b":{{"$":0}}}}],"hyps":[{{"$":1}}],"goal":{{"$":1}}}}"#)
        );
    }

    #[test]
    fn short_and_single_parts_stay() {
        for s in [r#"{"a":{"k":"true"},"b":{"k":"true"}}"#, r#"{"a":{"k":"var","n":"a_long_name"},"b":[]}"#] {
            assert_eq!(share(s), s);
        }
    }

    #[test]
    fn brackets_and_quotes_in_a_string_are_text() {
        let v = r#"{"k":"var","n":"}] \" { [ \\"}"#;
        assert_eq!(
            share(&format!(r#"{{"a":{v},"b":{v}}}"#)),
            format!(r#"{{"defs":[{v}],"a":{{"$":0}},"b":{{"$":0}}}}"#)
        );
    }

    /// The same text around different parts is not the same part.
    #[test]
    fn different_parts_are_not_shared() {
        let (a, b) = (r#"{"k":"var","n":"first_name"}"#, r#"{"k":"var","n":"other_name"}"#);
        let s = format!(r#"{{"x":{{"k":"neg","a":{a}}},"y":{{"k":"neg","a":{b}}},"z":{{"k":"neg","a":{a},"b":{b}}}}}"#);
        let want = format!(
            r#"{{"defs":[{a},{b}],"x":{{"k":"neg","a":{{"$":0}}}},"y":{{"k":"neg","a":{{"$":1}}}},"z":{{"k":"neg","a":{{"$":0}},"b":{{"$":1}}}}}}"#
        );
        assert_eq!(share(&s), want);
    }
}
