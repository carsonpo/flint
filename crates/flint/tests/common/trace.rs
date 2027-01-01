/// The same trace with no `defs`: each `{"$":n}` becomes the part that it refers to.
pub fn expand(trace: &str) -> String {
    const DEFS: &str = "{\"defs\":[";
    let mut out = String::new();
    let mut rest = trace;
    while let Some(at) = rest.find(DEFS) {
        out.push_str(&rest[..at]);
        rest = &rest[at + DEFS.len()..];
        let mut defs: Vec<String> = Vec::new();
        loop {
            let end = value_end(rest);
            defs.push(put(&rest[..end], &defs));
            let more = rest.as_bytes()[end] == b',';
            rest = &rest[end + 1..];
            if !more {
                break;
            }
        }
        // `rest` is `,"kind":..}`: the condition with no `{` at its start.
        let end = value_end(&format!("{{{}", &rest[1..]));
        out.push('{');
        out.push_str(&put(&rest[1..end], &defs));
        rest = &rest[end..];
    }
    out + rest
}

fn put(text: &str, defs: &[String]) -> String {
    let mut parts = text.split("{\"$\":");
    let mut out = parts.next().unwrap().to_string();
    for p in parts {
        let (n, after) = p.split_once('}').unwrap();
        out.push_str(&defs[n.parse::<usize>().unwrap()]);
        out.push_str(after);
    }
    out
}

/// The length of the object at the start of `s`.
fn value_end(s: &str) -> usize {
    let (mut depth, mut text, mut skip) = (0, false, false);
    for (i, b) in s.bytes().enumerate() {
        match b {
            _ if skip => skip = false,
            b'\\' if text => skip = true,
            b'"' => text = !text,
            b'{' | b'[' if !text => depth += 1,
            b'}' | b']' if !text => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
    }
    panic!("no end: {s}")
}
