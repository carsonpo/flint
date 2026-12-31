# JSON

`std/json.fl` reads and writes JSON. It works on all targets, WebAssembly included.

## Read a document

`JsonDoc::parse` examines the full text and returns a document. Each value in the document has a number, its id. Start at `doc.root()`.

```flint
use "std/json.fl"

fn port_of(text: Slice<u8>) -> Option<i64> with { Alloc } {
  if let Ok(doc) = JsonDoc::parse(text) {
    return doc.get_i64(doc.root(), "port")
  }
  None
}

test "read a setting" {
  provide { Alloc } {
    if let Some(port) = port_of(r#"{"host": "local", "port": 8080}"#) {
      check port == 8080
    }
    check port_of("{ not json }").is_none()
  }
}
```

The document releases its memory at the end of the scope.

| Operation | Result |
|---|---|
| `doc.get_str(obj, key)`, `get_i64`, `get_f64`, `get_bool` | The value of a key, as an `Option`. |
| `doc.obj_get(obj, key)` | The id of the value of a key. |
| `doc.arr_len(arr)`, `doc.arr_get(arr, i)` | The length of an array, and the id of an element. |
| `doc.obj_len(obj)`, `doc.obj_key(obj, i)`, `doc.obj_val(obj, i)` | The keys and values of an object, by position. |
| `doc.as_str(id)`, `as_i64`, `as_f64`, `as_bool`, `is_null` | The value of an id. |
| `doc.kind(id)` | `JsonKind::Null`, `Bool`, `Int`, `Float`, `Str`, `Array` or `Object`. |

If the type is different, the result is `None`.

### Read an array

```flint
use "std/json.fl"

fn total(doc: JsonDoc, key: Slice<u8>) -> i64 {
  let mut sum: i64 = 0
  if let Some(list) = doc.obj_get(doc.root(), key) {
    for i in 0..doc.arr_len(list) {
      if let Some(id) = doc.arr_get(list, i) {
        if let Some(n) = doc.as_i64(id) { sum = sum + n }
      }
    }
  }
  sum
}

test "add the elements" {
  provide { Alloc } {
    match JsonDoc::parse(r#"{"sizes": [3, 4, 5]}"#) {
      Ok(doc) => { check total(doc, "sizes") == 12 }
      Err(_) => { check false }
    }
  }
}
```

### Find an error

`JsonErr` has two fields. `pos` is the position of the byte where the parser stopped. `code` identifies the error.

```flint
use "std/json.fl"

test "the position of an error" {
  provide { Alloc } {
    match JsonDoc::parse(r#"{"a": x}"#) {
      Ok(_) => { check false }
      Err(e) => { check e.pos == 6 }
    }
  }
}
```

## Write JSON

`JsonWriter` adds the commas and the escapes.

```flint
use "std/json.fl"

test "write an object" {
  provide { Alloc } {
    let mut w = JsonWriter::new()
    w.begin_obj()
    w.field_str("name", "Ada")
    w.field_i64("age", 36)
    w.key("tags")
    w.begin_arr()
    w.str_val("admin")
    w.end_arr()
    w.end_obj()
    check str_eq(w.as_slice(), r#"{"name":"Ada","age":36,"tags":["admin"]}"#)
  }
}
```

- In an object, use `field_str`, `field_i64`, `field_u64`, `field_f64`, `field_bool` or `field_null`.
- In an array, use `str_val`, `i64_val`, `u64_val`, `f64_val`, `bool_val` or `null_val`.

## Read one value without a document

`json_find_key_value` finds a key directly in the text. It does not allocate, and it does not examine the full document. Use it only for text that you know is correct.

```flint
use "std/json.fl"

test "read an integer" {
  let doc = r#"{"id": 42, "ok": true}"#
  let at = json_find_key_value(doc, "id")
  let id = json_parse_u64(doc, at)
  check id.ok
  check id.val == 42
}
```
