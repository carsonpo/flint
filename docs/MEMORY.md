# Memory

Each value in Flint has one owner. The compiler knows when the owner releases the value. There is no garbage collector, and you do not write lifetimes.

<!-- figure: ownership -->

## Three ways to pass a value

| Mode | Declare | Call | The caller |
|---|---|---|---|
| Borrow | `fn f(x: T)` | `f(x)` | Keeps the value. The function cannot change it. |
| Inout | `fn f(inout x: T)` | `f(inout x)` | Keeps the value. The function can change it. |
| Move | `fn f(move x: T)` | `f(move x)` | Gives the value away and cannot use it again. |

The call shows each change. If you do not see `inout` or `move`, the function did not change your value.

## One writer at a time

During a call, a value that you pass as `inout` cannot appear in another argument.

```flint error=F220
fn add_to(inout total: u64, x: u64) {
  total = total + x
}

test "alias" {
  let mut n: u64 = 1
  add_to(inout n, n)
}
```

To correct this, copy the value first: `let x = n`, then `add_to(inout n, x)`.

## Heap memory

`Buf<T>` is a growable array on the heap. You must release each buffer exactly one time. `defer` runs a block when the function ends, on each path.

```flint
fn count_nonzero(xs: Slice<u8>) -> usize with { Alloc } {
  let mut kept = Buf<u8>::with_cap(64)
  defer { kept.free() }

  if xs.len == 0 { return 0 }
  for i in 0..xs.len {
    if xs[i] != 0 { kept.push(xs[i]) }
  }
  kept.len
}
```

Without `defer`, the early `return` is an error:

```flint error=F222
fn load(n: usize) -> usize with { Alloc } {
  let mut b = Buf<u8>::with_cap(n)
  if n == 0 { return 0 }
  b.push(1)
  let used = b.len
  b.free()
  used
}
```

```text
error[F222]: linear value `b` (`Buf<u8>`) dropped without being consumed
 2 |   let mut b = Buf<u8>::with_cap(n)
   |   -------------------------------- linear value `b` created here
 3 |   if n == 0 { return 0 }
   |               ^^^^^^^^ early `return` here without consuming `b`
```

### Buffer operations

| Operation | Result |
|---|---|
| `Buf<T>::new()` | An empty buffer. |
| `Buf<T>::with_cap(n)` | An empty buffer with space for `n` elements. |
| `Buf<T>::zeros(n)` | A buffer with `n` zero elements. |
| `b.len`, `b.cap` | The number of elements, and the space available. |
| `b.push(v)` | Add an element at the end. |
| `b.pop()` | Remove the last element and return it. If the buffer is empty, the result is 0. |
| `b.extend_slice(xs)` | Add a copy of each element in a slice. |
| `b.resize(n, v)`, `b.fill(v)`, `b.clear()` | Change the length, or change all elements. |
| `b.swap(i, j)` | Exchange two elements. |
| `b.as_slice()`, `b.slice(lo, hi)` | A read-only view. |
| `b.free()` | Release the memory. |

If there is not sufficient memory for a buffer, the program stops.

`swap` copies no element to a new owner, so you can also use it when the elements own memory. The compiler must know that both indexes are in range:

```flint
fn reverse(inout b: Buf<u32>) {
  let n = b.len
  for i in 0..n / 2 {
    let j = n - 1 - i
    if i < b.len && j < b.len { b.swap(i, j) }
  }
}
```

You cannot use `swap` in a function that has a proof.

## Linear structs

A struct that owns a buffer must be a `linear struct`. You cannot copy it, and you cannot forget to release it.

```flint
linear struct Ring {
  data: Buf<u32>,
  head: usize,
}

impl Ring {
  fn new(cap: usize) -> Ring with { Alloc } {
    Ring { data: BufU32::zeros(cap), head: 0 }
  }

  fn put(inout self, value: u32) {
    if self.data.len == 0 { return }
    let i = self.head & (self.data.len - 1)
    self.data[i] = value
    self.head = self.head + 1
  }

  fn free(move self) with { Alloc } {
    self.data.free()
    consume(move self)
  }
}

test "put moves the head" {
  provide { Alloc } {
    let mut ring = Ring::new(8)
    defer { ring.free() }
    ring.put(42)
    check ring.head == 1
  }
}
```

`consume(move self)` tells the compiler that the value is finished.

If the method has the name `drop`, the compiler calls it at the end of the scope. You then do not need `defer`.

### Buffers of linear values

A `Buf` can hold linear values. Use `move` to put a value in the buffer. `free` and `clear` call the `drop` method of each element.

```flint
linear struct Job { id: u64, data: Buf<u8> }

impl Job {
  fn new(id: u64) -> Job with { Alloc } {
    Job { id: id, data: Buf<u8>::with_cap(16) }
  }

  fn drop(move self) with { Alloc } {
    self.data.free()
  }
}

test "a queue of jobs" {
  provide { Alloc } {
    let mut jobs = Buf<Job>::new()
    defer { jobs.free() }
    let a = Job::new(1)
    let b = Job::new(2)
    jobs.push(move a)
    jobs.push(move b)

    let mut last: u64 = 0
    if let Some(job) = jobs.pop() { last = job.id }
    check last == 2
    check jobs.len == 1
  }
}
```

For linear elements, `pop` returns an [`Option`](RESULTS.md). For plain elements, `pop` returns the element, so test `len` first. You cannot copy a linear element out of the buffer with `let x = jobs[0]`.

## One value on the heap

`Box<T>` holds one value on the heap. It is linear, so you must release it.

```flint
test "box" {
  provide { Alloc } {
    let mut b = Box::new(10)
    b.set(b.get() + 1)
    check b.get() == 11
    b.free()
  }
}
```

| Operation | Result |
|---|---|
| `Box::new(v)` | Moves `v` to the heap. |
| `b.get()`, `*b` | A copy of the value. The value must not be linear. |
| `b.set(v)` | Changes the value. |
| `b.unbox()` | Returns the value and releases the box. |
| `b.free()` | Releases the box and the value in it. |

## Views

A `Slice<T>` is a pointer and a length. It does not own memory. The compiler rejects a view if its buffer changed, because a `push` can move the buffer.

```flint error=F223
fn stale() -> usize with { Alloc } {
  let mut b = Buf<u8>::new()
  b.push(1)
  let view = b.as_slice()
  b.push(2)
  let n = view.len
  b.free()
  n
}
```

To correct this, make the view after the last change.

The compiler also follows a view through structs, functions, branches and loops. If a function returns a view of its argument, the result is a view of the same buffer.

### Read a view in parts

A function can move the start of a view. Pass the view as `inout`:

```flint
fn next_word(inout rest: Slice<u8>) -> Slice<u8> {
  let mut i: usize = 0
  while i < rest.len && rest[i] != 32 { i = i + 1 }
  let word = rest[0..i]
  if i < rest.len { i = i + 1 }
  rest = rest[i..rest.len]
  word
}

test "words" {
  let mut rest: Slice<u8> = "one two"
  let first = next_word(inout rest)
  check first.len == 3
  check rest.len == 3
}
```

This changes only the view. It does not copy or change the bytes.

## Trees

An enum can hold a `Box` of the same enum. Use this for a tree that you read one time, such as a parsed expression.

```flint
enum Expr {
  Num(i64),
  Add(Box<Expr>, Box<Expr>),
  Mul(Box<Expr>, Box<Expr>),
}

fn eval(move e: Expr) -> i64 with { Alloc } {
  match e {
    Expr::Num(n) => n,
    Expr::Add(a, b) => eval(move a.unbox()) + eval(move b.unbox()),
    Expr::Mul(a, b) => eval(move a.unbox()) * eval(move b.unbox()),
  }
}

test "2 * (3 + 4)" {
  provide { Alloc } {
    let sum = Expr::Add(Box::new(Expr::Num(3)), Box::new(Expr::Num(4)))
    let e = Expr::Mul(Box::new(Expr::Num(2)), Box::new(sum))
    check eval(move e) == 14
  }
}
```

An enum that holds a `Box` is linear. The `match` consumes the tree, and `unbox` releases each box. If you do not use the tree, the compiler gives [F222](ERRORS.md#f222-value-not-released).

To read a tree more than one time, put the nodes in a buffer.

## Graphs

For maps, sets, queues and ordered trees, use a [collection](COLLECTIONS.md). For your own structure, read this section.

You cannot keep a pointer to an element of a buffer. Keep an index instead. An index stays correct when the buffer moves, and you can copy it.

```flint
struct Node { key: u64, next: u32 }
struct NodeId { idx: u32 }

linear struct Graph { nodes: Buf<Node> }

impl Graph {
  fn new() -> Graph with { Alloc } {
    Graph { nodes: Buf<Node>::with_cap(16) }
  }

  fn add(inout self, key: u64) -> NodeId with { Alloc } {
    let id = self.nodes.len as u32
    self.nodes.push(Node { key: key, next: 0 })
    NodeId { idx: id }
  }

  fn link(inout self, from: NodeId, to: NodeId) {
    let i = from.idx as usize
    if i < self.nodes.len {
      let mut n = self.nodes[i]
      n.next = to.idx
      self.nodes[i] = n
    }
  }

  fn free(move self) with { Alloc } {
    self.nodes.free()
    consume(move self)
  }
}

test "link two nodes" {
  provide { Alloc } {
    let mut g = Graph::new()
    defer { g.free() }
    let a = g.add(7)
    let b = g.add(9)
    g.link(a, b)
    check g.nodes.len == 2
  }
}
```

If you use a slot again after you delete a node, an old index can point to the new node. To find this error, store a generation number in the node and in the index, and compare them.
