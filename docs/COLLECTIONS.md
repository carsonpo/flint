# Collections

Flint has two built-in collections, [`Buf<T>`](MEMORY.md#heap-memory) and [`Slice<T>`](LANGUAGE.md#types). The files in `std/collections/` add maps, sets, queues, heaps and trees.

## Select a collection

| You need | Use | File |
|---|---|---|
| A list of values | `Buf<T>` | Built in |
| A value for each key | `HashMap<K, V>` | `hashmap.fl` |
| A value for each text key | `StrHashMap<V>` | `hashmap.fl` |
| To know if a key is present | `Set<K>`, `StrSet` | `set.fl` |
| Keys in order, or a range of keys | `BTreeMap<K, V>`, `BTreeSet<K>` | `btree.fl` |
| Text keys in order | `StrBTreeMap<V>`, `StrBTreeSet` | `btree.fl` |
| The values in a range of keys | `BPlusTree<K, V>` | `bplustree.fl` |
| To add and remove at the two ends | `Deque<T>` | `deque.fl` |
| The largest or smallest value first | `BinaryHeap<T>`, `MinHeap<T>` | `heap.fl` |
| To remove from the middle of a list | `LinkedList<T>` | `linked_list.fl` |

Each collection releases its memory at the end of the scope. You do not need `defer`. Each operation that can add an element needs `Alloc`.

A key can be a number, a `bool` or a plain struct. For text keys, use a type whose name starts with `Str`. It keeps its own copy of the text.

## Maps

`get` returns an [`Option`](RESULTS.md). `get_or` returns its second argument if the key is not in the map.

```flint
use "std/collections/hashmap.fl"

struct Cell { row: u32, col: u32 }

test "maps" {
  provide { Alloc } {
    let mut grid = HashMap::<Cell, u64>::new()
    grid.put(Cell { row: 1, col: 2 }, 30)
    check grid.get_or(Cell { row: 1, col: 2 }, 0) == 30
    check grid.get(Cell { row: 9, col: 9 }).is_none()

    let mut ages = StrHashMap::<u64>::new()
    ages.put("Ada", 36)
    if let Some(age) = ages.get("Ada") { check age == 36 }
    check ages.len() == 1
  }
}
```

| Operation | Result |
|---|---|
| `m.put(k, v)` | Adds a value, or replaces it. |
| `m.get(k)`, `m.get_or(k, v)` | Reads a value. |
| `m.contains(k)` | `true` if the key is in the map. |
| `m.remove(k)` | Removes the key and returns its value as an `Option`. |
| `m.keys()` | A new `Buf<K>` with all keys, in no order. `StrHashMap` does not have it. |
| `m.len()`, `m.is_empty()`, `m.clear()` | Reads the size, or removes all keys. |

### Keys that you do not trust

A person who selects the keys can try to make a hash map slow. `HashMap` and `Set` use SipHash with a key. To protect a server, give your own random key: `HashMap::<K, V>::with_keys(cap, k0, k1)`. The key that `new` uses is the same in each program.

If your program makes all the keys, use `FastHashMap`, `FastStrHashMap`, `FastSet` or `FastStrSet`. They have the same operations and a faster hash. They are in `fasthashmap.fl` and `set.fl`.

## Sets

`insert` returns `true` if the key is new.

```flint
use "std/collections/set.fl"

test "count different words" {
  provide { Alloc } {
    let mut words = StrSet::new()
    check words.insert("red")
    check words.insert("blue")
    check !words.insert("red")
    check words.len() == 2
  }
}
```

## Maps with keys in order

`BTreeMap` keeps its keys in order. `put` returns the value that it replaces.

```flint
use "std/collections/btree.fl"

test "events by time" {
  provide { Alloc } {
    let mut events = BTreeMap::<u64, u32>::new()
    let _ = events.put(300, 3)
    let _ = events.put(100, 1)
    let _ = events.put(200, 2)

    if let Some(first) = events.min_key() { check first == 100 }

    let times = events.range_keys(100, 250)
    defer { times.free() }
    check times.len == 2
  }
}
```

| Operation | Result |
|---|---|
| `t.keys_sorted()` | A new buffer with all keys, in order. |
| `t.range_keys(lo, hi)` | A new buffer with the keys from `lo` to `hi`, the two limits included. |
| `t.min_key()`, `t.max_key()` | The first and the last key, as an `Option`. |

`BPlusTree` also has `range_vals(lo, hi)`, which gives the values and not the keys.

## Queues

`Deque` adds and removes at each end.

```flint
use "std/collections/deque.fl"

test "first in, first out" {
  provide { Alloc } {
    let mut jobs = Deque::<u64>::new()
    jobs.push_back(1)
    jobs.push_back(2)
    jobs.push_front(9)

    let mut total: u64 = 0
    while let Some(job) = jobs.pop_front() { total = total * 10 + job }
    check total == 912
  }
}
```

## Heaps

`BinaryHeap` gives the largest value first. `MinHeap` gives the smallest value first. For a struct, the heap compares the first field, then the second field.

```flint
use "std/collections/heap.fl"

struct Task { due: u64, id: u64 }

test "the task that is due first" {
  provide { Alloc } {
    let mut tasks = MinHeap::<Task>::new()
    tasks.push(Task { due: 50, id: 1 })
    tasks.push(Task { due: 20, id: 2 })
    if let Some(next) = tasks.pop() { check next.id == 2 }
  }
}
```

## Linked lists

`push_back` returns a `NodeId`. Use it to read or remove that element later. An operation on an element that you removed returns `None`.

```flint
use "std/collections/linked_list.fl"

test "remove from the middle" {
  provide { Alloc } {
    let mut list = LinkedList::<u64>::new()
    let a = list.push_back(1)
    let b = list.push_back(2)
    let c = list.push_back(3)
    check list.remove(b).is_some()
    check list.get(b).is_none()
    check list.next_id(a).index() == c.index()
  }
}
```

The list can use the position of a removed element again. An old `NodeId` can then point to a new element.

## Sort and search

`std/sort.fl` works on each type that has an order. It does not allocate.

```flint
use "std/sort.fl"

test "sort and search" {
  provide { Alloc } {
    let mut xs = Buf<u64>::new()
    defer { xs.free() }
    xs.push(30)
    xs.push(10)
    xs.push(20)
    xs.push(10)

    sort(inout xs)
    dedup(inout xs)
    check xs.len == 3

    if let Some(at) = binary_search(xs.as_slice(), 20) { check at == 1 }
  }
}
```

| Function | Result |
|---|---|
| `sort(inout xs)` | Puts the elements in order. Equal elements can change places. |
| `reverse(inout xs)`, `dedup(inout xs)` | Reverses the order, or removes equal neighbors. |
| `is_sorted(s)` | `true` if the elements are in order. |
| `binary_search(s, v)` | The position of `v`, as an `Option`. |
| `lower_bound(s, v)`, `upper_bound(s, v)` | The first position that is not less than `v`, or is more than `v`. |
