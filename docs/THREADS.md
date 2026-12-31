# Threads

`scope` and `spawn` are built in. Locks and channels are in `std/sync.fl`. On WebAssembly, `spawn` runs each block in sequence, and `std/sync.fl` does not work.

| You need | Use |
|---|---|
| To divide an array between threads | [`scope` and `spawn`](#parallel-loops) |
| One number that all threads change | [An atomic](#atomics) |
| To send values from one thread to another | [A channel](#channels) |
| One struct that all threads change | [A mutex](#mutexes) |

## Parallel loops

`scope` starts a group of threads and waits for all of them. `spawn` starts one thread. These need the `Tasks` effect.

You can put more than one `spawn` in a `scope`, or put `spawn` in a loop. A block can use the values around it.

```flint
fn work(t: usize) -> f64 { t as f64 * 0.5 }

test "parallel" {
  provide { Tasks } {
    let mut done: [8]f64 = [0.0; 8]
    scope {
      for t in 0..8 {
        spawn { done[t] = work(t) }
      }
    }
    check done[6] == 3.0
  }
}
```

Each `spawn` starts one thread of the operating system with a 16 MiB stack (on both macOS ARM64 and Linux x86-64). For a large quantity of work, divide it into approximately one part for each CPU core.

### What the compiler examines

The compiler gives an error if two threads can write to the same array element, or if a thread assigns to a number outside its block.

**Caution:** Flint 0.1 does not find each data race. The compiler accepts these blocks, but they are not safe:

| Do not write this in `spawn` | Result | Use this instead |
|---|---|---|
| `b.push(x)` on a shared `Buf` | The program can crash. | A [channel](#channels), or one buffer for each thread |
| `add(inout b)` on a shared value | The program can crash, or the change is lost. | An [atomic](#atomics) or a [mutex](#mutexes) |
| `p.x = p.x + 1` on a shared struct | A change can be lost. | A [mutex](#mutexes) |

### Divide an array

```flint
fn count(xs: Slice<u8>, needle: u8) -> usize {
  let mut n: usize = 0
  for i in 0..xs.len {
    if xs[i] == needle { n = n + 1 }
  }
  n
}

fn count_parallel(xs: Slice<u8>, needle: u8, threads: usize in 1..=64) -> usize
with { Tasks }
{
  let step = (xs.len + threads - 1) / threads
  let mut part: [64]usize = [0; 64]
  scope {
    for t in 0..threads {
      let lo = min(t * step, xs.len)
      let hi = min(lo + step, xs.len)
      spawn { part[t] = count(xs[lo..hi], needle) }
    }
  }
  let mut n: usize = 0
  for t in 0..threads { n = n + part[t] }
  n
}

test "three threads" {
  provide { Tasks } {
    check count_parallel("banana", b'a', 3) == 3
  }
}
```

Each thread must write to its own element. If two threads can write to the same element, the compiler gives an error:

```flint error=F221
fn race(threads: usize in 1..=64) with { Tasks } {
  let mut part: [64]usize = [0; 64]
  scope {
    for t in 0..threads {
      spawn { part[0] = t }
    }
  }
}
```

## Atomics

If threads must change the same number, use an atomic. The threads borrow it, and no lock is necessary.

```flint
fn count(xs: Slice<u8>, needle: u8, total: AtomicU64) {
  for i in 0..xs.len {
    if xs[i] == needle { let _ = total.fetch_add(1) }
  }
}

test "four threads, one counter" {
  provide { Alloc, Tasks } {
    let total = AtomicU64::new(0)
    defer { total.free() }
    scope {
      for t in 0..4 {
        spawn { count("banana", b'a', total) }
      }
    }
    check total.load() == 12
  }
}
```

| Operation | Result |
|---|---|
| `AtomicU64::new(v)` | A new atomic. It needs `Alloc`, and you must release it. |
| `a.load()`, `a.store(v)` | Reads or writes the value. |
| `a.load_acquire()`, `a.store_release(v)` | Reads or writes with a weaker memory order. |
| `a.fetch_add(n)`, `a.fetch_sub(n)` | Changes the value and returns the old value. |
| `a.swap(v)` | Writes `v` and returns the old value. |
| `a.compare_exchange(old, new)` | Writes `new` only if the value is `old`. Returns `true` if it wrote. |

`AtomicU32` and `AtomicBool` are also available. An atomic is slow if many threads change it continuously. For a total, one array element for each thread is faster.

## Channels

A channel moves values between threads. `recv` waits for a value. After `close`, `recv` gives the values that remain, then `None`.

```flint
use "std/sync.fl"

test "one thread sends, one thread receives" {
  provide { Alloc, Tasks, Thread } {
    let jobs = Channel::<u64>::bounded(16)
    let total = AtomicU64::new(0)
    defer { total.free() }
    scope {
      spawn {
        for n in 0..100 { let _ = jobs.send(n) }
        jobs.close()
      }
      spawn {
        while let Some(n) = jobs.recv() {
          let _ = total.fetch_add(n)
        }
      }
    }
    check total.load() == 4950
  }
}
```

| Operation | Result |
|---|---|
| `Channel::<T>::new()` | A channel that grows. `send` does not wait. |
| `Channel::<T>::bounded(n)` | A channel for `n` values. If it is full, `send` waits. |
| `c.send(v)` | Sends a value. Returns `false` if the channel is closed. |
| `c.recv()` | Waits for a value, and returns an `Option`. |
| `c.try_send(v)`, `c.try_recv()` | Does the same, but does not wait. |
| `c.close()` | Stops the channel. |

To send a value that owns memory, such as a `Buf<u8>`, use `LinearChannel` and `send(move v)`. The receiver must release the value.

## Mutexes

`Mutex<T>` holds one value. `get_copy` and `set` each lock the mutex for one operation. To read and then change the value, hold the lock for the two operations:

```flint
use "std/sync.fl"

struct Stats { count: u64, sum: u64 }

fn record(stats: Mutex<Stats>, x: u64) with { Alloc, Thread } {
  stats.lock_raw()
  let old = stats.get_copy_unlocked()
  stats.set_unlocked(Stats { count: old.count + 1, sum: old.sum + x })
  stats.unlock_raw()
}

test "four threads, one struct" {
  provide { Alloc, Tasks, Thread } {
    let stats = Mutex::new(Stats { count: 0, sum: 0 })
    scope {
      for t in 0..4 {
        spawn { record(stats, 10) }
      }
    }
    let end = stats.get_copy()
    check end.count == 4 && end.sum == 40
  }
}
```

The compiler does not examine locks. If you write `stats.set(...)` with a value from an earlier `get_copy`, you can lose a change from another thread. If you forget `unlock_raw`, the other threads wait and do not stop.

`std/sync.fl` also has `SpinLock`, `RawMutex`, `Condvar` and `WaitGroup`.
