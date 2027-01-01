# Files and processes

These modules work on macOS, Linux and Windows. They do not work on WebAssembly.

| Module | Use |
|---|---|
| `std/io.fl` | Standard input, standard output and standard error. |
| `std/fs.fl` | Files, directories and paths. |
| `std/env.fl` | Arguments, environment variables, time and exit codes. |
| `std/process.fl` | Other programs. |

A function that can fail returns a [`Result`](RESULTS.md). The error is an `i32`, the `errno` number of the operating system. For example, 2 means that the file does not exist. On Windows it is the number from `GetLastError`, where 2 has the same meaning.

On Windows, a path can have `/` or `\` between its parts. Paths that a function returns, such as `canonicalize` and `current_dir`, have `/`. The functions accept paths of more than 260 characters.

The functions call the C library, so they need the `Ffi` effect also.

## Read and write text

```flint title="hello.fl"
use "std/io.fl"

fn main() with { Fs, Ffi, Alloc } {
  let _ = stdout_write_all("What is your name?\n")
  let mut name = StrBuf::new()
  if let Ok(_) = stdin_read_line(inout name) {
    let mut out = StrBuf::new()
    fmt_ln(inout out, "Hello {name}")
    let _ = stdout_write_all(out.as_slice())
  }
}
```

| Function | Result |
|---|---|
| `stdout_write_all(s)`, `stderr_write_all(s)` | Writes all bytes. |
| `stdin_read_line(inout line)` | Reads one line without its line end. Returns `Ok(false)` at the end of the input. |
| `stdin_read_all()` | Reads all bytes into a `Buf<u8>`. |

`eprint(s)` and `eprintln(s)` in `std/env.fl` write to standard error and return nothing.

## Files

Use `read_to_string`, `read_file` and `write_file` for a full file.

```flint
use "std/fs.fl"

fn copy_text(from: Slice<u8>, to: Slice<u8>) -> Result<usize, i32> with { Fs, Ffi, Alloc } {
  let text = read_to_string(from)?
  write_file(to, text.as_slice())
}

test "a missing file is an error" {
  provide { Fs, Ffi, Alloc } {
    match copy_text("no-such-file.txt", "copy.txt") {
      Ok(_) => { check false }
      Err(code) => { check code == 2 }
    }
  }
}
```

| Function | Result |
|---|---|
| `read_file(p)`, `read_to_string(p)` | The contents, as a `Buf<u8>` or a `StrBuf`. |
| `write_file(p, data)`, `append_file(p, data)` | Replaces the contents, or adds to the end. |
| `exists(p)`, `is_file(p)`, `is_dir(p)` | Tests a path. |
| `file_size(p)`, `mtime_ns(p)` | The size in bytes, or the time of the last change. |
| `rename(from, to)`, `remove_file(p)` | Moves or deletes a file. |
| `mkdir_all(p)`, `remove_dir_all(p)` | Makes a directory and its parents, or deletes a directory and its contents. |
| `read_dir(p)` | The entries of a directory, sorted by name. Each has `name`, `is_file` and `is_dir`. |
| `canonicalize(p)` | The full path, without links or `..`. |

To read a very large file, `Fs.mmap(path)` maps it into memory. Refer to [Get started](GETTING_STARTED.md#read-a-file).

### Read part of a file

`File` is linear. It closes at the end of the scope, but `close` also tells you if an error occurred.

```flint
use "std/fs.fl"

fn first_bytes(path: Slice<u8>, n: usize) -> Result<Buf<u8>, i32> with { Fs, Ffi, Alloc } {
  let mut file = File::open_read(path)?
  let mut out = Buf<u8>::new()
  match file.read(inout out, n) {
    Ok(_) => { Ok(out) }
    Err(code) => {
      out.free()
      Err(code)
    }
  }
}
```

`File` has `open_read`, `open_write`, `open_append`, `read`, `write_all`, `pread`, `seek`, `fsync` and `close`.

## Paths

These functions work on the text of a path. They do not read the disk.

```flint
use "std/fs.fl"

test "paths" {
  check str_eq(path_file_name("/data/report.csv"), "report.csv")
  check str_eq(path_extension("/data/report.csv"), "csv")
  check str_eq(path_parent("/data/report.csv"), "/data")
  provide { Alloc } {
    let p = path_join("/data", "report.csv")
    check str_eq(p.as_slice(), "/data/report.csv")
  }
}
```

## Arguments and environment

`args_get(0)` is the name of the program. The first argument is `args_get(1)`.

```flint title="args.fl"
use "std/env.fl"

fn main() with { Env, Fs, Ffi, Alloc } {
  if args_count() < 2 {
    eprintln("usage: args <name>")
    exit(2)
  }
  if let Some(name) = args_get(1) {
    eprintln(name.as_slice())
  }
}
```

| Function | Result |
|---|---|
| `args_count()`, `args_get(i)`, `args_all()` | The arguments. |
| `env_get(k)`, `env_set(k, v)`, `env_remove(k)` | The environment variables. |
| `current_dir()`, `temp_dir()`, `current_exe()` | A path. |
| `now_ms()` | Milliseconds since 1970. |
| `monotonic_ns()` | A clock that measures time between two events. |
| `sleep_ms(n)` | Stops the thread for `n` milliseconds. |
| `exit(code)` | Ends the program immediately. It does not run `defer`. |

## Start another program

`output` starts the program, waits for it, and collects its text.

```flint
use "std/process.fl"

test "run echo" {
  provide { Env, Ffi, Alloc } {
    let mut cmd = Command::new("/bin/echo")
    cmd.arg("hello")
    match cmd.output() {
      Ok(out) => {
        check out.status == 0
        check str_eq(out.stdout.as_slice(), "hello\n")
      }
      Err(_) => { check false }
    }
  }
}
```

- `cmd.env(k, v)` sets an environment variable. `cmd.cwd(dir)` sets the directory.
- `cmd.status()` waits and returns only the exit code.
- `cmd.output_with_stdin(input)` sends `input` to the child's standard input while reading standard output and standard error with `poll`, so inputs larger than the OS pipe buffer do not deadlock.
- `cmd.spawn()` returns a `Child` immediately. `cmd.spawn_piped()` (or `cmd.stdin_piped()` before `spawn`) connects pipes to the child's standard input, standard output, and standard error.
- On Windows, `cmd` finds a program in `PATH`, with the extensions in `PATHEXT`. It gives the program each argument as you wrote it, also if the program is a `.cmd` or `.bat` file. If there is no such program, the result is `Err(2)`; on other systems the status is 127.
- A `Child` has `pid()`, `write_stdin(data)`, `write_stdin_all(data)`, `close_stdin()`, `read_stdout(inout dst, max)`, `read_stderr(inout dst, max)`, `read_stdout_all()`, `read_stderr_all()`, `try_wait()` (non-blocking), `wait()`, `kill()` (`SIGKILL`), and `kill_signal(sig)`. All open pipe descriptors close when `Child` finishes or drops.
- If a signal stops the program, the status is 128 plus the number of the signal.
