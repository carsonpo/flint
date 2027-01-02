# JavaScript

`flint build --emit js` writes a WebAssembly module, a JavaScript wrapper and TypeScript types. The result runs in Node.js, Bun and browsers.

## Make a module

Save the [`dot` kernel](SIMD.md#a-portable-kernel) as `dot.fl`. Then build it:

```bash
flint build --emit js dot.fl -o dot.mjs
```

| File | Contents |
|---|---|
| `dot.wasm` | The compiled code. |
| `dot.mjs` | The JavaScript functions. |
| `dot.d.ts` | The TypeScript types. |

Call the function. The import loads the WebAssembly file, so there is no setup call.

```js
import { dot } from "./dot.mjs";

const a = new Float32Array([1, 2, 3]);
const b = new Float32Array([4, 5, 6]);
console.log(dot(a, b)); // 32
```

In a browser, put the `.wasm` file next to the `.mjs` file on the server.

## Avoid copies

WebAssembly has its own memory. For each call, the wrapper copies the array into that memory and then releases it. If you call a kernel many times on the same data, copy the data one time:

```js
import { memory, alloc, free, wasm } from "./dot.mjs";

const n = 65536;
const size = n * 4; // 4 bytes for each f32
const ptr = alloc(size);

new Float32Array(memory.buffer, ptr, n).fill(2);
console.log(wasm.dot(ptr, n, ptr, n)); // 262144

free(ptr, size);
```

- `wasm.dot` takes a pointer and a length for each slice.
- Give `free` the same size that you gave `alloc`.
- `alloc` can grow the memory. After you call it, make each typed array again.

## Types

| Flint | TypeScript |
|---|---|
| Integers with 32 bits or less, `usize` | `number` |
| `u64`, `i64` | `bigint` |
| `f32`, `f64` | `number` |
| `bool` | `boolean` |
| `Slice<u8>` | `Uint8Array`, `ArrayBuffer` or `string` |
| `Slice<f32>` | `Float32Array` |
| `Slice<f64>` | `Float64Array` |
| `linear struct` | `number` (a handle) |

JavaScript does not release a handle. Call your `move` function when you are finished with it.

Do not return an `Option` or a `Result` from an `@export` function. Refer to [Option and Result](RESULTS.md#functions-for-other-languages).

## Make the file smaller

Add `-Oz`. This table shows the size of the `dot` module:

| Command | `dot.wasm` |
|---|---:|
| `flint build --emit js` | 1,386 bytes |
| `flint build --emit js -Oz` | 923 bytes |
| `flint build --target wasm32 --no-glue -Oz` | 308 bytes |

`-Oz` and `-Os` keep values out of local variables where they can, put small integers in 32 bits, and write equal code once. They do not change what the program does.

With `--no-glue`, `-Oz` also removes the parts of the runtime that the program does not use.

### Example

[canary_wasm_zip_battery.fl](../examples/canary_wasm_zip_battery.fl) is a compression library for the browser. It exports DEFLATE, CRC-32 and a ZIP reader, and it has no imports. `-Oz` changes its size from 206 KB to 33 KB.

## Build only the WebAssembly file

If your program loads WebAssembly itself, use `--no-glue`:

```bash
flint build --target wasm32 --no-glue dot.fl -o dot.wasm
```

A program in WebAssembly uses released memory again. A buffer that grows extends its own block if the memory after it is free. If not, it moves to a new block.

Each module exports `__flint_reset_heap()`, also with `--no-glue` and `-Oz`. Call it between two independent calls to release all memory of the module.

## Set the stack size

A WebAssembly module keeps local arrays and structs on a stack in linear memory. The stack has 65,536 bytes. If your program has large local arrays or deep recursion, make the stack larger:

```bash
flint build --target wasm32 --stack-size 1048576 dot.fl -o dot.wasm
```

The size can be from 1,024 to 1,073,741,824 bytes. A larger stack uses more memory when the module runs. It does not make the file larger.

There is no check for the end of the stack. If the stack is too small, the program can write over its own constants.
