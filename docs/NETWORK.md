# Network

These modules work on macOS, Linux and Windows. They do not work on WebAssembly.

| Module | Use |
|---|---|
| `std/http.fl` | An HTTP/1.1 client and server, and server-sent events. |
| `std/ws.fl` | A WebSocket client and server. |
| `std/tls.fl` | A TLS client. It needs OpenSSL 3 on the computer. |
| `std/net.fl` | TCP connections, and an event loop. |

A function that can fail returns a [`Result`](RESULTS.md) with an `i32` error.

## Send an HTTP request

```flint title="fetch.fl"
use "std/http.fl"
use "std/io.fl"

fn main() with { Net, Fs, Ffi, Alloc } {
  match http_request_simple("127.0.0.1", 8080, "GET", "/", "") {
    Ok(resp) => {
      let _ = stdout_write_all(resp.body_slice())
    }
    Err(_) => {
      let _ = stderr_write_all("The request failed.\n")
    }
  }
}
```

The response has `status`, `body_slice()` and `header_get(name)`. To send your own headers, use `http_request` with a `Buf<HttpHeader>`. These functions do not use TLS, so they cannot open an `https` address.

## Make an HTTP server

This server handles one connection at a time.

```flint title="server.fl"
use "std/net.fl"
use "std/http.fl"

fn handle(fd: i32) with { Net, Alloc } {
  match read_http_request(fd, 1048576) {
    Ok(req) => {
      if str_eq(req.path_slice(), "/") {
        let _ = write_http_response(fd, 200, "OK", "text/plain", "Hello\n")
      } else {
        let _ = write_http_response(fd, 404, "Not Found", "text/plain", "Not found\n")
      }
    }
    Err(_) => {
      let _ = write_http_response(fd, 400, "Bad Request", "text/plain", "")
    }
  }
}

fn main() with { Net, Alloc } {
  if let Ok(server) = tcp_bind_loopback(8080) {
    while true {
      if let Ok(fd) = tcp_accept_fd(server.fd) {
        handle(fd)
        let _ = tcp_close(fd)
      }
    }
  }
}
```

```bash
flint build server.fl -o server
./server &
curl http://127.0.0.1:8080/
```

- The second argument of `read_http_request` is the largest body that the server accepts.
- A request has `method_slice()`, `path_slice()`, `query_slice()`, `body_slice()` and `header_get(name)`.
- `tcp_bind_loopback` accepts connections only from the same computer. To accept connections from other computers, use `tcp_bind_any`.
- A file descriptor is an `i32`, not a linear value. The compiler does not tell you if you forget `tcp_close`.

## Send events to a browser

`SseStream` sends server-sent events. Make it after you read the request.

```flint
use "std/http.fl"

fn send_ticks(fd: i32) -> Result<i32, i32> with { Net, Alloc } {
  let mut events = SseStream::begin(fd)?
  for i in 0..10 {
    if events.is_client_disconnected() { break }
    let _ = events.send_event("tick", "{}")
  }
  events.finish()
}
```

## WebSocket

`ws_connect` opens a connection. In a server, read the HTTP request, then call `ws_accept(fd, req)`.

```flint
use "std/ws.fl"

fn echo_once(port: u16) -> Result<usize, i32> with { Net, Ffi, Alloc } {
  let mut conn = ws_connect("127.0.0.1", port, "/")?
  let _ = conn.send_text("hello")?
  let frame = conn.recv_frame()?
  let text = frame.payload_slice()
  Ok(text.len)
}
```

`WsConn` has `send_text`, `send_binary`, `send_ping`, `send_pong`, `send_close` and `recv_frame`.

## TLS

`TlsClient` loads OpenSSL when the program runs. Call `tls_is_available()` to find out if OpenSSL is on the computer.

```flint
use "std/tls.fl"

fn fetch(host: Slice<u8>) -> Result<Buf<u8>, i32> with { Net, Ffi, Alloc } {
  let mut conn = TlsClient::connect(host, 443, true)?
  let _ = conn.write_all("GET / HTTP/1.0\r\n\r\n")?
  let mut out = Buf<u8>::new()
  match conn.read(inout out, 65536) {
    Ok(_) => { Ok(out) }
    Err(code) => {
      out.free()
      Err(code)
    }
  }
}
```

The third argument of `connect` tells the client to examine the certificate. Always use `true`, except in a test on your own computer.

## TCP

| Function | Result |
|---|---|
| `tcp_connect_host(host, port)` | Finds the address of the host and connects to it. |
| `tcp_bind_loopback(port)`, `tcp_bind_any(port)` | Starts to listen. The result has `fd` and `port`. |
| `tcp_accept_fd(fd)` | Waits for a connection. |
| `tcp_read_some(fd, inout out, max)` | Reads the bytes that are available. |
| `tcp_read_exact(fd, inout out, n)`, `tcp_write_all(fd, data)` | Reads or writes the full quantity. |
| `tcp_close(fd)` | Closes the connection. |

If the port is 0, the operating system selects one. Read it from the `port` field.
