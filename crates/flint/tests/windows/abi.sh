#!/bin/bash
# Compile abi.c and put its machine code into abi.fl.
set -e
cd "$(dirname "$0")"
obj=$(mktemp)
trap 'rm -f "$obj"' EXIT
clang -target x86_64-pc-windows-msvc -O1 -ffreestanding -fno-stack-protector \
  -fno-asynchronous-unwind-tables -c abi.c -o "$obj"
python3 - "$obj" <<'PY'
import re, struct, sys
coff = open(sys.argv[1], "rb").read()
_, sections, _, symbols, count = struct.unpack_from("<HHIII", coff)
text = struct.unpack_from("<8sIIIIIIHHI", coff, 20)
assert text[0] == b".text\0\0\0" and text[7] == 0, "abi.c must not need relocations"
code = coff[text[4] : text[4] + text[3]]
strings, names, i = symbols + 18 * count, [], 0
while i < count:
    raw, at, section, _, _, aux = struct.unpack_from("<8sIhHBB", coff, symbols + 18 * i)
    if raw[:4] == bytes(4):
        start = strings + struct.unpack_from("<I", raw, 4)[0]
        raw = coff[start : coff.index(b"\0", start)]
    name = raw.rstrip(b"\0").decode()
    if section == 1 and re.match(r"f\d\d_", name):
        names.append((name, at))
    i += 1 + aux
lines = ["const CODE: [%d]u8 = [" % len(code)]
lines += ["  " + " ".join("%d," % b for b in code[k : k + 24]) for k in range(0, len(code), 24)]
lines += ["]"] + ["const %s: u64 = %d" % (n.upper(), at) for n, at in names]
fl = open("abi.fl").read()
head, rest = fl.split("// BEGIN abi.sh\n")
_, tail = rest.split("// END abi.sh\n")
open("abi.fl", "w").write(head + "// BEGIN abi.sh\n" + "\n".join(lines) + "\n// END abi.sh\n" + tail)
PY
