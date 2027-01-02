import ctypes

import c

m = c.mk(250)
assert ctypes.sizeof(m) == 120 and ctypes.sizeof(c.Rgb) == 3
assert m.b == -300 and m.px[1].g == 5 and m.grid[1][0] == 4 and m.k == -9 and m.d is True
assert c.total(m) == 250 - 300 + 65535 + 6 + 8 - 5 + 6 - 9
assert c.Rgb(1, 2, 3) == c.Rgb(1, 2, 3) != c.Rgb(1, 2, 4)
assert c.Mix(a=3, arr=[1, 2, 3]).arr[1] == 2
assert "arr=[1, 2, 65535]" in repr(m)
