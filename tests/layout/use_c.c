#include "c.h"
#include <assert.h>

_Static_assert(sizeof(Rgb) == 3, "three bytes");
_Static_assert(sizeof(Mix) == 120, "the layout of C");

int main(void) {
  Mix m;
  mk(&m, 250);
  assert(m.a == 250 && m.b == -300 && m.c == 1.25f && m.d && m.e == 1ull << 50);
  assert(m.arr[0] == 1 && m.arr[2] == 65535 && m.px[1].g == 5 && m.n.b == 9 && m.i == -5);
  assert(m.grid[1][0] == 4 && m.w[0] == 77 && m.w[1] == 0 && m.k == -9);
  assert(m.big_tag == 0 && m.big_payload[0] == 11 && m.big_payload[2] == 13);
  assert(m.s_len == 3 && m.s_ptr[0] == 'h');
  assert(total(&m) == 250 - 300 + 65535 + 6 + 8 - 5 + 6 - 9);
  bump(&m);
  assert(m.b == 5 && m.px[1].b == 200 && m.grid[1][2] == 100);
  Rgb r[3] = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
  assert(redsum(r, 3) == 12);
  return 0;
}
