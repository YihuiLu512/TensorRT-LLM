// Constant probe for crates/q36k/src/die.rs (see abi_probe.h): the SM -> die table size and the probe's load granule.
#include "../common/die.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::die::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::die::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::die::" #R, N)
  C(MAX_SMS, Q36K_DIE_MAX_SMS);
  C(LINE_BYTES, kLineBytes);
  return 0;
}
