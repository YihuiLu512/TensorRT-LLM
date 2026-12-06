// Layout probe of the kernel parameter structs, the include/q36k structs and the constants mirrored in Rust
// (crates/q36k). One probe per area or Rust module group, abi_<area>[_<part>].cu; it includes the .cu it checks (so the
// anonymous-namespace structs are visible), is built as a host program by csrc/cubins/build.sh and prints one line per
// struct, per field and per constant:
//   <Rust type path> TAB - TAB <sizeof> TAB <alignof>
//   <Rust type path> TAB <field> TAB <offsetof> TAB <sizeof field>
//   <Rust const path> TAB = TAB <value> TAB 0
// crates/q36k/build.rs turns the lines into compile-time assertions on the #[repr(C)] mirrors and the Rust constants.
// Every probe defines, at its top, the three macros of crates/q36k/STYLE.md over these (R the Rust path below the
// probe's prefix, stringized; an R that starts with `crate::` is absolute and replaces the prefix):
//   #define S(T, R) Q36K_ABI_STRUCT("crate::<area>::" #R, T)
//   #define F(T, R, f) Q36K_ABI_FIELD("crate::<area>::" #R, T, f)
//   #define C(R, N) Q36K_ABI_CONST("crate::<area>::" #R, N)
// and, only where a Rust field name differs from the C one (C `in` -> Rust `input`, upstream camelCase -> snake_case):
//   #define FA(T, R, f, rf) Q36K_ABI_FIELD_AS("crate::<area>::" #R, T, f, #rf)
#pragma once
#include <cstddef>
#include <cstdio>

#define Q36K_ABI_STRUCT(rs, T) std::printf("%s\t-\t%zu\t%zu\n", rs, sizeof(T), alignof(T))
#define Q36K_ABI_FIELD(rs, T, f) std::printf("%s\t%s\t%zu\t%zu\n", rs, #f, offsetof(T, f), sizeof(T::f))
#define Q36K_ABI_FIELD_AS(rs, T, f, rsf) std::printf("%s\t%s\t%zu\t%zu\n", rs, rsf, offsetof(T, f), sizeof(T::f))
// A constant N (integral): the Rust constant at `rs` must equal it.
#define Q36K_ABI_CONST(rs, N) std::printf("%s\t=\t%lld\t0\n", rs, static_cast<long long>(N))
