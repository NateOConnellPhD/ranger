// Round a*b + c in two steps on every platform, as x86 builds do: clang fuses them into one rounding by default on Apple
// Silicon, which changes last digits and, at near ties, which split is chosen. Included first in every source
// file. (GCC ignores this pragma; it fuses only where FMA instructions are enabled, e.g. arm64 Linux.)
#ifndef NO_FMA_H
#define NO_FMA_H
#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif
#endif
