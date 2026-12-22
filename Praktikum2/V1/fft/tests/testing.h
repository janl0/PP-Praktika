#pragma once
// Minimal test helper: CHECK(cond), CHECK_NEAR(a,b,tol), CHECK_THROWS(expr), TEST_MAIN().
#include <cmath>
#include <iostream>

inline int g_test_failures = 0;
#define CHECK(cond)                                                                   \
  do { if (!(cond)) { ++g_test_failures;                                              \
       std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n"; } } while (0)
#define CHECK_NEAR(a, b, tol)                                                         \
  do { double _a = (a), _b = (b), _t = (tol);                                         \
       if (!(std::fabs(_a - _b) <= _t)) { ++g_test_failures;                          \
         std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK_NEAR failed: " #a "=" << _a \
                   << " " #b "=" << _b << " tol=" << _t << "\n"; } } while (0)
#define CHECK_THROWS(expr)                                                            \
  do { bool _thrown = false; try { (void)(expr); } catch (...) { _thrown = true; }    \
       if (!_thrown) { ++g_test_failures;                                             \
         std::cerr << __FILE__ << ":" << __LINE__ << ": expected exception: " #expr "\n"; } } while (0)
#define TEST_MAIN(body)                                                               \
  int main() { body; if (g_test_failures) { std::cerr << g_test_failures << " failure(s)\n"; return 1; } \
               std::cout << "ok\n"; return 0; }
