// Host instrumentation for the exact control flow of a generated TRISC kernel.
// Addresses and loop iterations come from the C++ kernel, never from its plan.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

template <class... Args> void trace(const char *name, Args... args) {
  std::printf("%s", name);
  (std::printf(" %u", static_cast<unsigned>(args)), ...);
  std::puts("");
}

enum class SrcOrder { Reverse };
enum class DataFormat : unsigned { Float32, Float16_b };

constexpr unsigned get_compile_time_arg_val(unsigned index) { return index; }

struct CircularBuffer {
  unsigned id;
  explicit CircularBuffer(unsigned index) : id(index) {}
  void wait_front(unsigned n) { trace("wait", id, n); }
  void pop_front(unsigned n) { trace("pop", id, n); }
  void reserve_back(unsigned n) { trace("reserve", id, n); }
  void push_back(unsigned n) { trace("push", id, n); }
};

template <SrcOrder>
void compute_kernel_hw_startup(unsigned a, unsigned b, unsigned c) {
  trace("startup", a, b, c);
}
void matmul_block_init(unsigned, unsigned, unsigned, unsigned, unsigned,
                       unsigned) {}
void matmul_block(unsigned a, unsigned b, unsigned i, unsigned j, unsigned dst,
                  unsigned transpose, unsigned cols, unsigned rows,
                  unsigned k) {
  trace("matmul", a, b, i, j, dst, transpose, cols, rows, k);
}
void tile_regs_acquire() { trace("acquire"); }
void tile_regs_commit() { trace("commit"); }
void tile_regs_wait() { trace("ready"); }
void tile_regs_release() { trace("release"); }

#define PACK(expr) expr
void llk_pack_reconfig_l1_acc(unsigned flag) { trace("accumulate", flag); }
template <bool absolute>
void pack_tile(unsigned slot, unsigned cb, unsigned offset) {
  static_assert(absolute);
  trace("pack", slot, cb, offset);
}
void pack_tile_block(unsigned slot, unsigned cb, unsigned count) {
  trace("pack_block", slot, cb, count);
}

void pack_reconfig_data_format(unsigned) {}
void init_sfpu(unsigned, unsigned) {}
void copy_tile_init(unsigned) {}
void copy_tile(unsigned cb, unsigned offset, unsigned slot) {
  trace("copy", cb, offset, slot);
}
template <unsigned, unsigned> void typecast_tile_init() {}
template <unsigned from, unsigned to> void typecast_tile(unsigned slot) {
  static_assert(from == static_cast<unsigned>(DataFormat::Float32));
  static_assert(to == static_cast<unsigned>(DataFormat::Float16_b));
  trace("narrow", slot);
}

void kernel_main();
int main() { kernel_main(); }
