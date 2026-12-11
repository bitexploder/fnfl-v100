#pragma once

// VIS1B (keberhart s4, s5): the device memory one image run borrows a card: its weight arena (the whole share, or
// the stream mode's stage arena) and its encoder scratch. free_all frees every allocation that succeeded, also after
// a take that failed part way (s5: a failure on card 1 used to strand card 0's arena and scratch).

#include <cstddef>
#include <cstdint>
#include <string>

namespace fn::vision {

class borrow_set {
  public:
    borrow_set() = default;
    ~borrow_set();
    borrow_set(const borrow_set &)             = delete;
    borrow_set & operator=(const borrow_set &) = delete;

    // card's arena and scratch on device; false (err) when either allocation fails, what succeeded held for free_all
    bool take(int32_t card, int32_t device, size_t weight_bytes, size_t scratch_bytes, std::string & err);
    // every held allocation freed (the caller's consumers of them completed); freed: the bytes a card it held
    void free_all(size_t * freed = nullptr);

    void * weights(int32_t card) const { return w_[card]; }
    void * scratch(int32_t card) const { return s_[card]; }
    size_t held(int32_t card) const { return n_[card]; }
    bool   any() const { return n_[0] != 0 || n_[1] != 0; }

  private:
    int32_t device_[2] = { -1, -1 };
    void *  w_[2]      = { nullptr, nullptr };
    void *  s_[2]      = { nullptr, nullptr };
    size_t  n_[2]      = { 0, 0 };
};

}  // namespace fn::vision
