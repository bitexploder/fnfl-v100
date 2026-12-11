#include "fn/vision/borrow.h"

#include <cuda_runtime.h>

namespace fn::vision {

borrow_set::~borrow_set() {
    free_all();
}

bool borrow_set::take(int32_t card, int32_t device, size_t weight_bytes, size_t scratch_bytes, std::string & err) {
    if (card < 0 || card > 1 || w_[card] != nullptr || s_[card] != nullptr) {
        err = "vision borrow: card " + std::to_string(card) + " is not free to borrow";
        return false;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        err = "vision borrow: cannot select device " + std::to_string(device);
        return false;
    }
    device_[card] = device;
    void * w      = nullptr;
    if (cudaMalloc(&w, weight_bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "vision borrow: the weight arena (" + std::to_string(weight_bytes >> 20) + " MiB) on card " +
              std::to_string(card);
        return false;  // a failed cudaMalloc holds nothing (its out-pointer is not used)
    }
    w_[card] = w;
    n_[card] += weight_bytes;
    void * s = nullptr;
    if (cudaMalloc(&s, scratch_bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "vision borrow: the encoder scratch (" + std::to_string(scratch_bytes >> 20) + " MiB) on card " +
              std::to_string(card);
        return false;
    }
    s_[card] = s;
    n_[card] += scratch_bytes;
    return true;
}

void borrow_set::free_all(size_t * freed) {
    for (int32_t c = 0; c < 2; ++c) {
        if (freed != nullptr) {
            freed[c] = n_[c];
        }
        if (w_[c] == nullptr && s_[c] == nullptr) {
            continue;
        }
        cudaSetDevice(device_[c]);
        if (w_[c] != nullptr) {
            cudaFree(w_[c]);
        }
        if (s_[c] != nullptr) {
            cudaFree(s_[c]);
        }
        w_[c] = s_[c] = nullptr;
        n_[c]         = 0;
    }
}

}  // namespace fn::vision
