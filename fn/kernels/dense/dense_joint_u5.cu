// F16P2b part 2: the joint product's launches at U = 5 lanes (dense_impl.cuh), a translation unit of their own
#define FN_DENSE_JOINT_U_TU
#include "fn/kernels/dense/dense_impl.cuh"

namespace fn::dense::detail {

template bool launch_joint_u<5>(const joint_desc &, int32_t, bool, bool, fset, const stage_steps *, cudaStream_t);
template bool launch_joint_q8f_u<5>(const joint_desc &, int32_t, cudaStream_t);

}  // namespace fn::dense::detail
