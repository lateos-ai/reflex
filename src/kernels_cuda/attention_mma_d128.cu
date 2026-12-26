// reflex-min-arch: 75
//
// Causal prefill attention on tensor cores for head dim 128. See attention_mma.cuh and
// docs/design/causal-mma-attention.md. `mma.sync`/`ldmatrix` need sm_75, hence the
// directive above: in cubin/fatbin images for older archs the attention bodies compile
// to nothing, and the host checks the compute capability and never launches them there.

#include "attention_mma.cuh"

CMMA_INSTANTIATE(128)
