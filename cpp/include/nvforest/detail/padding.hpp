/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <nvforest/detail/gpu_support.hpp>

namespace nvforest::detail {

/* Return the value that must be added to val to equal the next multiple of
 * alignment greater than or equal to val */
template <typename T, typename U>
HOST DEVICE auto padding_size(T val, U alignment)
{
  auto result = val;
  if (alignment != 0) {
    auto remainder = val % alignment;
    result         = alignment - remainder;
    result *= (remainder != 0);
  }
  return result;
}

/* Return the next multiple of alignment >= val */
template <typename T, typename U>
HOST DEVICE auto padded_size(T val, U alignment)
{
  return val + padding_size(val, alignment);
}

/* Return the next odd number >= val */
template <typename T>
HOST DEVICE auto odd_padded_size(T val)
{
  return val | T{1};
}

/* Return how many blocks the shared memory of an SM holds when each block asks for shared_mem
 * bytes, after the host divides that memory evenly among the blocks as infer() does. Each block
 * also takes the bytes that the GPU reserves for every block. Requires
 * 0 < shared_mem <= sm_shared_mem. */
template <typename T>
HOST DEVICE auto resident_blocks_by_shared_mem(T shared_mem,
                                               T max_block_shared_mem,
                                               T sm_shared_mem,
                                               T reserved_per_block)
{
  auto divided = sm_shared_mem / (sm_shared_mem / shared_mem);
  if (divided > max_block_shared_mem) { divided = max_block_shared_mem; }
  return sm_shared_mem / (divided + reserved_per_block);
}

/* Return the value that must be added to val to equal the next multiple of
 * alignment less than or equal to val */
template <typename T, typename U>
HOST DEVICE auto downpadding_size(T val, U alignment)
{
  auto result = val;
  if (alignment != 0) { result = val % alignment; }
  return result;
}

/* Return the next multiple of alignment <= val */
template <typename T, typename U>
HOST DEVICE auto downpadded_size(T val, U alignment)
{
  return val - downpadding_size(val, alignment);
}

}  // namespace nvforest::detail
