/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <nvforest/detail/cuda_check.hpp>
#include <nvforest/detail/index_type.hpp>
#include <nvforest/device_type.hpp>

#include <cuda_runtime_api.h>

#include <vector>

namespace nvforest::detail {

inline auto get_current_device_id()
{
  int device_id;
  cuda_check(cudaGetDevice(&device_id));
  return device_id;
}

inline auto get_max_shared_mem_per_block(int device_id)
{
  auto thread_local cache = std::vector<int>{};
  if (cache.size() == 0) {
    auto device_count = int{};
    cuda_check(cudaGetDeviceCount(&device_count));
    cache.resize(device_count);
    for (auto dev = 0; dev < device_count; ++dev) {
      cuda_check(
        cudaDeviceGetAttribute(&(cache[dev]), cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    }
  }
  return index_type(cache.at(device_id));
}

inline auto get_sm_count(int device_id)
{
  auto thread_local cache = std::vector<int>{};
  if (cache.size() == 0) {
    auto device_count = int{};
    cuda_check(cudaGetDeviceCount(&device_count));
    cache.resize(device_count);
    for (auto dev = 0; dev < device_count; ++dev) {
      cuda_check(cudaDeviceGetAttribute(&(cache[dev]), cudaDevAttrMultiProcessorCount, dev));
    }
  }
  return index_type(cache.at(device_id));
}

inline auto get_max_threads_per_sm(int device_id)
{
  auto result = int{};
  cuda_check(cudaDeviceGetAttribute(&result, cudaDevAttrMaxThreadsPerMultiProcessor, device_id));
  return index_type(result);
}

inline auto get_max_shared_mem_per_sm(int device_id)
{
  auto thread_local cache = std::vector<int>{};
  if (cache.size() == 0) {
    auto device_count = int{};
    cuda_check(cudaGetDeviceCount(&device_count));
    cache.resize(device_count);
    for (auto dev = 0; dev < device_count; ++dev) {
      cuda_check(
        cudaDeviceGetAttribute(&(cache[dev]), cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    }
  }
  return index_type(cache.at(device_id));
}

inline auto get_reserved_shared_mem_per_block(int device_id)
{
  auto result = int{};
  cuda_check(cudaDeviceGetAttribute(&result, cudaDevAttrReservedSharedMemoryPerBlock, device_id));
  return index_type(result);
}

/* The GPU rounds the shared memory of a block up to this unit: 256 bytes up to compute capability
 * 7.x and 128 bytes from 8.0 on */
inline auto get_shared_mem_allocation_unit(int device_id)
{
  auto major = int{};
  cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id));
  return index_type(major >= 8 ? 128 : 256);
}

inline auto get_mem_clock_rate(int device_id)
{
  auto result = int{};
  cuda_check(cudaDeviceGetAttribute(&result, cudaDevAttrMemoryClockRate, device_id));
  return index_type(result);
}

inline auto get_core_clock_rate(int device_id)
{
  auto result = int{};
  cuda_check(cudaDeviceGetAttribute(&result, cudaDevAttrClockRate, device_id));
  return index_type(result);
}

/* The maximum number of bytes that can be read in a single instruction */
auto constexpr static const MAX_READ_CHUNK        = index_type{128};
auto constexpr static const MAX_BLOCKS            = index_type{65536};
auto constexpr static const WARP_SIZE             = index_type{32};
auto constexpr static const MAX_THREADS_PER_BLOCK = index_type{256};
#ifdef __CUDACC__
#if __CUDA_ARCH__ == 720 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 860 || \
  __CUDA_ARCH__ == 870 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1070 ||  \
  __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210
auto constexpr static const MAX_THREADS_PER_SM = index_type{1024};
#else
auto constexpr static const MAX_THREADS_PER_SM = index_type{2048};
#endif
#else
auto constexpr static const MAX_THREADS_PER_SM = index_type{2048};
#endif

auto constexpr static const MIN_BLOCKS_PER_SM = MAX_THREADS_PER_SM / MAX_THREADS_PER_BLOCK;

}  // namespace nvforest::detail
