/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <nvforest/detail/padding.hpp>

#include <gtest/gtest.h>

#include <cstdint>

namespace nvforest::detail {

TEST(Padding, OddPaddedSizeKeepsOddValues)
{
  EXPECT_EQ(odd_padded_size(1u), 1u);
  EXPECT_EQ(odd_padded_size(17u), 17u);
  EXPECT_EQ(odd_padded_size(std::uint64_t{4095}), std::uint64_t{4095});
}

TEST(Padding, OddPaddedSizeRoundsEvenValuesUp)
{
  EXPECT_EQ(odd_padded_size(0u), 1u);
  EXPECT_EQ(odd_padded_size(16u), 17u);
  EXPECT_EQ(odd_padded_size(std::uint64_t{4096}), std::uint64_t{4097});
}

TEST(Padding, ResidentBlocksCountTheReservedSharedMemory)
{
  // 100 KB per SM and 99 KB per block, as on compute capability 8.9 and 12.0, with 1 KB reserved
  auto const block = std::uint32_t{101376};
  auto const sm    = std::uint32_t{102400};
  auto const unit  = std::uint32_t{128};
  EXPECT_EQ(
    resident_blocks_by_shared_mem(std::uint32_t{14628}, block, sm, unit, std::uint32_t{1024}), 6u);
  EXPECT_EQ(
    resident_blocks_by_shared_mem(std::uint32_t{17066}, block, sm, unit, std::uint32_t{1024}), 5u);
  EXPECT_EQ(resident_blocks_by_shared_mem(
              std::uint32_t{17066}, block, sm, std::uint32_t{1}, std::uint32_t{0}),
            6u);
}

TEST(Padding, ResidentBlocksFollowTheEvenDivisionOfSharedMemory)
{
  // A block of 14,900 bytes is divided up to 17,066 bytes, and five such blocks fit with the
  // reserved memory, while a block of 14,000 bytes is divided up to 14,628 bytes, and six fit.
  auto const block = std::uint32_t{101376};
  auto const sm    = std::uint32_t{102400};
  auto const unit  = std::uint32_t{128};
  EXPECT_EQ(
    resident_blocks_by_shared_mem(std::uint32_t{14000}, block, sm, unit, std::uint32_t{1024}), 6u);
  EXPECT_EQ(
    resident_blocks_by_shared_mem(std::uint32_t{14900}, block, sm, unit, std::uint32_t{1024}), 5u);
  EXPECT_EQ(
    resident_blocks_by_shared_mem(std::uint32_t{8192}, block, sm, unit, std::uint32_t{1024}),
    resident_blocks_by_shared_mem(std::uint32_t{8320}, block, sm, unit, std::uint32_t{1024}));
}

TEST(Padding, ResidentBlocksRoundToTheAllocationUnit)
{
  // A block of 6,408 bytes is divided up to 6,826 bytes, which the GPU allocates as 6,912 bytes.
  // Twelve such blocks fit, while thirteen blocks of 6,400 bytes fit.
  auto const block = std::uint32_t{101376};
  auto const sm    = std::uint32_t{102400};
  EXPECT_EQ(resident_blocks_by_shared_mem(
              std::uint32_t{6400}, block, sm, std::uint32_t{128}, std::uint32_t{1024}),
            13u);
  EXPECT_EQ(resident_blocks_by_shared_mem(
              std::uint32_t{6408}, block, sm, std::uint32_t{128}, std::uint32_t{1024}),
            12u);
  EXPECT_EQ(resident_blocks_by_shared_mem(
              std::uint32_t{6408}, block, sm, std::uint32_t{1}, std::uint32_t{1024}),
            13u);
}

}  // namespace nvforest::detail
