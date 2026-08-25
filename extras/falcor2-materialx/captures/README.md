<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

# Generated source snapshots

These files were emitted by Falcor2 revision `1fd6f0be` for the same staged
all-authored-weight thick OpenPBR material on CUDA `compute_120`:

| Arm | File size | SHA-256 |
| --- | ---: | --- |
| Vanilla | 129,279 bytes | `ea8972a0b07dcd945f908b9b50d0415f5887ae746d5474fb6b1f928fead37939` |
| V10 | 264,103 bytes | `11ca16823471a14c6c5e573ca198cfebca064b3351c8ee7072b46d67911dd9e` |

The larger V10 file is intentional: it emits concrete state and explicit
operation schedules to expose scalar dataflow. Run `../benchmark.ps1` to create
a fresh capture including downstream CUDA and PTX for both arms.

