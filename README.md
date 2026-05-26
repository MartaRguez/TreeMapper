# TreeMapper

> Individual tree segmentation in LiDAR point clouds using voxelization and the Mapper algorithm.

## Overview

**TreeMapper** is a fast pipeline for isolating individual trees in forest LiDAR point clouds. It combines voxelization for efficient downsampling, DBSCAN for initial clustering, and the **Mapper algorithm** from Topological Data Analysis (TDA) to refine segmentation and reduce over-segmentation.

## Motivation

Accurate individual tree segmentation is a key step in forest inventory, biomass estimation, and ecological monitoring. Existing methods often struggle with dense canopies or produce over-segmented results. TreeMapper explores a topology-based refinement step to improve robustness and computational efficiency.
