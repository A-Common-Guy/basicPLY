#!/usr/bin/env python3
"""Test script to benchmark OpenCL vs CPU nearest neighbor search."""

import numpy as np
import time
from pclouder.kdtree import KDTree
from pclouder.utils import nearest_neighbor_search
from pclouder.nn_opencl import get_opencl_searcher
from joblib import Parallel, delayed


def benchmark_cpu(query_points, tree_root, target_points, n_jobs=4):
    """Benchmark CPU-based nearest neighbor search."""
    start = time.time()
    results = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(nearest_neighbor_search)(p, tree_root, target_points) 
        for p in query_points
    )
    neighbors, distances = zip(*results)
    elapsed = time.time() - start
    return np.array(neighbors), np.array(distances), elapsed


def benchmark_opencl(query_points, tree_root, target_points, searcher):
    """Benchmark OpenCL-based nearest neighbor search."""
    start = time.time()
    neighbors, distances = searcher.search(query_points, tree_root, target_points)
    elapsed = time.time() - start
    return neighbors, distances, elapsed


def main():
    """Run benchmark comparing CPU and OpenCL nearest neighbor search."""
    print("="*70)
    print("OpenCL vs CPU Nearest Neighbor Search Benchmark")
    print("="*70)
    
    # Generate test data
    print("\nGenerating test data...")
    np.random.seed(42)
    
    target_points = np.random.randn(10000, 3).astype(np.float32) * 100
    query_points = np.random.randn(5000, 3).astype(np.float32) * 100
    
    print(f"Target points: {len(target_points):,}")
    print(f"Query points: {len(query_points):,}")
    
    # Build KD-tree
    print("\nBuilding KD-tree...")
    tree = KDTree(leaf_size=128, dimension=3)
    tree_root = tree.build_optimized(target_points)
    print("✓ KD-tree built")
    
    # Test CPU
    print("\n" + "-"*70)
    print("Testing CPU (parallel joblib)...")
    cpu_neighbors, cpu_distances, cpu_time = benchmark_cpu(
        query_points, tree_root, target_points, n_jobs=4
    )
    print(f"✓ CPU search completed in {cpu_time:.3f}s")
    print(f"  Throughput: {len(query_points)/cpu_time:,.0f} queries/sec")
    
    # Test OpenCL
    print("\n" + "-"*70)
    print("Testing OpenCL (GPU)...")
    searcher = get_opencl_searcher()
    
    if searcher is None:
        print("✗ OpenCL not available, skipping GPU benchmark")
        print("\nInstall pyopencl to enable GPU acceleration:")
        print("  sudo apt-get install ocl-icd-opencl-dev")
        print("  pip install pyopencl")
        return
    
    # Warm-up run
    print("  Warming up GPU...")
    _ = searcher.search(query_points[:100], tree_root, target_points)
    
    # Actual benchmark
    print("  Running benchmark...")
    opencl_neighbors, opencl_distances, opencl_time = benchmark_opencl(
        query_points, tree_root, target_points, searcher
    )
    print(f"✓ OpenCL search completed in {opencl_time:.3f}s")
    print(f"  Throughput: {len(query_points)/opencl_time:,.0f} queries/sec")
    
    # Verify results match
    print("\n" + "-"*70)
    print("Verifying results...")
    
    # Check if distances are close (may have small numerical differences)
    distance_error = np.mean(np.abs(cpu_distances - opencl_distances))
    max_distance_error = np.max(np.abs(cpu_distances - opencl_distances))
    
    print(f"  Mean distance error: {distance_error:.6f}")
    print(f"  Max distance error: {max_distance_error:.6f}")
    
    if max_distance_error < 1e-3:
        print("✓ Results match!")
    else:
        print("⚠ Results differ (this may be due to numerical precision)")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"CPU time:     {cpu_time:.3f}s")
    print(f"OpenCL time:  {opencl_time:.3f}s")
    speedup = cpu_time / opencl_time
    print(f"Speedup:      {speedup:.2f}x")
    
    if speedup > 1:
        print(f"\n🚀 OpenCL is {speedup:.2f}x faster!")
        print(f"   You'll save {cpu_time - opencl_time:.2f}s per iteration!")
    else:
        print("\n⚠ OpenCL is not faster for this dataset size")
        print("   GPU acceleration typically helps with larger datasets (10K+ queries)")
    
    print("="*70)


if __name__ == "__main__":
    main()

