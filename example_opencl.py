#!/usr/bin/env python3
"""Example demonstrating OpenCL-accelerated ICP registration."""

from pclouder.icp import ICPRegistration
from pclouder.point_cloud import PointCloud
import numpy as np

def main():
    print("="*70)
    print("OpenCL-Accelerated ICP Example")
    print("="*70)
    
    # Example 1: Load point clouds from files
    print("\n1. Loading point clouds...")
    source_path = "pcloud/scene1_perspective1.ply"
    target_path = "pcloud/scene1_perspective2.ply"
    
    # Create ICP instance with OpenCL enabled (default)
    print("\n2. Initializing ICP with OpenCL acceleration...")
    icp = ICPRegistration(source_path, target_path, use_opencl=True)
    
    # The output will show whether OpenCL was successfully initialized
    if icp.opencl_searcher:
        print("   ✓ OpenCL is active - GPU acceleration enabled!")
    else:
        print("   ⚠ OpenCL not available - using CPU fallback")
    
    # Run registration
    print("\n3. Running ICP registration...")
    print("   (Watch for 'NN Search: OpenCL (GPU)' in the output below)")
    print()
    
    transformation, distances, intermediates = icp.register(
        max_iterations=50,
        quality="medium",  # Use medium resolution for good speed/quality balance
        method='point_to_point'
    )
    
    # Display results
    print("\n" + "="*70)
    print("Registration Complete!")
    print("="*70)
    print(f"Final mean distance: {distances[-1]:.4f}")
    print(f"Converged in {len(distances)} iterations")
    print(f"\nTransformation matrix:")
    print(transformation)
    
    # Visualize results
    print("\n4. Visualizing aligned point clouds...")
    print("   (Close the window to continue)")
    icp.visualize_final(transformation)
    
    # Example 2: Compare with CPU-only mode
    print("\n" + "="*70)
    print("Bonus: Comparing with CPU-only mode")
    print("="*70)
    
    print("\n5. Running ICP with CPU-only mode...")
    icp_cpu = ICPRegistration(source_path, target_path, use_opencl=False)
    
    import time
    start = time.time()
    _, distances_cpu, _ = icp_cpu.register(
        max_iterations=50,
        quality="medium",
        method='point_to_point'
    )
    cpu_time = time.time() - start
    
    print(f"\nCPU-only time: {cpu_time:.2f}s")
    print("(Compare with the OpenCL time from step 3 above)")
    
    print("\n" + "="*70)
    print("Done!")
    print("="*70)


if __name__ == "__main__":
    main()

