#!/usr/bin/env python3
"""Utility script to check OpenCL availability and list devices."""

import sys

def check_opencl():
    """Check if OpenCL is available and list devices."""
    print("Checking OpenCL setup...\n")
    
    # Try to import pyopencl
    try:
        import pyopencl as cl
        print("✓ pyopencl is installed")
    except ImportError:
        print("✗ pyopencl is NOT installed")
        print("\nTo install pyopencl:")
        print("  1. Install OpenCL ICD loader:")
        print("     sudo apt-get install ocl-icd-opencl-dev  (Ubuntu/Debian)")
        print("     sudo yum install ocl-icd-devel          (CentOS/RHEL)")
        print("  2. Install pyopencl:")
        print("     pip install pyopencl")
        return False
    
    # List available platforms and devices
    try:
        from pclouder.nn_opencl import list_opencl_devices
        list_opencl_devices()
        
        # Try to create a searcher
        print("\nTesting OpenCL nearest neighbor searcher...")
        from pclouder.nn_opencl import get_opencl_searcher
        searcher = get_opencl_searcher()
        
        if searcher:
            print("✓ OpenCL searcher successfully initialized!")
            print("\nYour ICP will now use GPU acceleration for nearest neighbor search!")
            return True
        else:
            print("✗ Could not initialize OpenCL searcher")
            return False
            
    except Exception as e:
        print(f"\n✗ Error checking OpenCL: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = check_opencl()
    sys.exit(0 if success else 1)

