"""OpenCL-accelerated nearest neighbor search for KD-trees."""

import numpy as np
import pyopencl as cl
import pyopencl.array as cl_array
from typing import Tuple, Optional

# OpenCL kernel for parallel nearest neighbor search
OPENCL_KERNEL = """
typedef struct {
    float point[3];      // Node point coordinates
    int left;            // Left child index (-1 if none)
    int right;           // Right child index (-1 if none)
    int axis;            // Split axis
    int leaf_start;      // Start index in leaf_indices array (-1 if not leaf)
    int leaf_count;      // Number of points in leaf (0 if not leaf)
} KDNode;

__kernel void nearest_neighbor_search(
    __global const float* query_points,      // Query points (N x 3)
    __global const KDNode* nodes,            // KD-tree nodes
    __global const int* leaf_indices,        // Indices of points in leaves
    __global const float* target_points,     // Target point cloud (M x 3)
    __global float* nearest_points,          // Output: nearest points (N x 3)
    __global float* distances,               // Output: distances (N)
    const int num_queries,
    const int root_index
)
{
    int gid = get_global_id(0);
    if (gid >= num_queries) return;
    
    // Load query point
    float query[3];
    query[0] = query_points[gid * 3 + 0];
    query[1] = query_points[gid * 3 + 1];
    query[2] = query_points[gid * 3 + 2];
    
    // Stack for iterative tree traversal (max depth ~64 for most trees)
    int stack[64];
    int stack_ptr = 0;
    stack[stack_ptr++] = root_index;
    
    float best_dist = INFINITY;
    float best_point[3] = {0.0f, 0.0f, 0.0f};
    
    while (stack_ptr > 0) {
        int node_idx = stack[--stack_ptr];
        if (node_idx < 0) continue;
        
        KDNode node = nodes[node_idx];
        
        // Leaf node: check all points in the leaf
        if (node.leaf_count > 0) {
            for (int i = 0; i < node.leaf_count; i++) {
                int pt_idx = leaf_indices[node.leaf_start + i];
                float dx = target_points[pt_idx * 3 + 0] - query[0];
                float dy = target_points[pt_idx * 3 + 1] - query[1];
                float dz = target_points[pt_idx * 3 + 2] - query[2];
                float dist = sqrt(dx*dx + dy*dy + dz*dz);
                
                if (dist < best_dist) {
                    best_dist = dist;
                    best_point[0] = target_points[pt_idx * 3 + 0];
                    best_point[1] = target_points[pt_idx * 3 + 1];
                    best_point[2] = target_points[pt_idx * 3 + 2];
                }
            }
            continue;
        }
        
        // Internal node: check node point
        float dx = node.point[0] - query[0];
        float dy = node.point[1] - query[1];
        float dz = node.point[2] - query[2];
        float dist = sqrt(dx*dx + dy*dy + dz*dz);
        
        if (dist < best_dist) {
            best_dist = dist;
            best_point[0] = node.point[0];
            best_point[1] = node.point[1];
            best_point[2] = node.point[2];
        }
        
        // Determine which child to visit first
        int axis = node.axis;
        float axis_dist = query[axis] - node.point[axis];
        
        int near_node = (axis_dist < 0) ? node.left : node.right;
        int far_node = (axis_dist < 0) ? node.right : node.left;
        
        // Always visit near node
        if (near_node >= 0 && stack_ptr < 64) {
            stack[stack_ptr++] = near_node;
        }
        
        // Visit far node only if splitting plane is within best distance
        if (far_node >= 0 && fabs(axis_dist) < best_dist && stack_ptr < 64) {
            stack[stack_ptr++] = far_node;
        }
    }
    
    // Write results
    nearest_points[gid * 3 + 0] = best_point[0];
    nearest_points[gid * 3 + 1] = best_point[1];
    nearest_points[gid * 3 + 2] = best_point[2];
    distances[gid] = best_dist;
}
"""


class OpenCLNearestNeighbor:
    """OpenCL-accelerated nearest neighbor search for KD-trees."""
    
    def __init__(self, platform_id=None, device_id=None):
        """
        Initialize OpenCL context and compile kernel.
        
        Args:
            platform_id: OpenCL platform ID (None = auto-select)
            device_id: OpenCL device ID (None = auto-select)
        """
        # Get OpenCL platform and device
        platforms = cl.get_platforms()
        if not platforms:
            raise RuntimeError("No OpenCL platforms found")
        
        platform = platforms[platform_id] if platform_id is not None else platforms[0]
        devices = platform.get_devices()
        
        if not devices:
            raise RuntimeError(f"No OpenCL devices found on platform {platform.name}")
        
        device = devices[device_id] if device_id is not None else devices[0]
        
        # Create context and command queue
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(self.ctx)
        self.device = device
        
        # Compile kernel
        self.program = cl.Program(self.ctx, OPENCL_KERNEL).build()
        
        print(f"OpenCL initialized on device: {device.name}")
        print(f"  Max compute units: {device.max_compute_units}")
        print(f"  Max work group size: {device.max_work_group_size}")
        print(f"  Global memory: {device.global_mem_size / 1e9:.2f} GB")
    
    def flatten_kdtree(self, root):
        """
        Flatten KD-tree into arrays for GPU transfer.
        
        Args:
            root: Root node of KD-tree
            
        Returns:
            Tuple of (nodes_array, leaf_indices_array)
        """
        nodes = []
        leaf_indices = []
        node_map = {}  # Map node objects to indices
        
        def traverse(node):
            if node is None:
                return -1
            
            # Assign index to this node
            idx = len(nodes)
            node_map[id(node)] = idx
            
            # Create node struct
            if node.indices is not None:
                # Leaf node
                leaf_start = len(leaf_indices)
                leaf_indices.extend(node.indices)
                node_data = {
                    'point': np.zeros(3, dtype=np.float32),
                    'left': -1,
                    'right': -1,
                    'axis': node.axis,
                    'leaf_start': leaf_start,
                    'leaf_count': len(node.indices)
                }
            else:
                # Internal node
                point = node.point.reshape(-1)[:3].astype(np.float32)
                node_data = {
                    'point': point,
                    'left': -1,  # Will be filled later
                    'right': -1,  # Will be filled later
                    'axis': node.axis,
                    'leaf_start': -1,
                    'leaf_count': 0
                }
            
            nodes.append(node_data)
            
            # Traverse children (depth-first to maintain cache locality)
            left_idx = traverse(node.left) if node.left else -1
            right_idx = traverse(node.right) if node.right else -1
            
            # Update child indices
            nodes[idx]['left'] = left_idx
            nodes[idx]['right'] = right_idx
            
            return idx
        
        traverse(root)
        
        # Convert to structured array for GPU transfer
        dtype = np.dtype([
            ('point', np.float32, 3),
            ('left', np.int32),
            ('right', np.int32),
            ('axis', np.int32),
            ('leaf_start', np.int32),
            ('leaf_count', np.int32)
        ])
        
        nodes_array = np.zeros(len(nodes), dtype=dtype)
        for i, node in enumerate(nodes):
            nodes_array[i]['point'] = node['point']
            nodes_array[i]['left'] = node['left']
            nodes_array[i]['right'] = node['right']
            nodes_array[i]['axis'] = node['axis']
            nodes_array[i]['leaf_start'] = node['leaf_start']
            nodes_array[i]['leaf_count'] = node['leaf_count']
        
        leaf_indices_array = np.array(leaf_indices, dtype=np.int32)
        
        return nodes_array, leaf_indices_array
    
    def search(self, query_points, kdtree_root, target_points) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find nearest neighbors for all query points using OpenCL.
        
        Args:
            query_points: Query points array (N, 3)
            kdtree_root: Root node of KD-tree
            target_points: Target point cloud (M, 3)
            
        Returns:
            Tuple of (nearest_points, distances)
        """
        n_queries = len(query_points)
        
        # Flatten KD-tree
        nodes_array, leaf_indices_array = self.flatten_kdtree(kdtree_root)
        
        # Prepare data for GPU
        query_points_flat = query_points.astype(np.float32).ravel()
        target_points_flat = target_points.astype(np.float32).ravel()
        
        # Create OpenCL buffers
        mf = cl.mem_flags
        query_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, 
                              hostbuf=query_points_flat)
        nodes_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, 
                              hostbuf=nodes_array)
        leaf_indices_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, 
                                      hostbuf=leaf_indices_array)
        target_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, 
                               hostbuf=target_points_flat)
        
        # Output buffers
        nearest_points = np.zeros(n_queries * 3, dtype=np.float32)
        distances = np.zeros(n_queries, dtype=np.float32)
        nearest_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, nearest_points.nbytes)
        dist_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, distances.nbytes)
        
        # Execute kernel
        global_size = (n_queries,)
        local_size = None  # Let OpenCL choose optimal work group size
        
        self.program.nearest_neighbor_search(
            self.queue, global_size, local_size,
            query_buf, nodes_buf, leaf_indices_buf, target_buf,
            nearest_buf, dist_buf,
            np.int32(n_queries), np.int32(0)  # root index is 0
        )
        
        # Read results
        cl.enqueue_copy(self.queue, nearest_points, nearest_buf)
        cl.enqueue_copy(self.queue, distances, dist_buf)
        
        # Reshape results
        nearest_points = nearest_points.reshape(-1, 3)
        
        return nearest_points, distances


def get_opencl_searcher() -> Optional[OpenCLNearestNeighbor]:
    """
    Try to create an OpenCL nearest neighbor searcher.
    Returns None if OpenCL is not available.
    """
    try:
        return OpenCLNearestNeighbor()
    except Exception as e:
        print(f"OpenCL not available: {e}")
        print("Falling back to CPU-based search")
        return None


def list_opencl_devices():
    """List available OpenCL platforms and devices."""
    try:
        import pyopencl as cl
        
        print("\nAvailable OpenCL Platforms and Devices:")
        print("=" * 60)
        
        platforms = cl.get_platforms()
        if not platforms:
            print("No OpenCL platforms found")
            return
        
        for p_idx, platform in enumerate(platforms):
            print(f"\nPlatform {p_idx}: {platform.name}")
            print(f"  Vendor: {platform.vendor}")
            print(f"  Version: {platform.version}")
            
            devices = platform.get_devices()
            for d_idx, device in enumerate(devices):
                print(f"\n  Device {d_idx}: {device.name}")
                print(f"    Type: {cl.device_type.to_string(device.type)}")
                print(f"    Compute units: {device.max_compute_units}")
                print(f"    Max work group size: {device.max_work_group_size}")
                print(f"    Global memory: {device.global_mem_size / 1e9:.2f} GB")
                print(f"    Local memory: {device.local_mem_size / 1024:.0f} KB")
                print(f"    Max clock: {device.max_clock_frequency} MHz")
        
        print("\n" + "=" * 60)
        
    except ImportError:
        print("pyopencl not installed. Install with: pip install pyopencl")
    except Exception as e:
        print(f"Error listing OpenCL devices: {e}")

