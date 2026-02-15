
import mmcv
import numpy as np
import open3d as o3d
import os

def main():
    pkl_path = '/root/autodl-tmp/FOD/SOSDaR24/sosdar24_infos_train.pkl'
    data = mmcv.load(pkl_path)
    
    print(f"Loaded {len(data)} samples from {pkl_path}")
    
    if len(data) > 0:
        info = data[0]
        pcd_path = info['lidar_path']
        print(f"Checking PCD: {pcd_path}")
        
        if not os.path.exists(pcd_path):
            print("File does not exist!")
            # Try to fix path if it's relative or has wrong root
            # In create_data.py, we used absolute paths?
            # Let's check what's in the pkl
            pass
        
        try:
            pcd = o3d.io.read_point_cloud(pcd_path)
            points = np.asarray(pcd.points)
            print(f"Num points: {points.shape[0]}")
            if points.shape[0] > 0:
                print(f"Range X: {points[:, 0].min():.2f} to {points[:, 0].max():.2f}")
                print(f"Range Y: {points[:, 1].min():.2f} to {points[:, 1].max():.2f}")
                print(f"Range Z: {points[:, 2].min():.2f} to {points[:, 2].max():.2f}")
            else:
                print("Point cloud is empty!")
        except Exception as e:
            print(f"Error reading PCD: {e}")

if __name__ == '__main__':
    main()
