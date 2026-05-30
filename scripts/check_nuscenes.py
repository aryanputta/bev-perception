import argparse
from nuscenes.nuscenes import NuScenes

p = argparse.ArgumentParser()
p.add_argument("--data_root", default="data/nuscenes")
p.add_argument("--version",   default="v1.0-mini")
args = p.parse_args()

nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
print(f"Scenes:  {len(nusc.scene)}")
print(f"Samples: {len(nusc.sample)}")
print(f"Cameras: {[s['channel'] for s in nusc.sensor if 'CAM' in s['channel']]}")
print("nuScenes loaded OK")
