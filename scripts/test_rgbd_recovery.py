"""Real-camera integration test with one explicitly injected read timeout."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/fdpose_perception/fdpose_perception'))
from live_pose import main, parse_args
from fdpose_perception.orbbec_ros import OrbbecRosSource
from fdpose_perception.camera import RGBDTimeout

original=OrbbecRosSource.read_frame
injected=False

def read_with_single_timeout(self):
    global injected
    if self._frame_number >= 60 and not injected:
        injected=True
        raise RGBDTimeout('TEST: single injected interruption, not an actual USB failure')
    return original(self)

if __name__=='__main__':
    OrbbecRosSource.read_frame=read_with_single_timeout
    main()
    if not injected:
        raise RuntimeError('Recovery test did not reach the injected interruption')
