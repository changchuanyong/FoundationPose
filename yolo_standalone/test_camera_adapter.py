"""Camera adapter contract tests with simulated SDK frames, not physical hardware."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
import detect


class Profile:
    def as_video_stream_profile(self):return self
    def get_intrinsic(self):return NS(width=8,height=6,fx=100.,fy=110.,cx=4.,cy=3.)
    def get_distortion(self):return NS(model='OBCameraDistortionModel.NONE',k1=0,k2=0,k3=0,k4=0,k5=0,k6=0,p1=0,p2=0)


class Frame:
    def __init__(self,depth=False,width=8,height=6,timestamp=1000000):
        self.depth,self.w,self.h,self.timestamp=depth,width,height,timestamp
    def get_width(self):return self.w
    def get_height(self):return self.h
    def get_format(self):return 'Y16' if self.depth else 'RGB'
    def get_data(self):
        if self.depth:return np.full((self.h,self.w),4000,np.uint16).tobytes()
        return np.tile(np.array([255,0,0],np.uint8),(self.h,self.w,1)).tobytes()
    def get_depth_scale(self):return .25
    def get_timestamp_us(self):return self.timestamp
    def get_stream_profile(self):return Profile()


class Frames:
    def __init__(self,depth):self.depth=depth
    def get_color_frame(self):return Frame()
    def get_depth_frame(self):return self.depth
    def as_frame_set(self):return self


def fake_sdk(aligned_width=8,skew_us=20000):
    state=NS(started=0,stopped=0,aligned=0,sync=False,match=False,streams=[])
    class Profiles:
        def get_video_stream_profile(self,*args):return Profile()
        def get_default_video_stream_profile(self):return Profile()
    class Config:
        def enable_stream(self,profile):state.streams.append(profile)
        def set_frame_aggregate_output_mode(self,mode):state.aggregate=mode
    class Pipeline:
        def __init__(self,device):pass
        def get_stream_profile_list(self,kind):return Profiles()
        def enable_frame_sync(self):state.sync=True
        def start(self,config):state.started+=1
        def wait_for_frames(self,timeout):return Frames(Frame(True,4,3,1000000+skew_us))
        def stop(self):state.stopped+=1
    class Align:
        def __init__(self,align_to_stream):state.align_target=align_to_stream
        def set_match_target_resolution(self,yes):state.match=yes
        def process(self,frames):
            state.aligned+=1
            return Frames(Frame(True,aligned_width,6,1000000+skew_us))
    ob=NS(Pipeline=Pipeline,Config=Config,AlignFilter=Align,
          OBFormat=NS(MJPG='MJPG',RGB='RGB',BGR='BGR',YUYV='YUYV',Y16='Y16'),
          OBSensorType=NS(COLOR_SENSOR='color',DEPTH_SENSOR='depth'),
          OBFrameAggregateOutputMode=NS(FULL_FRAME_REQUIRE='full'),
          OBStreamType=NS(COLOR_STREAM='color'))
    return ob,state


class AdapterTests(unittest.TestCase):
    def make_inventory(self,ob):return (ob,object(),[(object(),{'name':'Orbbec Gemini 335L','serial':'HEAD_TEST'})])
    def test_aligned_depth_scale_rgb_intrinsics_and_cleanup(self):
        ob,state=fake_sdk()
        with patch.object(detect,'list_devices',return_value=self.make_inventory(ob)):
            gen=detect.camera_frames('HEAD_TEST');frame=next(gen);gen.close()
        self.assertEqual(frame['depth_mm'].shape,(6,8))
        np.testing.assert_allclose(frame['depth_mm'],1000.)
        np.testing.assert_array_equal(frame['image'][0,0],[0,0,255])
        self.assertEqual(frame['calibration']['fx'],100.)
        self.assertEqual(frame['color_timestamp_ms'],1000.)
        self.assertEqual(frame['depth_timestamp_ms'],1020.)
        self.assertTrue(state.sync and state.match)
        self.assertEqual(state.align_target,'color')
        self.assertEqual(state.stopped,1)
        self.assertEqual(len(state.streams),2)
    def test_misaligned_depth_cannot_be_resized_into_xyz(self):
        ob,state=fake_sdk(aligned_width=4)
        with patch.object(detect,'list_devices',return_value=self.make_inventory(ob)):
            with self.assertRaisesRegex(RuntimeError,'dimensions'):next(detect.camera_frames('HEAD_TEST'))
        self.assertEqual(state.stopped,1)
    def test_timestamp_skew_never_yields_wrong_depth(self):
        ob,state=fake_sdk(skew_us=1000000)
        with patch.object(detect,'list_devices',return_value=self.make_inventory(ob)):
            with self.assertRaisesRegex(RuntimeError,'timestamp mismatch'):next(detect.camera_frames('HEAD_TEST'))
        self.assertEqual(state.aligned,0)
        self.assertEqual(state.stopped,1)
    def test_color_only_has_no_fake_depth(self):
        ob,state=fake_sdk()
        with patch.object(detect,'list_devices',return_value=self.make_inventory(ob)):
            gen=detect.camera_frames('HEAD_TEST',color_only=True);frame=next(gen);gen.close()
        self.assertIsNone(frame['depth_mm'])
        self.assertIsNone(frame['calibration'])
        self.assertFalse(state.sync)
        self.assertEqual(len(state.streams),1)


if __name__=='__main__':unittest.main(verbosity=2)
