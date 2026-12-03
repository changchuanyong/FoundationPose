"""Validate pipe mesh, SAM2 and FoundationPose CUDA with synthetic RGB-D, not camera accuracy."""
from pathlib import Path
import sys
import json
import os
from time import perf_counter

root = Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ['FDPOSE_ROOT'] = str(root)
sys.path.insert(0, str(root/'src/fdpose_perception/fdpose_perception'))
from live_pose import parse_args, bootstrap
import numpy as np
import torch

output = root/'artifacts'/('pipe-synthetic-'+str(__import__('time').time_ns()))
args = parse_args(['--part','dn110_u031','--target-roi','.1','.1','.9','.9',
                   '--serial','CP2C5630002S','--output',str(output)])
model = bootstrap(args, root)
from estimater import nvdiffrast_render
from fdpose_perception.adapters.foundationpose import make_validate

H, W = 240, 320
K = np.array([[300.,0,W/2],[0,300.,H/2],[0,0,1.]])
angle = .7
truth = np.eye(4, dtype=np.float32)
truth[:3,:3] = [[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]]
truth[2,3] = .55

def render(pose):
    with torch.inference_mode():
        color, depth, _ = nvdiffrast_render(
            K=K,H=H,W=W,ob_in_cams=torch.tensor(pose,device='cuda')[None],
            glctx=model.estimator.glctx,mesh_tensors=model.estimator.mesh_tensors,
            output_size=(H,W),use_light=True)
    rgb=(color[0].detach().cpu().numpy()*255).astype(np.uint8)
    z=depth[0].detach().cpu().numpy()
    rgb[z==0]=[35,40,45]
    return rgb,z

rgb,depth=render(truth)
mask=depth>0
assert mask.sum()>128
ys,xs=np.nonzero(mask)
box=np.array([xs.min()-3,ys.min()-3,xs.max()+4,ys.max()+4])
sam_mask,sam_score=model.segmenter.segment_box(rgb,box)
assert sam_mask.shape==mask.shape and sam_mask.sum()>128
detection=model.detector.predict(np.ascontiguousarray(rgb[:,:,::-1]),.5)
start=perf_counter()
pose=model.session.register(rgb,depth,K,mask,iterations=3)
register_ms=(perf_counter()-start)*1000
assert model.estimator.pose_last is not None
assert pose.shape==(4,4) and np.isfinite(pose).all() and pose[2,3]>0
validation=make_validate(model.corners,model.estimator,K)(pose,box,depth)
np.savetxt(output/'registered_pose.txt',pose)
assert validation['accepted'],validation
truth[0,3]=.003
rgb,depth=render(truth)
start=perf_counter()
tracked=model.session.track(rgb,depth,K)
track_ms=(perf_counter()-start)*1000
assert tracked.shape==(4,4) and np.isfinite(tracked).all() and tracked[2,3]>0
np.savetxt(output/'tracked_pose.txt',tracked)
import cv2
cv2.imwrite(str(output/'synthetic_rgb.jpg'),rgb[:,:,::-1])
summary={'test':'synthetic_pipe_rgbd_only','real_camera_accuracy_validated':False,
         'device':torch.cuda.get_device_name(),'mesh_extent_m':model.mesh.extents.tolist(),
         'mesh_watertight':bool(model.mesh.is_watertight),'faces':len(model.mesh.faces),
         'sam2_score':float(sam_score),'sam2_mask_pixels':int(sam_mask.sum()),
         'detector_box':None if detection is None else detection[0].tolist(),
         'detector_score':None if detection is None else detection[1],
         'register_ms':register_ms,'track_ms':track_ms,'registration_validation':validation,
         'registered_frames':1,'tracked_frames':1}
(output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'output':str(output),**summary},indent=2),flush=True)
