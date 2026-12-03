from pathlib import Path
import argparse,json,time,ast
import cv2,numpy as np,onnxruntime as ort
from tensorrt_backend import TensorRTSession
p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,default=Path('models/best_fp16.engine'));a=p.parse_args()
options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
cpu=ort.InferenceSession('models/best_fp32.onnx',sess_options=options,providers=['CPUExecutionProvider']);gpu=TensorRTSession(a.engine)
images=[Path('examples/sample.jpg')]+sorted(Path('outputs').glob('**/*_rgb.jpg'))[-5:]+sorted(Path('validation_images').glob('*.jpg'))[-5:]
assert images
reports=[]
for path in images:
 im=cv2.imread(str(path));h,w=im.shape[:2];scale=min(640/w,640/h);nw,nh=round(w*scale),round(h*scale);dw,dh=(640-nw)/2,(640-nh)/2
 image=cv2.copyMakeBorder(cv2.resize(im,(nw,nh)),round(dh-.1),round(dh+.1),round(dw-.1),round(dw+.1),cv2.BORDER_CONSTANT,value=(114,114,114))
 data=np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
 ref=cpu.run(None,{'images':data})[0];actual=gpu.run(None,{'images':data})[0];assert np.isfinite(actual).all()
 err=np.abs(ref-actual);mask=np.maximum(ref[:,4:].max(axis=1),actual[:,4:].max(axis=1))>.6
 report={'image':str(path),'score_max_abs_error':float(err[:,4:].max()),'high_conf_candidates':int(mask.sum()),'high_conf_box_max_abs_error_pixels':float(np.abs(ref[:,:4]-actual[:,:4]).transpose(0,2,1)[mask].max()) if mask.any() else None,'high_conf_class_mismatches':int(((ref[:,4:].argmax(axis=1)!=actual[:,4:].argmax(axis=1))&mask).sum())}
 assert report['score_max_abs_error']<.03,report
 assert not report['high_conf_class_mismatches'],report
 if mask.any():assert report['high_conf_box_max_abs_error_pixels']<3,report
 reports.append(report)
# Pure execution baseline uses the same input buffer, warmup excluded; CPU+GPU copies included for TRT.
bench={}
for name,session in [('ONNX_CPU',cpu),('TensorRT_GPU',gpu)]:
 for _ in range(15):session.run(None,{'images':data})
 times=[]
 for _ in range(100):
  t=time.perf_counter();session.run(None,{'images':data});times.append((time.perf_counter()-t)*1000)
 bench[name]={'mean_ms':float(np.mean(times)),'p50_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),'iterations':100}
r={'engine':str(a.engine),'parity_tests':reports,'execution_benchmark':bench,'speedup':bench['ONNX_CPU']['mean_ms']/bench['TensorRT_GPU']['mean_ms'],'note':'Same image input, warmed pure execution benchmark; not end-to-end camera FPS. FP16 may change scores near 0.6.'}
Path('tensorrt_validation.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));print(json.dumps(r,ensure_ascii=False,indent=2));gpu.close()
