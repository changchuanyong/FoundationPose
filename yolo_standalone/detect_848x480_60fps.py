#!/usr/bin/env python3
"""Linux YOLO11 RGB-D detector with RGB-aligned depth and optical-frame centres."""
import argparse
import ast
import json
import csv
from pathlib import Path
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import onnxruntime as ort
from depth_coordinates import add_center_coordinates

ROOT = Path(__file__).resolve().parent


class Detector:
    def __init__(self, model, threads=4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        if Path(model).suffix == '.engine':
            from tensorrt_backend import TensorRTSession
            self.session = TensorRTSession(model)
            self.provider = 'TensorRT-CUDA'
        else:
            self.session = ort.InferenceSession(str(model), sess_options=options,
                                               providers=['CPUExecutionProvider'])
            self.provider = 'CPUExecutionProvider'
        print('Inference backend:', self.provider, '| model:', model, flush=True)
        self.input = self.session.get_inputs()[0]
        if self.input.shape != [1, 3, 640, 640] or self.input.type != 'tensor(float)':
            raise ValueError('Expected FP32 model input [1,3,640,640]')
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        self.names = [names[i] for i in range(len(names))] if isinstance(names, dict) else names

    def predict(self, frame, conf=0.6, iou=0.45):
        h, w = frame.shape[:2]
        scale = min(640/w, 640/h)
        nw, nh = round(w*scale), round(h*scale)
        dw, dh = (640-nw)/2, (640-nh)/2
        image = cv2.copyMakeBorder(cv2.resize(frame, (nw, nh)), round(dh-.1), round(dh+.1),
                                   round(dw-.1), round(dw+.1), cv2.BORDER_CONSTANT, value=(114,114,114))
        tensor = np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1)[None], dtype=np.float32)/255
        started = time.perf_counter()
        raw = self.session.run(None, {self.input.name: tensor})[0]
        ms = (time.perf_counter()-started)*1000
        if raw.shape != (1,4+len(self.names),8400):
            raise ValueError(f'Unexpected model output shape {raw.shape}')
        pred = raw[0].T
        cls = pred[:,4:].argmax(1)
        scores = pred[np.arange(len(pred)),4+cls]
        valid = np.isfinite(pred).all(1) & (scores > conf)
        pred, cls, scores = pred[valid], cls[valid], scores[valid]
        # Bound work for noisy frames; YOLO11's scores already include sigmoid.
        order = np.argsort(-scores, kind='stable')[:30000]
        pred, cls, scores = pred[order], cls[order], scores[order]
        boxes = np.c_[pred[:,:2]-pred[:,2:4]/2, pred[:,:2]+pred[:,2:4]/2]
        keep = []
        for c in np.unique(cls):
            ids = np.flatnonzero(cls==c)
            while len(ids):
                i = ids[0]; keep.append(int(i)); rest = ids[1:]
                if not len(rest): break
                lo = np.maximum(boxes[i,:2],boxes[rest,:2])
                hi = np.minimum(boxes[i,2:],boxes[rest,2:])
                inter = np.maximum(hi-lo,0).prod(1)
                area = np.maximum(boxes[rest,2:]-boxes[rest,:2],0).prod(1)
                one = np.maximum(boxes[i,2:]-boxes[i,:2],0).prod()
                ids = rest[inter/np.maximum(area+one-inter,1e-9) <= iou]
        detections = []
        for i in sorted(keep,key=lambda x:-float(scores[x]))[:300]:
            b = (boxes[i]-[dw,dh,dw,dh])/scale
            b[[0,2]] = np.clip(b[[0,2]],0,w); b[[1,3]] = np.clip(b[[1,3]],0,h)
            if b[2]<=b[0] or b[3]<=b[1]: continue
            detections.append({'class_id':int(cls[i]), 'class_name':self.names[int(cls[i])],
                               'confidence':float(scores[i]),'xyxy':b.tolist()})
        return detections, ms


def list_devices():
    import pyorbbecsdk as ob
    context = ob.Context(); devices = context.query_devices(); result = []
    for i in range(devices.get_count()):
        device = devices.get_device_by_index(i); info = device.get_device_info()
        result.append((device, {'name':info.get_name(),'serial':info.get_serial_number()}))
    return ob, context, result


def camera_frames(serial, color_only=False, max_sync_skew_ms=50):
    ob, context, devices = list_devices()
    candidates = [(dev,info) for dev,info in devices
                  if info['name'].lower().replace(' ','').endswith('335l')
                  and (not serial or serial==info['serial'])]
    if len(candidates)!=1:
        raise RuntimeError('Cannot uniquely select head 335L. Run --list-cameras, then --serial SERIAL. '
                           +json.dumps([info for _,info in devices]))
    device, info = candidates[0]; print('Selected camera:',info,flush=True)
    pipeline = ob.Pipeline(device); config = ob.Config()
    profiles = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
    profile = None
    for fmt in (ob.OBFormat.MJPG,ob.OBFormat.RGB,ob.OBFormat.YUYV):
        try:
            profile = profiles.get_video_stream_profile(848,480,fmt,60); break
        except Exception: pass
    if profile is None: raise RuntimeError('335L does not provide a supported 848x480@60 RGB format; refusing silent profile fallback')
    print('RGB profile:',profile,flush=True); config.enable_stream(profile)
    align = None
    if not color_only:
        depth_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        try:
            depth_profile = depth_profiles.get_video_stream_profile(848,480,ob.OBFormat.Y16,60)
        except Exception:
            raise RuntimeError('335L does not provide 848x480 Y16 depth at 60 FPS; restore the 30 FPS profile')
        config.enable_stream(depth_profile)
        config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        pipeline.enable_frame_sync()
        align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        align.set_match_target_resolution(True)
        print('Depth profile:',depth_profile,'; software Depth->Color alignment; frame sync enabled',flush=True)
    started = False
    calibration = None
    try:
        pipeline.start(config); started = True; missed = 0
        while True:
            frames = pipeline.wait_for_frames(1000)
            f = frames.get_color_frame() if frames else None
            depth_frame = frames.get_depth_frame() if frames and not color_only else None
            if f is None or (not color_only and depth_frame is None):
                missed += 1
                if missed >= 10: raise RuntimeError('No complete RGB-D frames for 10 seconds; check USB, permissions and camera ownership. --color-only is available for RGB diagnostics.')
                continue
            def timestamp_ms(frame):
                return float(frame.get_timestamp_us())/1000 if hasattr(frame,'get_timestamp_us') else float(frame.get_timestamp())
            color_time=timestamp_ms(f)
            depth_time=timestamp_ms(depth_frame) if depth_frame is not None else None
            if depth_time is not None and abs(color_time-depth_time)>max_sync_skew_ms:
                missed+=1
                if missed>=10: raise RuntimeError('Repeated RGB/depth timestamp mismatch; reliable 3D output disabled. Check frame synchronization.')
                continue
            if align is not None:
                processed=align.process(frames)
                if processed is None:
                    missed+=1
                    if missed>=10:raise RuntimeError('Repeated Depth->Color alignment failures')
                    continue
                frames=processed.as_frame_set()
                f=frames.get_color_frame();depth_frame=frames.get_depth_frame()
                if f is None or depth_frame is None:
                    missed+=1
                    if missed>=10:raise RuntimeError('Aligned frames do not contain both RGB and depth')
                    continue
            missed = 0; w,h = f.get_width(),f.get_height()
            data = np.frombuffer(f.get_data(),dtype=np.uint8); fmt = f.get_format()
            if fmt==ob.OBFormat.MJPG: image = cv2.imdecode(data,cv2.IMREAD_COLOR)
            elif fmt==ob.OBFormat.RGB: image = cv2.cvtColor(data.reshape(h,w,3),cv2.COLOR_RGB2BGR)
            elif fmt==ob.OBFormat.BGR: image = data.reshape(h,w,3).copy()
            elif fmt==ob.OBFormat.YUYV: image = cv2.cvtColor(data.reshape(h,w,2),cv2.COLOR_YUV2BGR_YUY2)
            else: raise RuntimeError(f'Unsupported color format: {fmt}; select MJPG/RGB/YUYV profile')
            if image is None: raise RuntimeError('Invalid camera color frame')
            depth_mm=None
            if depth_frame is not None:
                if (depth_frame.get_height(),depth_frame.get_width())!=(h,w):
                    raise RuntimeError('Aligned depth does not match RGB dimensions; refusing resized-depth XYZ')
                if depth_frame.get_format()!=ob.OBFormat.Y16:
                    raise RuntimeError('Expected Y16 aligned depth')
                scale=float(depth_frame.get_depth_scale())
                if not np.isfinite(scale) or scale<=0:raise RuntimeError('Invalid camera depth unit scale')
                depth_mm=np.frombuffer(depth_frame.get_data(),dtype=np.uint16).reshape(h,w).astype(np.float32)*scale
                if calibration is None:
                    color_profile=f.get_stream_profile().as_video_stream_profile()
                    intr=color_profile.get_intrinsic();dist=color_profile.get_distortion()
                    calibration={'width':int(intr.width),'height':int(intr.height),
                                 'fx':float(intr.fx),'fy':float(intr.fy),'cx':float(intr.cx),'cy':float(intr.cy),
                                 'distortion_model':str(dist.model),
                                 'distortion':[float(getattr(dist,k)) for k in ('k1','k2','p1','p2','k3','k4','k5','k6')],
                                 'depth_units':'mm','coordinate_frame':'color_camera_optical',
                                 'camera_name':info['name'],'camera_serial':info['serial'],
                                 'alignment':'SDK software Depth->Color','configured_fps':60}
                    if (calibration['width'],calibration['height'])!=(w,h):
                        raise RuntimeError('RGB intrinsics dimensions do not match color frames')
                    print('RGB calibration:',json.dumps(calibration),flush=True)
            yield {'image':image,'depth_mm':depth_mm,'calibration':calibration,
                   'color_timestamp_ms':color_time,'depth_timestamp_ms':depth_time,
                   'camera_serial':info['serial'],'camera_config':{'width':848,'height':480,'fps':60}}
    finally:
        if started: pipeline.stop()


class Preview:
    def __init__(self, bind, port):
        self.jpeg = None; self.result = {}; self.lock = threading.Lock(); self.stopped = threading.Event()
        state = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                try:
                    if self.path=='/':
                        body = b'<meta charset="utf-8"><title>YOLO11 335L RGB-D</title><style>body{background:#111;color:#eee;font:18px sans-serif}img{max-width:98vw}pre{white-space:pre-wrap}</style><h2>YOLO11 - Orbbec 335L RGB-D</h2><p>UV: pixels. XYZ: mm, RGB camera frame (+X right, +Y down, +Z forward). Invalid depth -> null XYZ.</p><img src="/stream.mjpg"><pre id="coords"></pre><script>setInterval(async()=>{try{let r=await(await fetch("/detections.json")).json();document.getElementById("coords").textContent=JSON.stringify(r.detections,null,2)}catch(e){}},500)</script><p><a href="/detections.json">Detection JSON</a></p>'
                        self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(body)
                    elif self.path=='/detections.json':
                        with state.lock: body=json.dumps(state.result).encode()
                        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
                    elif self.path=='/stream.mjpg':
                        self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame');self.end_headers()
                        while not state.stopped.wait(.05):
                            with state.lock: jpeg=state.jpeg
                            if jpeg: self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                    else: self.send_error(404)
                except (BrokenPipeError,ConnectionResetError): pass
        self.server = ThreadingHTTPServer((bind,port),Handler);self.server.daemon_threads=True
        self.thread = threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def publish(self,jpeg,result):
        with self.lock: self.jpeg,self.result=jpeg,result
    def close(self):
        self.stopped.set();self.server.shutdown();self.server.server_close();self.thread.join(3)


def center_panel(image,detections):
    """Use a side panel so XYZ labels do not overlap densely packed pipe boxes."""
    shown=detections[:20];h,w=image.shape[:2];panel_width=640
    canvas=np.full((max(h,90+len(shown)*72),w+panel_width,3),24,np.uint8)
    canvas[:h,:w]=image
    def text(s,y,color=(235,235,235),scale=.5):
        cv2.putText(canvas,s,(w+12,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    text('CENTERS | color camera optical frame',25,scale=.6)
    text('UV: pixels | XYZ: mm (+X right, +Y down, +Z forward)',47,scale=.46)
    for i,d in enumerate(shown):
        y=76+i*72;u,v=d['center_uv_px'];xyz=d['xyz_camera_mm']
        text(f"#{d['detection_index']} {d['class_name']} ({d['confidence']:.2f})",y,(0,210,255),.55)
        text(f'UV = ({u:.1f}, {v:.1f}) px',y+20)
        if xyz:
            text(f'XYZ = ({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) mm',y+40,(90,245,130),.52)
        else:
            text('DEPTH INVALID: '+d['depth_status'],y+40,(100,150,255),.46)
    if len(detections)>20:text('More detections available in JSON / CSV',canvas.shape[0]-10)
    return canvas


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=(ROOT/'models/best_fp16.engine' if (ROOT/'models/best_fp16.engine').exists() else ROOT/'models/best_fp32.onnx'))
    p.add_argument('--list-cameras',action='store_true');p.add_argument('--serial',default='CP2C5630002S')
    p.add_argument('--image',type=Path,help='offline image check; does not open camera')
    p.add_argument('--color-only',action='store_true',help='disable depth only for RGB diagnostics; XYZ will be null')
    p.add_argument('--depth-npy',type=Path,help='offline RGB-aligned HxW depth array in millimetres; requires --image and --intrinsics')
    p.add_argument('--intrinsics',type=Path,help='RGB calibration JSON for offline RGB-D image')
    p.add_argument('--depth-radius',type=int,default=5,help='center sampling window radius in pixels')
    p.add_argument('--min-depth-mm',type=float,default=100)
    p.add_argument('--max-depth-mm',type=float,default=6000)
    p.add_argument('--min-depth-samples',type=int,default=9)
    p.add_argument('--min-depth-valid-ratio',type=float,default=.3)
    p.add_argument('--max-depth-spread-mm',type=float,default=80)
    p.add_argument('--max-sync-skew-ms',type=float,default=50)
    p.add_argument('--print-every',type=int,default=10,help='print every detection center every N processed frames; first frame always prints')
    p.add_argument('--save-depth-every',type=int,default=0,help='save aligned depth .npy every N frames; 0 disables')
    p.add_argument('--conf',type=float,default=.6);p.add_argument('--iou',type=float,default=.45)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--port',type=int,default=8080)
    p.add_argument('--bind',default='0.0.0.0');p.add_argument('--no-web',action='store_true')
    p.add_argument('--max-frames',type=int,default=0);p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--output',type=Path,default=ROOT/'outputs');a=p.parse_args()
    if not(0<a.conf<1 and 0<a.iou<1 and a.threads>0 and a.max_frames>=0 and a.save_every>=0): p.error('invalid parameter range')
    if not(a.depth_radius>=0 and a.min_depth_mm>0 and a.max_depth_mm>a.min_depth_mm
           and a.min_depth_samples>0 and 0<a.min_depth_valid_ratio<=1 and a.max_depth_spread_mm>0
           and a.max_sync_skew_ms>=0 and a.print_every>0 and a.save_depth_every>=0):p.error('invalid depth or print parameter')
    if bool(a.depth_npy)!=bool(a.intrinsics) or(a.depth_npy and not a.image):p.error('--depth-npy and --intrinsics must be used together with --image')
    if a.color_only and a.depth_npy:p.error('--color-only cannot be combined with offline depth')
    if a.list_cameras:
        ob,ctx,devices=list_devices();print(json.dumps([info for _,info in devices],indent=2));return
    model=Detector(a.model,a.threads)
    out=a.output/(time.strftime('%Y%m%d_%H%M%S')+f'_{time.time_ns()%1000000000:09d}');out.mkdir(parents=True,exist_ok=False)
    stop=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,lambda *_:stop.set())
    preview=None;frames=None;count=0;times=[];start=time.perf_counter()
    try:
        if not a.no_web:
            preview=Preview(a.bind,a.port);print(f'Browser: http://{a.bind}:{a.port}',flush=True)
        if a.image:
            image=cv2.imread(str(a.image))
            if image is None: raise RuntimeError(f'Cannot read {a.image}')
            depth=np.load(a.depth_npy,allow_pickle=False) if a.depth_npy else None
            calibration=json.loads(a.intrinsics.read_text()) if a.intrinsics else None
            if depth is not None and depth.shape!=image.shape[:2]:raise RuntimeError('Offline depth must already be aligned to RGB; shape mismatch')
            frames=iter([{'image':image,'depth_mm':depth,'calibration':calibration}])
        else: frames=camera_frames(a.serial,a.color_only,a.max_sync_skew_ms)
        with (out/'detections.jsonl').open('w',encoding='utf-8') as log,(out/'centers.csv').open('w',newline='',encoding='utf-8-sig') as cf:
            writer=csv.writer(cf)
            writer.writerow(['frame','time_unix','detection_index','class_id','class_name','confidence',
                             'u_px','v_px','x_mm','y_mm','z_mm','depth_status','valid_samples','valid_ratio',
                             'depth_spread_p90_p10_mm','camera_serial','color_timestamp_ms','depth_timestamp_ms'])
            saved_calibration=False
            for packet in frames:
                if stop.is_set(): break
                image=packet['image'];depth=packet.get('depth_mm');calibration=packet.get('calibration')
                if calibration is not None and not saved_calibration:
                    (out/'camera_parameters.json').write_text(json.dumps(calibration,indent=2));saved_calibration=True
                detections,ms=model.predict(image,a.conf,a.iou);times.append(ms);count+=1
                for i,d in enumerate(detections,1):
                    add_center_coordinates(d,image.shape,depth,calibration,a.depth_radius,a.min_depth_mm,
                                           a.max_depth_mm,a.min_depth_samples,a.min_depth_valid_ratio,a.max_depth_spread_mm)
                    d['detection_index']=i
                result={'frame':count,'time_unix':time.time(),'image_width':image.shape[1],'image_height':image.shape[0],
                        'inference_ms':ms,'detections':detections,'coordinate_frame':'color_camera_optical',
                        'xyz_units':'mm','pixel_units':'px','depth_aligned_to_color':depth is not None,
                        'camera_serial':packet.get('camera_serial'),'color_timestamp_ms':packet.get('color_timestamp_ms'),
                        'depth_timestamp_ms':packet.get('depth_timestamp_ms'),'provider':model.provider,'camera_config':packet.get('camera_config')}
                annotated=image.copy()
                for d in detections:
                    x1,y1,x2,y2=np.rint(d['xyxy']).astype(int);c=(0,210,255)
                    cv2.rectangle(annotated,(x1,y1),(x2,y2),c,2)
                    cv2.putText(annotated,f"{d['class_name']} {d['confidence']:.2f}",(max(0,x1),max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,c,1,cv2.LINE_AA)
                    u,v=d['center_uv_px'];point=(int(round(u)),int(round(v)))
                    cv2.drawMarker(annotated,point,(0,0,255),cv2.MARKER_CROSS,16,2)
                    xyz=d['xyz_camera_mm']
                    marker_text=f"#{d['detection_index']}"
                    marker_pos=(max(0,min(point[0]+9,annotated.shape[1]-50)),max(16,min(point[1]+16,annotated.shape[0]-6)))
                    cv2.putText(annotated,marker_text,marker_pos,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),3,cv2.LINE_AA)
                    cv2.putText(annotated,marker_text,marker_pos,cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                    writer.writerow([count,result['time_unix'],d['detection_index'],d['class_id'],d['class_name'],d['confidence'],
                                     u,v,*(xyz if xyz else ['','','']),d['depth_status'],d['depth_valid_samples'],d['depth_valid_ratio'],
                                     d['depth_spread_p90_p10_mm'],packet.get('camera_serial'),packet.get('color_timestamp_ms'),packet.get('depth_timestamp_ms')])
                fps=count/max(time.perf_counter()-start,1e-9)
                cv2.putText(annotated,f'{model.provider} | {fps:.1f} FPS | infer {ms:.1f} ms | {len(detections)} objects',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
                annotated=center_panel(annotated,detections)
                ok,jpeg=cv2.imencode('.jpg',annotated)
                if not ok: raise RuntimeError('JPEG encoding failed')
                data=jpeg.tobytes();tmp=out/'latest.tmp';tmp.write_bytes(data);tmp.replace(out/'latest.jpg')
                if a.image or(a.save_every and count%a.save_every==0): (out/f'{count:06d}.jpg').write_bytes(data)
                if depth is not None and a.save_depth_every and count%a.save_depth_every==0:
                    np.save(out/f'{count:06d}_aligned_depth_mm.npy',depth,allow_pickle=False)
                    cv2.imwrite(str(out/f'{count:06d}_rgb.jpg'),image)
                log.write(json.dumps(result,allow_nan=False)+'\n');log.flush();cf.flush()
                if preview: preview.publish(data,result)
                if count==1 or count%30==0: print(f'frame={count} objects={len(detections)} inference={ms:.1f}ms FPS={fps:.1f}',flush=True)
                if count==1 or count%a.print_every==0:
                    for d in detections:
                        print(f"  #{d['detection_index']} {d['class_name']} UV={d['center_uv_px']} XYZ_mm={d['xyz_camera_mm']} status={d['depth_status']}",flush=True)
                if a.max_frames and count>=a.max_frames:break
        if not count: raise RuntimeError('No frames processed')
    finally:
        if hasattr(frames,'close'):frames.close()
        if preview:preview.close()
        summary={'frames':count,'mean_inference_ms':float(np.mean(times)) if times else None,
                 'elapsed_seconds':time.perf_counter()-start,'provider':model.provider,
                 'coordinate_frame':'color_camera_optical','xyz_units':'mm','depth_enabled':not a.color_only and not(a.image and not a.depth_npy),
                 'depth_sampling':{'radius_px':a.depth_radius,'min_mm':a.min_depth_mm,'max_mm':a.max_depth_mm,
                                   'min_samples':a.min_depth_samples,'min_valid_ratio':a.min_depth_valid_ratio,'max_spread_mm':a.max_depth_spread_mm}}
        (out/'summary.json').write_text(json.dumps(summary,indent=2));print('Output:',out,flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        import sys
        print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
