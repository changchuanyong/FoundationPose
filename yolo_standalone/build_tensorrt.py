"""Build a fixed-shape TensorRT engine on the target Spark, preserving FP32 I/O."""
from pathlib import Path
import argparse,json,time,hashlib
import tensorrt as trt
p=argparse.ArgumentParser();p.add_argument('--onnx',type=Path,default=Path(__file__).parent/'models/best_fp32.onnx');p.add_argument('--precision',choices=['fp16','fp32'],default='fp16');a=p.parse_args()
logger=trt.Logger(trt.Logger.INFO);builder=trt.Builder(logger)
network=builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH));parser=trt.OnnxParser(network,logger)
if not parser.parse(a.onnx.read_bytes()):raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
assert network.num_inputs==1 and tuple(network.get_input(0).shape)==(1,3,640,640)
config=builder.create_builder_config();config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1 << 30)
config.max_aux_streams=0
if a.precision=='fp16':config.set_flag(trt.BuilderFlag.FP16)
# Disable TF32 in FP32 mode so parity has a well-defined reference.
if a.precision=='fp32':config.clear_flag(trt.BuilderFlag.TF32)
started=time.perf_counter();serialized=builder.build_serialized_network(network,config)
if serialized is None:raise RuntimeError('Engine build failed')
output=a.onnx.with_name('best_'+a.precision+'.engine');output.write_bytes(bytes(serialized))
meta={'source_onnx':str(a.onnx),'onnx_sha256':hashlib.sha256(a.onnx.read_bytes()).hexdigest(),'engine_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'tensorrt':trt.__version__,'precision_policy':a.precision,'io_precision':'FP32','input':[1,3,640,640],'output':[1,12,8400],'build_seconds':time.perf_counter()-started,'target':'NVIDIA GB10 Spark aarch64; rebuild for different GPU or TensorRT version'}
output.with_suffix('.json').write_text(json.dumps(meta,indent=2));print(json.dumps({'engine':str(output),**meta},indent=2))
