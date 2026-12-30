import { workerData } from 'node:worker_threads';
const { wasmBytes, mem, ctrl, tid } = workerData;
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env: { memory: mem } });
inst.exports.whistle_worker_loop(ctrl, tid);
