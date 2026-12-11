// Measures sustained GPU memory read bandwidth using the SAME methodology
// Splash's calibration constants were built with (documented in
// runtime/metal/DeviceCapabilities.hpp): a plain read of a 256 MiB private
// buffer on a GPU held alone, taking the best of several repetitions.
//
// Usage: swift scripts/bw_probe.swift [--reps 5]
// Output: one JSON line on stdout: {"best_bytes_per_second": ..., "gbps": ..., "reps_gbps": [...]}
//
// Requires: idle GPU (no generation running), plugged into power preferred.

import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else {
    FileHandle.standardError.write("no Metal device\n".data(using: .utf8)!)
    exit(1)
}

var repsArg = 5
if let i = CommandLine.arguments.firstIndex(of: "--reps"), i + 1 < CommandLine.arguments.count {
    repsArg = Int(CommandLine.arguments[i + 1]) ?? 5
}

let shaderSource = """
#include <metal_stdlib>
using namespace metal;

kernel void fill_buf(device uint4 *buf [[buffer(0)]],
                     constant uint &count [[buffer(1)]],
                     uint gid [[thread_position_in_grid]],
                     uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < count; i += grid) {
        buf[i] = uint4(i, i + 1, i + 2, i + 3);
    }
}

kernel void read_bw(const device uint4 *buf [[buffer(0)]],
                    device uint *sink [[buffer(1)]],
                    constant uint &count [[buffer(2)]],
                    uint gid [[thread_position_in_grid]],
                    uint grid [[threads_per_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < count; i += grid) {
        acc ^= buf[i];
    }
    uint v = simd_xor(acc.x ^ acc.y ^ acc.z ^ acc.w);
    if (lane == 0) {
        sink[gid >> 5] = v;
    }
}
"""

let library = try device.makeLibrary(source: shaderSource, options: nil)
let fillFn = library.makeFunction(name: "fill_buf")!
let readFn = library.makeFunction(name: "read_bw")!
let fillPso = try device.makeComputePipelineState(function: fillFn)
let readPso = try device.makeComputePipelineState(function: readFn)

let sizeBytes = 256 * 1024 * 1024  // 256 MiB, matching Splash's probe
var elemCount = UInt32(sizeBytes / MemoryLayout<SIMD4<UInt32>>.stride)
let threadsPerGroup = 256
let numGroups = 512
let totalThreads = threadsPerGroup * numGroups  // 131,072 threads

guard let buffer = device.makeBuffer(length: sizeBytes, options: .storageModePrivate),
      let sink = device.makeBuffer(length: (totalThreads / 32) * MemoryLayout<UInt32>.stride,
                                   options: .storageModePrivate),
      let queue = device.makeCommandQueue() else {
    FileHandle.standardError.write("buffer/queue alloc failed\n".data(using: .utf8)!)
    exit(1)
}

// Fault and populate every page of the 256 MiB private buffer before timing.
if let cb = queue.makeCommandBuffer(),
   let enc = cb.makeComputeCommandEncoder() {
    enc.setComputePipelineState(fillPso)
    enc.setBuffer(buffer, offset: 0, index: 0)
    enc.setBytes(&elemCount, length: MemoryLayout<UInt32>.size, index: 1)
    enc.dispatchThreadgroups(MTLSize(width: numGroups, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
}

let dispatchesPerRep = 8
func oneRep() -> Double {
    guard let cb = queue.makeCommandBuffer(),
          let enc = cb.makeComputeCommandEncoder() else { return 0 }
    enc.setComputePipelineState(readPso)
    enc.setBuffer(buffer, offset: 0, index: 0)
    enc.setBuffer(sink, offset: 0, index: 1)
    enc.setBytes(&elemCount, length: MemoryLayout<UInt32>.size, index: 2)
    let tgSize = MTLSize(width: threadsPerGroup, height: 1, depth: 1)
    let gridSize = MTLSize(width: numGroups, height: 1, depth: 1)
    for _ in 0..<dispatchesPerRep {
        enc.dispatchThreadgroups(gridSize, threadsPerThreadgroup: tgSize)
    }
    enc.endEncoding()
    let wallStart = DispatchTime.now().uptimeNanoseconds
    cb.commit()
    cb.waitUntilCompleted()
    let wallElapsedS = Double(DispatchTime.now().uptimeNanoseconds - wallStart) / 1e9
    let gpuElapsedS = cb.gpuEndTime - cb.gpuStartTime
    let elapsedS = gpuElapsedS > 0 ? gpuElapsedS : wallElapsedS
    return elapsedS > 0 ? Double(sizeBytes) * Double(dispatchesPerRep) / elapsedS : 0
}

_ = oneRep()  // warm-up rep, excluded
var results: [Double] = []
for _ in 0..<repsArg { results.append(oneRep()) }
results.sort(by: >)
let best = results[0]

let repsJson = results.map { String(format: "%.1f", $0 / 1e9) }.joined(separator: ", ")
let gbps = String(format: "%.1f", best / 1e9)
print("{\"best_bytes_per_second\": \(UInt64(best)), \"gbps\": \(gbps), \"reps_gbps\": [\(repsJson)]}")