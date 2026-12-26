#!/usr/bin/env python3
"""
G3 实操：PyTorch -> ONNX 模型导出、双校验与推理延迟对比（Mean / P95 / FPS）

产物位置：导出的 .onnx 文件存放在 D:\isaac\work\（不进 git 仓库）
运行方式（PowerShell）：
  . D:\work\embodied-intelligence\scripts\activate.ps1
  python D:\work\embodied-intelligence\code\g3_onnx_benchmark.py
"""

import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision.models as models


def bench(fn, warmup=20, runs=100, sync_cuda=False):
    """预热 warmup 次后连续计时 runs 次，返回 (mean_ms, p95_ms, fps)。"""
    for _ in range(warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms
    return mean_ms, p95_ms, fps


def main():
    out_dir = r"D:\isaac\work"
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "g3_resnet18.onnx")

    # 1. 构建标准视觉骨干（ResNet18，离线随机权重，测结构与推理耗时）
    torch.manual_seed(0)
    model_cpu = models.resnet18(weights=None).eval()
    dummy_cpu = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    dummy_np = dummy_cpu.numpy()

    # 2. 导出 ONNX（彻底脱离 PyTorch）
    print(f"[1/3] 导出 ONNX -> {onnx_path}")
    torch.onnx.export(
        model_cpu,
        dummy_cpu,
        onnx_path,
        input_names=["image"],
        output_names=["logits"],
        opset_version=18,
    )
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"      导出成功，模型体积: {size_mb:.2f} MB")

    # 3. 双校验：结构校验 + 数值对齐校验
    print("[2/3] 执行双校验（结构 + 数值一致性）...")
    onnx.checker.check_model(onnx_path)
    ort_cpu_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        y_pt = model_cpu(dummy_cpu).numpy()
    y_ort = ort_cpu_sess.run(None, {"image": dummy_np})[0]
    max_abs_diff = float(np.max(np.abs(y_pt - y_ort)))
    status = "PASS (< 1e-4)" if max_abs_diff < 1e-4 else "CHECK (>= 1e-4)"
    print(f"      结构校验: OK | PyTorch vs ONNX 最大绝对误差: {max_abs_diff:.2e} -> {status}")

    # 4. 推理耗时实测（预热 20 轮 + 计时 100 轮）
    print(f"[3/3] 开始测速（20 轮预热 + 100 轮计时）| ORT 可用后端: {ort.get_available_providers()}")
    results = []

    with torch.no_grad():
        m_pt_cpu = bench(lambda: model_cpu(dummy_cpu), sync_cuda=False)
        results.append(("PyTorch CPU (FP32)", *m_pt_cpu))

    m_ort_cpu = bench(lambda: ort_cpu_sess.run(None, {"image": dummy_np}), sync_cuda=False)
    results.append(("ONNX Runtime CPU (FP32)", *m_ort_cpu))

    if torch.cuda.is_available():
        model_gpu_fp32 = model_cpu.cuda().eval()
        dummy_gpu_fp32 = dummy_cpu.cuda()
        with torch.no_grad():
            m_pt_gpu32 = bench(lambda: model_gpu_fp32(dummy_gpu_fp32), sync_cuda=True)
            results.append(("PyTorch GPU (FP32)", *m_pt_gpu32))

        model_gpu_fp16 = models.resnet18(weights=None).cuda().half().eval()
        dummy_gpu_fp16 = dummy_cpu.cuda().half()
        with torch.no_grad():
            m_pt_gpu16 = bench(lambda: model_gpu_fp16(dummy_gpu_fp16), sync_cuda=True)
            results.append(("PyTorch GPU (FP16)", *m_pt_gpu16))

    if "CUDAExecutionProvider" in ort.get_available_providers():
        ort_gpu_sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider"])
        m_ort_gpu = bench(lambda: ort_gpu_sess.run(None, {"image": dummy_np}), sync_cuda=True)
        results.append(("ONNX Runtime GPU (FP32)", *m_ort_gpu))

    # 5. 打印对照表
    base_ms = results[0][1]
    print("\n| 推理后端 | Mean (ms) | P95 (ms) | FPS | 相对 PyTorch CPU 加速 |")
    print("|---|---:|---:|---:|---:|")
    for name, mean_ms, p95_ms, fps in results:
        print(f"| {name} | {mean_ms:.2f} | {p95_ms:.2f} | {fps:.1f} | {base_ms / mean_ms:.2f}x |")


if __name__ == "__main__":
    main()
