"""Time the shipped projection against PyTorch under the same HIP Graph replay."""

from statistics import median

import torch
import torch.nn.functional as F

from rocm_small_gemm import project


def microseconds(operation, repeats=40):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            operation()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            result = operation()
    graph.replay()
    samples = []
    for _ in range(10):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return median(samples), result.clone()


@torch.inference_mode()
def main():
    torch.manual_seed(5)
    gpu = torch.cuda.get_device_properties(0)
    print(torch.__version__, torch.version.hip, gpu.name, gpu.gcnArchName)
    print("rows,out,in,torch_us,triton_us,speedup,relative_l2")
    for width, inner in [(6144, 1024), (1024, 3072), (12288, 2048), (2048, 6144), (2048, 2048)]:
        weight = torch.randn(width, inner, device="cuda", dtype=torch.bfloat16)
        for rows in (1, 4, 16, 32):
            x = torch.randn(rows, inner, device="cuda", dtype=torch.bfloat16)
            base, ref = microseconds(lambda: F.linear(x, weight))
            fast, out = microseconds(lambda: project(x, weight))
            error = (out.float() - ref.float()).norm() / ref.float().norm()
            print(f"{rows},{width},{inner},{base:.2f},{fast:.2f},{base / fast:.2f},{error.item():.6g}")
            if not error < 0.012:
                raise RuntimeError("Projection outside tolerance")


if __name__ == "__main__":
    main()
