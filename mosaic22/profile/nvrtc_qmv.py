"""Tiny Windows NVRTC binding for the bounded packed matvec experiment."""
import ctypes as c
from pathlib import Path
import re

import torch


class FusedMatvec:
    def __init__(self):
        # The CUDA runtime must create the same primary context Torch is using.
        torch.cuda.current_stream()
        lib = Path(torch.__file__).parent / "lib"
        candidates = sorted(p for p in lib.glob("nvrtc64_*.dll")
                            if re.fullmatch(r"nvrtc64_\d+_\d+\.dll", p.name))
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one isolated CUDA NVRTC DLL, found {len(candidates)}")
        self.rtc = c.WinDLL(str(candidates[0]))
        self.driver = c.WinDLL("nvcuda.dll")
        self.module = c.c_void_p()
        self.kernel = c.c_void_p()
        self._compile()

    @staticmethod
    def _checked(api, name, *args):
        result = getattr(api, name)(*args)
        if result:
            raise RuntimeError(f"CUDA {name} failed with status {result}")

    def _compile(self):
        src = Path(__file__).with_name("fused_qmv.cu").read_bytes()
        major, minor = torch.cuda.get_device_capability()
        opt = (c.c_char_p * 2)(b"--std=c++14", f"--gpu-architecture=compute_{major}{minor}".encode())
        program = c.c_void_p()
        self._checked(self.rtc, "nvrtcCreateProgram", c.byref(program),
                      c.c_char_p(src), c.c_char_p(b"fused_qmv.cu"), c.c_int(0), None, None)
        try:
            status = self.rtc.nvrtcCompileProgram(program, c.c_int(len(opt)), opt)
            if status:
                size = c.c_size_t()
                self._checked(self.rtc, "nvrtcGetProgramLogSize", program, c.byref(size))
                log = c.create_string_buffer(size.value)
                self._checked(self.rtc, "nvrtcGetProgramLog", program, log)
                raise RuntimeError(f"NVRTC status {status}: {log.value[:2000].decode(errors='replace')}")
            size = c.c_size_t()
            self._checked(self.rtc, "nvrtcGetPTXSize", program, c.byref(size))
            module = c.create_string_buffer(size.value)
            self._checked(self.rtc, "nvrtcGetPTX", program, module)
            self._checked(self.driver, "cuModuleLoadData", c.byref(self.module), module)
            self._checked(self.driver, "cuModuleGetFunction", c.byref(self.kernel),
                          self.module, c.c_char_p(b"qmv"))
        finally:
            self._checked(self.rtc, "nvrtcDestroyProgram", c.byref(program))

    def close(self):
        if self.module:
            torch.cuda.synchronize()
            self._checked(self.driver, "cuModuleUnload", self.module)
            self.module = c.c_void_p()

    def __call__(self, data, scale, vector, bits, out=None):
        rows, groups, data_width = data.shape
        width = 128 * groups
        if bits not in (2, 3, 4, 5, 6, 8) or data_width != 16 * bits or vector.numel() != width:
            raise ValueError("Unsupported packed matvec shape")
        if scale.shape != (rows, groups, 1):
            raise ValueError("Mismatched packed scales")
        out = torch.empty((rows,), dtype=torch.bfloat16, device=vector.device) if out is None else out
        for tensor, dtype in ((data, torch.uint8), (scale, torch.bfloat16),
                              (vector, torch.bfloat16), (out, torch.bfloat16)):
            if tensor.dtype != dtype or not tensor.is_contiguous() or tensor.device != vector.device:
                raise ValueError("CUDA matvec requires contiguous tensors on the same GPU")
        if out.shape != (rows,) or not vector.is_cuda:
            raise ValueError("Unsupported CUDA output or input")
        stride = {3: 1, 5: 1, 6: 2}.get(bits, bits)
        values = [c.c_void_p(t.data_ptr()) for t in (data, scale, vector, out)]
        values += [c.c_int(v) for v in (width, rows, bits, stride)]
        ptrs = (c.c_void_p * len(values))(
            *(c.cast(c.byref(value), c.c_void_p) for value in values)
        )
        self._checked(self.driver, "cuLaunchKernel", self.kernel,
                      c.c_uint((rows + 3) // 4), c.c_uint(1), c.c_uint(1),
                      c.c_uint(128), c.c_uint(1), c.c_uint(1), c.c_uint(0),
                      c.c_void_p(torch.cuda.current_stream(vector.device).cuda_stream), ptrs, None)
        return out
