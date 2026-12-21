"""Install only the frozen Group.evaluate unpack symbol."""
from contextlib import contextmanager
import ctypes as c
from pathlib import Path
from unittest.mock import patch

import torch

from mosaic22.model.runtime import bound


BITS = (2, 3, 4, 5, 6)


def byte_equal(reference, observed):
    return (reference.shape == observed.shape and reference.stride() == observed.stride()
            and reference.dtype == observed.dtype
            and torch.equal(reference.view(torch.uint8), observed.view(torch.uint8)))


def frozen_modules(lock):
    from mosaic19.controls import packed, packed_dp
    for module in (packed, packed_dp):
        path = Path(module.__file__).resolve()
        bound(path, lock["source_binding"][path.name])
    if packed.unpack is not packed_dp.unpack:
        raise ValueError("Expert unpack already replaced")
    return packed, packed_dp


@contextmanager
def install(kernel, lock):
    packed, _ = frozen_modules(lock)
    with patch.object(packed, "unpack", kernel):
        yield


def make_kernel(source_sha):
    # Reuse the audited Windows CUDA context, driver and NVRTC loading.
    from mosaic22.profile.nvrtc_qmv import FusedMatvec

    class ExactUnpack(FusedMatvec):
        def _compile(self):
            path = bound(Path(__file__).with_name("exact_unpack.cu"), source_sha)
            source = path.read_bytes()
            major, minor = torch.cuda.get_device_capability()
            opts = (c.c_char_p * 3)(b"--std=c++14", f"--gpu-architecture=compute_{major}{minor}".encode(),
                                    b"--ftz=false")
            program = c.c_void_p()
            self._checked(self.rtc, "nvrtcCreateProgram", c.byref(program),
                          c.c_char_p(source), c.c_char_p(path.name.encode()), c.c_int(0), None, None)
            try:
                status = self.rtc.nvrtcCompileProgram(program, c.c_int(len(opts)), opts)
                if status:
                    size = c.c_size_t()
                    self._checked(self.rtc, "nvrtcGetProgramLogSize", program, c.byref(size))
                    transcript = c.create_string_buffer(size.value)
                    self._checked(self.rtc, "nvrtcGetProgramLog", program, transcript)
                    raise RuntimeError(f"Exact unpack NVRTC {status}: {transcript.value[:2000].decode(errors='replace')}")
                size = c.c_size_t()
                self._checked(self.rtc, "nvrtcGetPTXSize", program, c.byref(size))
                module = c.create_string_buffer(size.value)
                self._checked(self.rtc, "nvrtcGetPTX", program, module)
                self._checked(self.driver, "cuModuleLoadData", c.byref(self.module), module)
                self._checked(self.driver, "cuModuleGetFunction", c.byref(self.kernel), self.module,
                              c.c_char_p(b"exact_unpack"))
            finally:
                self._checked(self.rtc, "nvrtcDestroyProgram", c.byref(program))

        def __call__(self, data, scales, bits):
            if (bits not in BITS or data.shape[-1] != 16 * bits or scales.shape != (*data.shape[:-1], 1)
                    or not data.is_cuda or data.device != scales.device or data.dtype != torch.uint8
                    or scales.dtype != torch.bfloat16 or not data.is_contiguous() or not scales.is_contiguous()):
                raise ValueError("Unsupported frozen unpack input geometry")
            output = torch.empty((*data.shape[:-2], data.shape[-2] * 128), device=data.device, dtype=torch.bfloat16)
            groups = scales.numel()
            if not groups:
                return output
            stride = 1 if bits % 2 else 4 if bits == 4 else 2
            arguments = [c.c_void_p(t.data_ptr()) for t in (data, scales, output)]
            arguments += [c.c_int(v) for v in (groups, bits, stride)]
            params = (c.c_void_p * len(arguments))(*(c.cast(c.byref(value), c.c_void_p) for value in arguments))
            self._checked(self.driver, "cuLaunchKernel", self.kernel, c.c_uint(groups), c.c_uint(1), c.c_uint(1),
                          c.c_uint(128), c.c_uint(1), c.c_uint(1), c.c_uint(0),
                          c.c_void_p(torch.cuda.current_stream(data.device).cuda_stream), params, None)
            return output

    return ExactUnpack()


def encode_codes(codes, bits):
    stride = 1 if bits % 2 else 4 if bits == 4 else 2
    plane_bytes = 16 * stride
    groups = []
    for row in codes:
        data = bytearray(16 * bits)
        for column, code in enumerate(row):
            for plane in range(0, bits, stride):
                byte = plane // stride * plane_bytes + column % plane_bytes
                data[byte] |= ((int(code) >> plane) & ((1 << stride) - 1)) << ((column // plane_bytes) * stride)
        groups.append(list(data))
    return groups
