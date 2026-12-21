"""Measure the complete serialized intervention layer, with all metadata."""
from dataclasses import dataclass
import hashlib
from math import prod
import struct

BLOCK = 32
Q4_BLOCK_BYTES = 18
Q5_BLOCK_BYTES = 22
ALIGNMENT = 64
HEADER = struct.Struct("<8sIIIIQQ")
TENSOR = struct.Struct("<HHIIQQII")
REPAIR = struct.Struct("<16s4IQQ")


@dataclass(frozen=True)
class RepairTensor:
    name: str
    shape: tuple[int, ...]
    itemsize: int

    @property
    def nbytes(self):
        return prod(self.shape) * self.itemsize


def align(count):
    return count + (-count % ALIGNMENT)


def layout(layer, matrices, promotion=0, repair=(), include_repair=False):
    """Return exact bytes for an implicit proportional Q4/Q5 allocation.

    Every arm uses the same repair descriptor schema. Absent repair buffers
    have length zero. All tensor descriptors and final alignment count.
    """
    if any(len(shape) != 2 or shape[1] % BLOCK for _, _, shape in matrices):
        raise ValueError("Invalid weight matrix shape")
    total_blocks = sum(prod(shape) // BLOCK for _, _, shape in matrices)
    if not 0 <= promotion <= total_blocks or not 0 <= layer < 40:
        raise ValueError("Invalid codec allocation")
    descriptors = len(matrices) * TENSOR.size + len(repair) * REPAIR.size
    header_end = HEADER.size + descriptors
    data_start = align(header_end)
    offset = data_start
    first_block = 0
    encoded = []
    indices = set()
    for expert, role, shape in matrices:
        if (expert, role) in indices or role not in (0, 1, 2):
            raise ValueError("Unexpected matrix descriptor")
        indices.add((expert, role))
        blocks = prod(shape) // BLOCK
        promoted = promotion * (first_block + blocks) // total_blocks - promotion * first_block // total_blocks
        pointer = offset
        kind = 1 if promoted else 0
        length = blocks * Q4_BLOCK_BYTES + promoted * (Q5_BLOCK_BYTES - Q4_BLOCK_BYTES)
        offset += length
        encoded.append(TENSOR.pack(expert, role, *shape, pointer, length, kind, promoted))
        first_block += blocks
    repairs = []
    for field in repair:
        if not 1 <= len(field.shape) <= 3 or len(field.name.encode("ascii")) > 16 or field.itemsize not in (1, 2, 4):
            raise ValueError("Unsupported repair descriptor")
        shape = (*field.shape, *([0] * (3 - len(field.shape))))
        length = field.nbytes if include_repair else 0
        repairs.append(REPAIR.pack(field.name.encode("ascii"), *shape, field.itemsize, offset, length))
        offset += length
    total = align(offset)
    raw = HEADER.pack(b"M22-E02\0", 1, layer, len(matrices), len(repair), data_start, total)
    raw += b"".join([*encoded, *repairs]) + bytes(data_start - header_end)
    if len(raw) != data_start:
        raise RuntimeError("Unexpected serialized header length")
    return {
        "layer_bytes": total,
        "quant_payload_bytes": total_blocks * Q4_BLOCK_BYTES + promotion * (Q5_BLOCK_BYTES - Q4_BLOCK_BYTES),
        "repair_payload_bytes": sum(field.nbytes for field in repair) if include_repair else 0,
        "descriptor_and_header_bytes": header_end,
        "header_alignment_bytes": data_start - header_end,
        "tail_alignment_bytes": total - offset,
        "metadata_sha256": hashlib.sha256(raw + bytes(total - offset)).hexdigest(),
        "q5_promoted_blocks": promotion,
        "descriptor_count": len(matrices),
    }


def equal_bytes(layer, matrices, repair):
    baseline = layout(layer, matrices, repair=repair)
    corrected = layout(layer, matrices, repair=repair, include_repair=True)
    # Use the maximum Q5 promotion compatible with the total corrected
    # representation, including its intrinsic tail alignment.
    gap = corrected["layer_bytes"] - baseline["quant_payload_bytes"] - (
        baseline["descriptor_and_header_bytes"] + baseline["header_alignment_bytes"]
    )
    promotion, remainder = divmod(gap, Q5_BLOCK_BYTES - Q4_BLOCK_BYTES)
    if remainder >= ALIGNMENT:
        raise RuntimeError("Non-representable storage target")
    mixed = layout(layer, matrices, promotion=promotion, repair=repair)
    if mixed["layer_bytes"] != corrected["layer_bytes"]:
        raise RuntimeError("No exact complete-byte comparison at this layout")
    return {"q4_0": baseline, "q4_0_repair": corrected, "mixed_equal": mixed}
