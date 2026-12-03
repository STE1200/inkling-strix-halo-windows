"""Copy an Inkling 2 Mini GGUF and store the f32 loop-controller and router weights as f16.
Everything else (metadata, all other tensors) is copied unchanged.

usage: python ctrl_f16.py <llama.cpp>/gguf-py <in.gguf> <out.gguf>"""
import re, sys
import numpy as np
if len(sys.argv) != 4:
    raise SystemExit(__doc__)
sys.path.insert(0, sys.argv[1])
import gguf

SRC, DST = sys.argv[2], sys.argv[3]
PAT = re.compile(r'^blk\.\d+\.(loop_(q|k|v|ffn)_ctrl_(down|gain|forget)|ffn_gate_inp)\.weight$')

reader = gguf.GGUFReader(SRC)
arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
writer = gguf.GGUFWriter(DST, arch=arch, endianess=reader.endianess)
align = reader.fields.get('general.alignment')
if align is not None:
    writer.data_alignment = int(align.contents())

for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

conv = {}
worst = 0.0
for t in reader.tensors:
    if t.tensor_type == gguf.GGMLQuantizationType.F32 and PAT.match(t.name):
        a = np.asarray(t.data, dtype=np.float32)
        h = a.astype(np.float16)
        if not np.all(np.isfinite(h)):
            raise SystemExit(f'{t.name}: overflow in f16')
        rel = float(np.max(np.abs(h.astype(np.float32) - a)) / (np.max(np.abs(a)) + 1e-30))
        worst = max(worst, rel)
        conv[t.name] = h
for t in reader.tensors:
    if t.name in conv:
        h = conv[t.name]
        writer.add_tensor_info(t.name, h.shape, h.dtype, h.nbytes, gguf.GGMLQuantizationType.F16)
    else:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for t in reader.tensors:
    writer.write_tensor_data(conv.get(t.name, t.data), tensor_endianess=reader.endianess)
writer.close()
print(f'converted {len(conv)} tensors to f16, worst |err|/max|w| = {worst:.2e}')
