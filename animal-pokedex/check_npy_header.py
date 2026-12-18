import numpy as np
import struct

with open("exported_models/bioclip2_animal_embeddings_fp32.npy", "rb") as f:
    magic = f.read(6)
    major = f.read(1)[0]
    minor = f.read(1)[0]
    print(f"Magic: {magic}, version: {major}.{minor}")
    
    if major >= 2:
        hdr_len_bytes = f.read(4)
        hdr_len = struct.unpack('<I', hdr_len_bytes)[0]
        header_len_offset = 12
    else:
        hdr_len_bytes = f.read(2)
        hdr_len = struct.unpack('<H', hdr_len_bytes)[0]
        header_len_offset = 10
    
    print(f"Header len bytes: {list(hdr_len_bytes)}")
    print(f"Header length: {hdr_len}")
    print(f"Header len offset: {header_len_offset}")
    
    header = f.read(hdr_len).decode('latin1')
    print(f"Header: {header!r}")
    
    data_offset = header_len_offset + hdr_len
    print(f"Data starts at: {data_offset}")
    
    # Confirm shape
    arr = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
    print(f"\nShape: {arr.shape}, dtype: {arr.dtype}")
    print(f"First row first 5 values: {arr[0][:5]}")
    print(f"Row 0 L2 norm: {np.linalg.norm(arr[0]):.6f}")
