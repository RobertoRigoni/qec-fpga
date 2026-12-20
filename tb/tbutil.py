import os

# --- Generics from the runner ---
# test_rtl.py passes each generic as an environment variable too, since cocotb can't read VHDL generics
def generic(name: str) :
    return int(os.environ[name])


# --- Packed std_logic_vector helpers ---
# Element i of a packed vector sits at bits (i+1)*w-1 downto i*w
def pack(vals: list, w: int) :
    word = 0
    for i, x in enumerate(vals) :
        word |= (int(x) & (2**w - 1)) << (i*w)
    return word

def unpack_signed(word: int, k: int, w: int) :
    vals = []
    for i in range(k) :
        x = (word >> (i*w)) & (2**w - 1)
        vals.append(x - 2**w if x >= 2**(w-1) else x)
    return vals

def unpack_unsigned(word: int, k: int, w: int) :
    return [(word >> (i*w)) & (2**w - 1) for i in range(k)]
