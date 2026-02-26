"""
proof of work solvers

deepseek requires you to solve a challenge before every completion request
its like a captcha but for bots
they give u a challenge string and a difficulty and u gotta find a nonce
that when hashed with the challenge gives a hash below a threshold

we have two ways to solve this

first is the wasm solver
this uses deepseeks own wasm module so its fast and accurate
needs wasmtime and numpy installed tho

second is the python fallback
pure python no dependencies
slower but works everywhere
+ it only kicks in if wasm fails or isnt available

the wasm file gets auto downloaded if its not there already
so u dont have to worry about that
"""

import hashlib
import struct
import os
import time
import requests

from config import WASM_PATH, WASM_URL, log


class WasmPowSolver:
    """
    uses deepseeks official wasm module to solve challenges
    this is the fast path
    needs wasmtime and numpy
    if those arent installed we just skip this and go to python
    """

    def __init__(self, wasm_path):
        import wasmtime
        import numpy as np

        self._np = np
        engine = wasmtime.Engine()
        with open(wasm_path, "rb") as f:
            module = wasmtime.Module(engine, f.read())
        self.store = wasmtime.Store(engine)
        linker = wasmtime.Linker(engine)
        try:
            linker.define_wasi()
        except Exception:
            pass
        self.instance = linker.instantiate(self.store, module)
        self.memory = self.instance.exports(self.store)["memory"]

    def _write(self, text):
        """write a string into wasm memory and return pointer + length"""
        data = text.encode("utf-8")
        alloc = self.instance.exports(self.store)["__wbindgen_export_0"]
        ptr = alloc(self.store, len(data), 1)
        view = self.memory.data_ptr(self.store)
        for i, b in enumerate(data):
            view[ptr + i] = b
        return ptr, len(data)

    def solve(self, challenge_data):
        """
        call into the wasm module to solve the challenge
        we write the challenge and prefix into wasm memory
        then call wasm_solve
        then read the result back out
        the result is a float64 which we cast to int for the nonce
        """
        prefix = f"{challenge_data['salt']}_{challenge_data['expire_at']}_"
        exports = self.instance.exports(self.store)
        retptr = exports["__wbindgen_add_to_stack_pointer"](self.store, -16)
        try:
            c_ptr, c_len = self._write(challenge_data["challenge"])
            p_ptr, p_len = self._write(prefix)
            exports["wasm_solve"](
                self.store, retptr, c_ptr, c_len, p_ptr, p_len,
                float(challenge_data["difficulty"]),
            )
            view = self.memory.data_ptr(self.store)
            status = int.from_bytes(
                bytes(view[retptr : retptr + 4]), "little", signed=True
            )
            if status == 0:
                raise RuntimeError("wasm returned no solution")
            raw = bytes(view[retptr + 8 : retptr + 16])
            return int(self._np.frombuffer(raw, dtype=self._np.float64)[0])
        finally:
            exports["__wbindgen_add_to_stack_pointer"](self.store, 16)


class PythonPowSolver:
    """
    pure python fallback
    slower but zero dependencies
    just brute forces sha3-256 hashes until we find one below threshold
    works fine for the difficulty levels deepseek uses
    """

    def solve(self, challenge_data):
        prefix = f"{challenge_data['salt']}_{challenge_data['expire_at']}_"
        base = f"{challenge_data['challenge']}{prefix}"
        difficulty = challenge_data["difficulty"]
        threshold = 0xFFFFFFFF // difficulty

        for nonce in range(difficulty * 10):
            digest = hashlib.sha3_256(f"{base}{nonce}".encode()).digest()
            if struct.unpack(">I", digest[:4])[0] < threshold:
                return nonce
        raise RuntimeError("pow exhausted search space without finding a solution")


# singleton solver
# we pick the best one available and cache it
# so we only do the init once
_solver = None


def get_solver():
    """
    returns the best solver we can use
    tries wasm first then falls back to python

    + if the wasm file doesnt exist yet we download it
    thats automatic u dont have to do anything
    """
    global _solver
    if _solver is not None:
        return _solver

    # try to download wasm if we dont have it
    if not os.path.exists(WASM_PATH):
        log.info("downloading wasm solver")
        try:
            r = requests.get(WASM_URL, timeout=30)
            r.raise_for_status()
            with open(WASM_PATH, "wb") as f:
                f.write(r.content)
            log.info("saved %s (%d bytes)", WASM_PATH, len(r.content))
        except Exception as e:
            log.warning("wasm download failed: %s", e)

    # try wasm first
    if os.path.exists(WASM_PATH):
        try:
            _solver = WasmPowSolver(WASM_PATH)
            log.info("pow solver: wasm")
            return _solver
        except Exception as e:
            log.warning("wasm init failed (%s) falling back to python", e)

    # python fallback
    _solver = PythonPowSolver()
    log.info("pow solver: pure python fallback")
    return _solver


def solve(challenge_data):
    """solve a challenge and return the nonce answer"""
    solver = get_solver()
    t0 = time.time()
    answer = solver.solve(challenge_data)
    log.info("pow solved: nonce=%d (%.2fs)", answer, time.time() - t0)
    return answer