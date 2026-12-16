"""The varlen flash-attention entry point of the running device. CUDA only."""

import functools

import torch


@functools.cache
def get_device_flash_attn_varlen_func():
    """The varlen flash-attention of the device's generation: FA3 on Hopper, FA4 on Blackwell.

    SGLang's prebuilt FA3 and vendored FA4 have no backward; the pip packages have one, so a tower can be
    unfrozen. The FA3 package is SGLang's build; the FA4 package is not (SGLang's is a fork).
    """
    major, _ = torch.cuda.get_device_capability()
    if major == 9:
        from flash_attn_interface import flash_attn_varlen_func

        return flash_attn_varlen_func
    if major == 10:
        from flash_attn.cute.interface import flash_attn_varlen_func

        # FA4 returns (out, lse); FA3 returns out alone.
        return lambda *args, **kwargs: flash_attn_varlen_func(*args, **kwargs)[0]
    raise RuntimeError(f"varlen flash-attention needs FA3 (SM90) or FA4 (SM100); got SM{major}x")
