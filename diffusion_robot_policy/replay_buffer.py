"""Compatibility shim: reuse the shared ReplayBuffer implementation."""

from diffusion.replay_buffer import ReplayBuffer

__all__ = ["ReplayBuffer"]