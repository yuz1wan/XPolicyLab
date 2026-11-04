"""Deployment-only milestone: deliberately no simulator/hardware execute loop."""


def eval_one_episode(*args, **kwargs):
    raise RuntimeError("Use RhOSPolicy openwam-yam offline/shadow; execution is not supported")


def eval_one_episode_batch(*args, **kwargs):
    raise RuntimeError("Multi-environment evaluation is not supported")
