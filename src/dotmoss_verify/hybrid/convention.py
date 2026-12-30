"""Declared conventions. Nothing here is inferred silently: a better fitting rule is only suggested.

mask_offset   added to cx, cy when the masks and gt_info are reproduced
depth_offset  the same for the depth image, which can come from another renderer
sampling_slack_px  documented position error of the mask renderer that cannot be corrected exactly
"""

from dataclasses import dataclass, replace
import numpy as np
from ..model import PROFILES


@dataclass(frozen=True)
class Convention:
    name: str
    mask_offset: float
    depth_offset: float
    delta_mm: float
    bbox_add: int = 0
    exclusive: bool = False
    sampling_slack_px: float = 0.0
    note: str = ""
    sample: tuple | None = None  # mask sample position that was found, in 1/16 px
    sample_seen: bool = True  # False: chosen as the least bad one, no object confirms it
    declared: tuple | None = None  # pixel rule before the sample position was added

    @property
    def rule(self):
        return self.declared or (self.mask_offset, self.depth_offset)

    def k_mask(self, k):
        return shifted(k, self.mask_offset)

    def k_depth(self, k):
        return shifted(k, self.depth_offset)


# Where a multisample buffer takes its samples, in 1/16 pixel from the pixel centre. The four positions are the standard 4x
# pattern of Direct3D and Vulkan, which OpenGL drivers use as well. A driver that resolves a depth or integer buffer keeps one
# of the samples. Rows can run up or down. (0, 0) is a renderer without multisampling. The last lines are the standard 2x and 8x patterns.
SAMPLES = ((2, -6), (0, 0), (2, 6), (-2, -6), (-2, 6), (6, -2), (6, 2), (-6, -2), (-6, 2),
           (4, 4), (-4, -4), (4, -4), (-4, 4),
           *((x, s * y) for x, y in ((1, -3), (-1, 3), (5, 1), (-3, -5), (-5, 5), (-7, -1), (3, 7), (7, -7)) for s in (1, -1)))


def sampled(c, sample, seen=True):
    """The convention with a known mask sample position instead of an uncertain one."""
    return replace(c, mask_offset=(c.mask_offset + sample[0] / 16, c.mask_offset + sample[1] / 16), sampling_slack_px=0.0,
                   sample=sample, sample_seen=seen, declared=c.rule)


def shifted(k, offset):
    k = np.array(k, float)
    k[:2, 2] += offset
    return k


CONVENTIONS = {
    p.name: Convention(p.name, p.pixel_offset, p.pixel_offset, p.delta_mm, p.bbox_add, p.exclusive) for p in PROFILES.values() if not p.diagnostic
}
for _name, _delta in (("blenderproc-pyrender", 15), ("blenderproc-pyrender-5mm", 5)):
    CONVENTIONS[_name] = Convention(
        _name, -0.5, 0.0, _delta, sampling_slack_px=0.4,
        note="BlenderProc BopWriter: depth at integer pixel centres (Cycles), mask and gt_info half a pixel off (pyrender). "
        "The remaining 0.4 px is the multisample position kept by the graphics driver, which is found by comparison, see SAMPLES.",
    )
# Pixel rules offered as an explanation when the declared one does not fit.
RULES = ((0.0, 0.0), (-0.5, -0.5), (-0.5, 0.0))


def rule_name(rule):
    return {(0.0, 0.0): "integer pixel centres", (-0.5, -0.5): "corner-based K", (-0.5, 0.0): "BlenderProc depth with pyrender masks"}[rule]
