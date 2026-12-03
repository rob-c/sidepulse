"""Measure the status bar's animation CPU cost on macOS.

Two measurements, both driving the real status bar code paths:

* frame: main-thread milliseconds per SidePulse Notch timer tick (what
  ``VirtualStatusDevice.redraw_`` does, plus the drawRect it triggers), drawn
  offscreen at 2x.
* live: process CPU percent while the real Notch window and the real animated
  menu bar icon (``StatusBarController.update_status_icon_animation``) run in
  an ``NSApplication``, as ``sidepulse status-bar`` does while an agent works.

Run from a checkout with the status-bar dependencies installed:

    PYTHONPATH=src python examples/benchmark_status_bar_cpu.py

Settings are read from a throwaway config directory, so your own settings are
left alone. The live scenarios briefly show a Notch and a second menu bar icon.
"""

from __future__ import annotations

import argparse
import os
import resource
import statistics
import tempfile
import time

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="sidepulse-bench-")

from AppKit import (  # noqa: E402
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSBitmapImageRep,
    NSGraphicsContext,
    NSSquareStatusItemLength,
    NSStatusBar,
)
from Foundation import NSDate, NSRunLoop  # noqa: E402

from sidepulse import status_bar as sb  # noqa: E402
from sidepulse import virtual_device as vd  # noqa: E402
from sidepulse.led_status import (  # noqa: E402
    LedDisplayState,
    program_for_agent_mode,
    program_for_display_state,
)
from sidepulse.models import AgentMode  # noqa: E402
from sidepulse.settings import (  # noqa: E402
    AGENT_ANIMATION_PROFILE_RAINBOW,
    builtin_agent_animation_profiles,
)


def programs() -> dict[str, str]:
    rainbow = builtin_agent_animation_profiles()[AGENT_ANIMATION_PROFILE_RAINBOW].animations
    return {
        "cyan-roll (Working)": program_for_display_state(LedDisplayState.WORKING),
        "rainbow (Working)": program_for_agent_mode(
            AgentMode.WORKING, animation_style=rainbow[AgentMode.WORKING.value]
        ),
        "solid-green (Done)": program_for_display_state(LedDisplayState.DONE),
    }


def cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def bench_frames(frames: int) -> None:
    width, height = vd.WINDOW_WIDTH, vd.WINDOW_HEIGHT
    print(f"Notch timer tick cost ({width:.0f}x{height:.0f} pt @2x, {frames} ticks)")
    for label, program in programs().items():
        device = vd.VirtualStatusDevice.alloc().init()
        device.set_program(program)
        device._stop_timer()  # this loop is the timer
        device.window.orderOut_(None)
        view = device.view
        view.setFrame_(((0, 0), (width, height)))
        rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
            None, int(width * 2), int(height * 2), 8, 4, True, False,
            "NSDeviceRGBColorSpace", 0, 0,
        )
        rep.setSize_((width, height))
        context = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
        samples, draws = [], 0
        for _ in range(frames):
            time.sleep(vd.FRAME_INTERVAL)
            start = time.perf_counter()
            # What VirtualStatusDevice.redraw_ does each tick. Builds without
            # advanceFrame redraw on every tick.
            advance = getattr(view, "advanceFrame", None)
            if advance is None or advance():
                draws += 1
                NSGraphicsContext.saveGraphicsState()
                NSGraphicsContext.setCurrentContext_(context)
                view.drawRect_(view.bounds())
                NSGraphicsContext.restoreGraphicsState()
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        mean = statistics.fmean(samples)
        print(
            f"  {label:20s} mean {mean:6.3f} ms  p95 {samples[int(len(samples) * 0.95)]:6.3f} ms"
            f"  redraws {draws:4d}/{frames}"
            f"  = {mean * vd.FRAME_RATE / 10.0:4.1f}% of a core at {vd.FRAME_RATE:.0f} fps"
        )
        device.hide()


def run_loop_for(seconds: float) -> None:
    NSRunLoop.mainRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(seconds))


REPEATS = 3


def measure(seconds: float) -> float:
    """Median CPU percent over REPEATS runs of the main run loop."""
    run_loop_for(1.0)  # let windows, timers and caches settle
    results = []
    for _ in range(REPEATS):
        cpu_start, wall_start = cpu_seconds(), time.monotonic()
        run_loop_for(seconds)
        results.append(100.0 * (cpu_seconds() - cpu_start) / (time.monotonic() - wall_start))
    return statistics.median(results)


def bench_live(seconds: float) -> None:
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    controller = sb.StatusBarController.alloc().init()
    device = controller.virtual_status_device
    progs = programs()

    print(
        f"Live process CPU (median of {REPEATS} x {seconds:.0f} s per scenario, 100% = one core)"
    )
    print(f"  {'idle run loop':32s} {measure(seconds):5.1f}%")

    device.set_program(progs["cyan-roll (Working)"])
    print(f"  {'notch: cyan-roll':32s} {measure(seconds):5.1f}%")
    device.set_program(progs["rainbow (Working)"])
    print(f"  {'notch: rainbow':32s} {measure(seconds):5.1f}%")
    device.set_program(progs["solid-green (Done)"])
    print(f"  {'notch: solid-green':32s} {measure(seconds):5.1f}%")
    device.hide()

    controller.status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(
        NSSquareStatusItemLength
    )
    controller.current_state = sb.STATE_WORKING
    controller.update_status_icon_animation()
    print(f"  {'menu bar icon: Working':32s} {measure(seconds):5.1f}%")

    device.set_program(progs["rainbow (Working)"])
    print(f"  {'notch rainbow + menu bar icon':32s} {measure(seconds):5.1f}%")

    controller.stop_status_icon_animation()
    device.hide()
    NSStatusBar.systemStatusBar().removeStatusItem_(controller.status_item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args()
    bench_frames(args.frames)
    if not args.skip_live:
        print()
        bench_live(args.seconds)


if __name__ == "__main__":
    main()
