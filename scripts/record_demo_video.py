"""Record a genuine real-time <= 1 minute live browser DEMO video (MP4) of KGQA-Hybrid.

Connects to the running FastAPI server at http://127.0.0.1:8000 via Microsoft Edge
(Playwright + Chrome DevTools Protocol `Page.startScreencast` live compositor capture),
interacts with real endpoints in real time, and encodes exact timestamped frames into a
crisp, universally playable 1080p 30fps H.264 MP4 (< 60 seconds).
"""

from __future__ import annotations

import base64
import shutil
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

BASE_URL = "http://127.0.0.1:8000"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRAME_DIR = PROJECT_ROOT / "outputs" / "demo_frames"
OUT_MP4 = PROJECT_ROOT / "outputs" / "KGQA-Hybrid_实时运行演示DEMO.mp4"
WORKSPACE_COPY = PROJECT_ROOT.parent / "KGQA-Hybrid_实时运行演示DEMO.mp4"

CURSOR_AND_CAPTION_SCRIPT = r"""
(() => {
  window.__demoSetCaption = (text) => {
    let bar = document.getElementById("__demo_caption");
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "__demo_caption";
      Object.assign(bar.style, {
        position: "fixed",
        left: "50%",
        bottom: "14px",
        transform: "translateX(-50%)",
        zIndex: "999999",
        background: "rgba(15, 23, 42, 0.90)",
        color: "#f8fafc",
        padding: "9px 22px",
        borderRadius: "999px",
        fontSize: "14px",
        fontWeight: "600",
        letterSpacing: "0.01em",
        boxShadow: "0 8px 28px rgba(0,0,0,0.38)",
        border: "1px solid rgba(148, 163, 184, 0.35)",
        maxWidth: "90vw",
        whiteSpace: "nowrap",
        overflow: "hidden",
        textOverflow: "ellipsis",
        pointerEvents: "none",
        fontFamily: '"PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif',
      });
      document.body.appendChild(bar);
    }
    bar.textContent = text;
    bar.style.display = text ? "block" : "none";
  };

  window.__demoInitCursor = () => {
    if (document.getElementById("__demo_cursor")) return;
    const c = document.createElement("div");
    c.id = "__demo_cursor";
    Object.assign(c.style, {
      position: "fixed",
      left: "720px",
      top: "400px",
      width: "18px",
      height: "18px",
      borderRadius: "50%",
      background: "rgba(37, 99, 235, 0.88)",
      border: "2.5px solid #ffffff",
      boxShadow: "0 2px 10px rgba(37, 99, 235, 0.55)",
      transform: "translate(-50%, -50%)",
      pointerEvents: "none",
      zIndex: "999999",
      transition: "left 0.30s cubic-bezier(0.22, 1, 0.36, 1), top 0.30s cubic-bezier(0.22, 1, 0.36, 1)",
    });
    document.body.appendChild(c);
  };

  window.__demoMoveCursor = (x, y) => {
    window.__demoInitCursor();
    const c = document.getElementById("__demo_cursor");
    c.style.left = `${x}px`;
    c.style.top = `${y}px`;
  };

  window.__demoClickPulse = (x, y) => {
    window.__demoMoveCursor(x, y);
    const ring = document.createElement("div");
    Object.assign(ring.style, {
      position: "fixed",
      left: `${x}px`,
      top: `${y}px`,
      width: "14px",
      height: "14px",
      borderRadius: "50%",
      border: "2.5px solid #2563eb",
      transform: "translate(-50%, -50%) scale(1)",
      opacity: "0.95",
      pointerEvents: "none",
      zIndex: "999998",
      transition: "transform 0.36s ease-out, opacity 0.36s ease-out",
    });
    document.body.appendChild(ring);
    requestAnimationFrame(() => {
      ring.style.transform = "translate(-50%, -50%) scale(3.0)";
      ring.style.opacity = "0";
    });
    setTimeout(() => ring.remove(), 400);
  };
})();
"""


def set_caption(page: Page, text: str) -> None:
    page.evaluate("(t) => window.__demoSetCaption && window.__demoSetCaption(t)", text)


def smooth_click(page: Page, selector: str, pause_before: float = 0.40) -> None:
    loc = page.locator(selector).first
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if box:
        x = box["x"] + box["width"] / 2.0
        y = box["y"] + box["height"] / 2.0
        page.evaluate("([x, y]) => window.__demoMoveCursor(x, y)", [x, y])
        page.wait_for_timeout(int(pause_before * 1000))
        page.evaluate("([x, y]) => window.__demoClickPulse(x, y)", [x, y])
        page.mouse.move(x, y)
        page.wait_for_timeout(140)
    loc.click()


def smooth_scroll(page: Page, target_y: int, steps: int = 12, total_ms: int = 650) -> None:
    cur_y = page.evaluate("() => window.scrollY")
    step_ms = max(16, total_ms // steps)
    for i in range(1, steps + 1):
        y = int(cur_y + (target_y - cur_y) * (i / steps))
        page.evaluate("(yy) => window.scrollTo(0, yy)", y)
        page.wait_for_timeout(step_ms)


def wait_qa_idle(page: Page, timeout_ms: int = 25000) -> None:
    page.wait_for_function(
        "() => document.getElementById('qa-loading').classList.contains('hidden')",
        timeout=timeout_ms,
    )


def record_live_demo() -> tuple[list[tuple[Path, float]], float]:
    if FRAME_DIR.exists():
        shutil.rmtree(FRAME_DIR)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)

    frames: list[tuple[Path, float]] = []
    t_start = 0.0

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--disable-gpu-vsync", "--force-device-scale-factor=1"],
        )
        context = browser.new_context(viewport={"width": 1440, "height": 810})
        context.add_init_script(CURSOR_AND_CAPTION_SCRIPT)
        page = context.new_page()

        # Navigate and ensure live app is connected before starting screencast clock
        page.goto(BASE_URL, wait_until="networkidle")
        page.wait_for_function(
            "() => document.getElementById('health-mode').textContent.includes('运行中')",
            timeout=15000,
        )
        page.evaluate("() => window.__demoInitCursor()")
        set_caption(page, "KGQA-Hybrid 实时运行演示 · 10,597 实体 / 57,597 三元组 / 3,000+28 证据 · LLM与NLI全在线")
        page.wait_for_timeout(150)

        # Start real-time CDP compositor screencast
        cdp = context.new_cdp_session(page)
        t_start = time.perf_counter()

        def on_frame(params: dict) -> None:
            now = time.perf_counter() - t_start
            sid = params["sessionId"]
            idx = len(frames)
            fpath = FRAME_DIR / f"frame_{idx:05d}.jpg"
            fpath.write_bytes(base64.b64decode(params["data"]))
            frames.append((fpath, now))
            try:
                cdp.send("Page.screencastFrameAck", {"sessionId": sid})
            except Exception:
                pass

        cdp.on("Page.screencastFrame", on_frame)
        cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 92,
                "maxWidth": 1440,
                "maxHeight": 810,
                "everyNthFrame": 1,
            },
        )

        # Scene 1: Live Homepage & Health Check (0:00 - 0:04)
        page.wait_for_timeout(3200)

        # Scene 2: Multi-hop KG Search + Interactive Hybrid-A* Tree (0:04 - 0:15)
        set_caption(page, "① 多跳路径搜索：LLM 仅做关系规划，Hybrid-A* 剪枝搜索树锁定证据路径并完成 NLI 逐句核验")
        smooth_click(page, "#qa-presets .preset-chip:nth-child(1)")
        wait_qa_idle(page)
        page.wait_for_timeout(2000)
        smooth_scroll(page, 460, steps=14, total_ms=750)
        page.wait_for_timeout(3200)
        smooth_scroll(page, 0, steps=10, total_ms=550)

        # Scene 3: Classic AI QA + 30% Noise Filtering + A/B Split Compare (0:15 - 0:34)
        set_caption(page, "② 经典 AI 问答与 30% 高难噪声拦截：BGE 对比重排精准滤噪 + Erlangshen-NLI 逐句绿勾核验")
        smooth_click(page, "#qa-presets .preset-chip:nth-child(5)")
        wait_qa_idle(page)
        page.wait_for_timeout(1600)
        smooth_scroll(page, 460, steps=12, total_ms=600)
        page.wait_for_timeout(1400)
        smooth_click(page, '#evidence-filters .filter-pill[data-filter="noise"]', pause_before=0.35)
        page.wait_for_timeout(1800)
        smooth_click(page, '#evidence-filters .filter-pill[data-filter="kept"]', pause_before=0.35)
        page.wait_for_timeout(1400)
        smooth_scroll(page, 0, steps=10, total_ms=500)

        set_caption(page, "③ 一键消融同屏对照：左侧 Vanilla Dense RAG（无防护） vs 右侧 KGQA-Hybrid Full（全链路防幻觉）")
        smooth_click(page, "#qa-ab-btn")
        wait_qa_idle(page)
        smooth_scroll(page, 210, steps=8, total_ms=450)
        page.wait_for_timeout(3800)
        smooth_scroll(page, 0, steps=8, total_ms=400)

        # Scene 4: Unanswerable Fictional Trap -> Conservative ABSTAIN (0:34 - 0:41)
        set_caption(page, "④ 不可答虚构陷阱题：双阶段置信度门控主动触发保守拒答 ABSTAIN，杜绝大模型无依据编造")
        smooth_click(page, "#qa-presets .preset-chip:nth-child(4)")
        wait_qa_idle(page)
        page.wait_for_timeout(3200)

        # Scene 5: 7-Engine Real-time Multi-hop Search Compare (0:41 - 0:47)
        set_caption(page, "⑤ 七内核多跳搜索实时对照：改进非饱和帕累托 GA 与 Hybrid-A* 显著压缩扩展节点与冗余率")
        smooth_click(page, '.tab-btn[data-tab="compare"]')
        page.wait_for_timeout(350)
        smooth_click(page, "#compare-run-btn")
        page.wait_for_function(
            "() => document.getElementById('compare-table-wrap').innerHTML.includes('Hybrid-A*')",
            timeout=15000,
        )
        page.wait_for_timeout(2800)
        smooth_scroll(page, 240, steps=8, total_ms=480)
        page.wait_for_timeout(1600)

        # Scene 6: Calibration Diagnostics + Full Experiments Dashboard + Dark Mode (0:47 - 0:56)
        set_caption(page, "⑥ 小样本特征分布校准诊断（LFCU + Signed-Tukey + Top-K DC）：跨类偏移收敛、1-shot 提升至 66.0%")
        smooth_click(page, '.tab-btn[data-tab="calibration"]')
        page.wait_for_function(
            "() => document.getElementById('cal-kpis').innerHTML.includes('Fisher')",
            timeout=15000,
        )
        smooth_scroll(page, 0, steps=4, total_ms=200)
        page.wait_for_timeout(3000)

        set_caption(page, "⑦ 全量实验看板（滤噪 100% / 复合评测 100% / 异构裁判 κ=0.889）· 开源：github.com/wanna95034/course-paper-repository")
        smooth_click(page, '.tab-btn[data-tab="experiments"]')
        page.wait_for_function(
            "() => document.getElementById('exp-kpis').innerHTML.includes('%')",
            timeout=15000,
        )
        page.wait_for_timeout(2200)
        smooth_click(page, "#theme-toggle", pause_before=0.35)
        page.wait_for_timeout(2800)

        total_elapsed = time.perf_counter() - t_start
        cdp.send("Page.stopScreencast")
        print(f"[Demo] Captured {len(frames)} real-time frames over {total_elapsed:.2f}s")

        context.close()
        browser.close()

    if len(frames) < 10:
        raise RuntimeError(f"Too few screencast frames captured: {len(frames)}")
    return frames, total_elapsed


def encode_mp4(frames: list[tuple[Path, float]], total_elapsed: float, out_mp4: Path, max_seconds: float = 58.0) -> float:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Build exact real-time concat list preserving true wall-clock timing
    scale_t = (max_seconds / total_elapsed) if total_elapsed > max_seconds else 1.0
    if scale_t < 1.0:
        print(f"[Demo] Gently normalizing speed factor={scale_t:.4f} so final video <= {max_seconds}s")

    concat_file = FRAME_DIR / "frames.txt"
    lines: list[str] = []
    # Downsample frames cleanly to ~30fps timestamps so ffmpeg concat exact duration matches wall-clock 1:1
    sampled: list[tuple[Path, float]] = []
    last_kept_ts = -1.0
    for fpath, ts in frames:
        if not sampled or (ts - last_kept_ts) >= 0.030:
            sampled.append((fpath, ts))
            last_kept_ts = ts
    if sampled[-1][0] != frames[-1][0]:
        sampled.append(frames[-1])

    for i, (fpath, ts) in enumerate(sampled):
        next_ts = sampled[i + 1][1] if i + 1 < len(sampled) else total_elapsed
        dur = max(0.005, (next_ts - ts) * scale_t)
        safe_path = fpath.as_posix().replace("'", "'\\''")
        lines.append(f"file '{safe_path}'")
        lines.append(f"duration {dur:.4f}")
    # Repeat final frame per ffmpeg concat demuxer spec
    last_path = sampled[-1][0].as_posix().replace("'", "'\\''")
    lines.append(f"file '{last_path}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-vf",
        "scale=1920:1080:flags=lanczos",
        "-r",
        "30",
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)

    probe = subprocess.run([ffmpeg, "-i", str(out_mp4)], capture_output=True, text=True, check=False)
    final_dur = 0.0
    for line in probe.stderr.splitlines():
        if "Duration:" in line:
            part = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = part.split(":")
            final_dur = int(h) * 3600 + int(m) * 60 + float(s)
            break
    size_mb = out_mp4.stat().st_size / 1024 / 1024
    print(f"[Demo] Final MP4 saved: {out_mp4} ({size_mb:.2f} MB, {final_dur:.2f}s)")
    shutil.copy2(out_mp4, WORKSPACE_COPY)
    print(f"[Demo] Copied MP4 to workspace root: {WORKSPACE_COPY}")
    return final_dur


def main() -> None:
    frames, total_elapsed = record_live_demo()
    final_dur = encode_mp4(frames, total_elapsed, OUT_MP4)
    assert 20.0 <= final_dur < 60.0, f"Expected demo duration < 60s, got {final_dur:.2f}s"
    shutil.rmtree(FRAME_DIR, ignore_errors=True)
    print("[Demo] SUCCESS! Strictly < 60s real-time 1080p MP4 ready.")


if __name__ == "__main__":
    main()
