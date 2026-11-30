"""Dictation HUD. Runs under the *system* python (needs python3-gi + pycairo).

A fixed-size, fully transparent, click-through XWayland popup that never takes
focus. Everything visible is drawn with cairo inside it, so the pill and the
caption card can animate size/opacity freely without ever resizing the window
(resizing an X window every frame flickers).

  ┌──────────────────────────────────────────┐
  │ caption card: final words white, words   │   appears once there is text;
  │ still being recognised dimmed, fade in   │   shows the last 3 lines
  └──────────────────────────────────────────┘
               ╭──────────────────╮
               │ ● ▁▃▆▃▂▁▂▅  0:07 │   pill: state dot, live waveform, timer
               ╰──────────────────╯

Protocol: JSON lines on stdin.
  {"t":"begin"}                       reset for a new session (stays hidden)
  {"t":"show","hint":"..."}           reveal; hint is shown until the first words
  {"t":"hint","hint":"..."}           change the hint
  {"t":"level","v":0.05}              mic RMS, ~30/s
  {"t":"text","final":"..","live":".."}
  {"t":"state","s":"processing|done|cancel|empty|error|hide"}
  {"t":"clip","text":"..","id":N}     own CLIPBOARD+PRIMARY, save old text, reply {"ok":N}
  {"t":"restore"}                     put the saved clipboard text back
"""

import json
import math
import os
import re
import sys
import time
from collections import deque

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
import cairo  # noqa: E402
from gi.repository import Gdk, GLib, Gtk, Pango, PangoCairo  # noqa: E402

POSITION = os.environ.get("DICTATE_POSITION", "bottom")  # bottom | top
MARGIN = int(os.environ.get("DICTATE_MARGIN", "36"))  # px from the screen edge
WIN_W, WIN_H = 720, 260
CARD_MAX_W = 600
CARD_PAD_X, CARD_PAD_Y = 18, 13
MAX_LINES = 3
PILL_H = 40
GAP = 10
FONT = "Inter, Ubuntu Sans, Cantarell, sans-serif 11"
FONT_SMALL = "Inter, Ubuntu Sans, Cantarell, sans-serif Semi-Bold 9.5"

BG = (0.075, 0.075, 0.085)
RED = (1.0, 0.36, 0.36)
AMBER = (0.98, 0.72, 0.30)
GREEN = (0.36, 0.86, 0.56)
GREY = (0.62, 0.62, 0.67)

BAR_W, BAR_GAP, N_BARS = 2.6, 2.2, 26
BAR_STEP = 0.055  # seconds per waveform bar


def esc(s):
    return GLib.markup_escape_text(s)


def norm(w):
    return re.sub(r"[^\w']", "", w.lower())


def approach(cur, target, dt, speed):
    """Frame-rate independent exponential ease toward target."""
    return target + (cur - target) * math.exp(-dt * speed)


def rrect(cr, x, y, w, h, r):
    r = max(0.0, min(r, w / 2, h / 2))
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    cr.close_path()


def shadow(cr, x, y, w, h, r, strength=1.0):
    for i in range(8, 0, -1):
        s = i * 2.2
        rrect(cr, x - s / 2, y - s / 2 + 3, w + s, h + s, r + s / 2)
        cr.set_source_rgba(0, 0, 0, 0.035 * strength * (1 - i / 9))
        cr.fill()


def surface(cr, x, y, w, h, r, alpha):
    shadow(cr, x, y, w, h, r, alpha)
    rrect(cr, x, y, w, h, r)
    g = cairo.LinearGradient(0, y, 0, y + h)
    g.add_color_stop_rgba(0, BG[0] + 0.03, BG[1] + 0.03, BG[2] + 0.035, 0.94 * alpha)
    g.add_color_stop_rgba(1, *BG, 0.94 * alpha)
    cr.set_source(g)
    cr.fill_preserve()
    cr.set_source_rgba(1, 1, 1, 0.09 * alpha)
    cr.set_line_width(1)
    cr.stroke()


class Word:
    __slots__ = ("text", "live", "a")

    def __init__(self, text, live, a=0.0):
        self.text, self.live, self.a = text, live, a


class HUD(Gtk.Window):
    def __init__(self):
        super().__init__(type=Gtk.WindowType.POPUP)
        self.set_app_paintable(True)
        vis = self.get_screen().get_rgba_visual()
        if vis:
            self.set_visual(vis)
        self.set_accept_focus(False)
        self.set_keep_above(True)
        self.set_type_hint(Gdk.WindowTypeHint.NOTIFICATION)
        self.set_default_size(WIN_W, WIN_H)
        self.resize(WIN_W, WIN_H)
        self.connect("draw", self.draw)
        self.connect("realize", lambda *_: self.input_shape_combine_region(cairo.Region()))

        self.clip = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        self.primary = Gtk.Clipboard.get(Gdk.SELECTION_PRIMARY)
        self.clip_saved = None

        self.fd_main = Pango.FontDescription.from_string(FONT)
        self.fd_small = Pango.FontDescription.from_string(FONT_SMALL)
        self.mapped = False
        self.last_frame = time.monotonic()
        self._reset()
        GLib.timeout_add(16, self.tick)

    # ------------------------------------------------------------------ state
    def _reset(self):
        self.state = "listening"
        self.visible_target = 0.0
        self.vis = 0.0  # overall appear/disappear progress 0..1
        self.words = []
        self.hint = ""
        self.hint_a = 0.0
        self.levels = deque([0.0] * N_BARS, maxlen=N_BARS)
        self.level_acc = 0.0
        self.bar_t = 0.0
        self.t_start = time.monotonic()
        self.t_stop = None
        self.hide_at = 0.0
        self.state_t = time.monotonic()
        self.pill_w = 64.0
        self.card_w = 120.0
        self.card_h = 0.0
        self.card_a = 0.0
        self.scroll = 0.0
        self.done_a = 0.0

    def set_text(self, final, live):
        new = [Word(w, False) for w in final.split()] + [Word(w, True) for w in live.split()]
        for i, w in enumerate(new):
            if i < len(self.words):
                old = self.words[i]
                if norm(old.text) == norm(w.text):
                    w.a = old.a  # same word: keep its fade progress
                else:
                    w.a = min(old.a, 0.35)  # corrected word: re-fade from dim
        self.words = new

    def set_state(self, s):
        if s == "hide":
            self.visible_target = 0.0
            return
        self.state = s
        self.state_t = time.monotonic()
        if s == "processing" and self.t_stop is None:
            self.t_stop = time.monotonic()
        if s in ("done", "cancel", "empty", "error"):
            self.t_stop = self.t_stop or time.monotonic()
            self.hide_at = time.monotonic() + (0.75 if s == "done" else 1.3)

    def place(self):
        disp = Gdk.Display.get_default()
        mon = disp.get_primary_monitor() or disp.get_monitor(0)
        g = mon.get_workarea()
        x = g.x + (g.width - WIN_W) // 2
        y = g.y + g.height - WIN_H - MARGIN + 12 if POSITION == "bottom" else g.y + MARGIN - 12
        self.move(x, y)

    # ------------------------------------------------------------------ commands
    def handle(self, m):
        t = m.get("t")
        if t == "begin":
            self._reset()
        elif t == "show":
            self.hint = m.get("hint", "")
            self.t_start = time.monotonic()
            self.visible_target = 1.0
            self.hide_at = 0.0
            self.place()
            if not self.mapped:
                self.show()
                self.mapped = True
        elif t == "hint":
            self.hint = m.get("hint", "")
        elif t == "text":
            self.set_text(m.get("final", ""), m.get("live", ""))
        elif t == "level":
            self.level_acc = max(self.level_acc, float(m.get("v", 0)))
        elif t == "state":
            self.set_state(m.get("s", ""))
        elif t == "clip":
            if self.clip_saved is None:
                self.clip_saved = self.clip.wait_for_text()  # None if the clipboard holds non-text
            text = m.get("text", "")
            self.clip.set_text(text, -1)
            self.primary.set_text(text, -1)
            print(json.dumps({"ok": m.get("id")}), flush=True)
        elif t == "restore":
            if self.clip_saved:
                self.clip.set_text(self.clip_saved, -1)
            self.clip_saved = None
        elif t == "quit":
            Gtk.main_quit()

    # ------------------------------------------------------------------ animation
    def tick(self):
        now = time.monotonic()
        dt = min(0.05, now - self.last_frame)
        self.last_frame = now
        if self.hide_at and now >= self.hide_at:
            self.hide_at = 0.0
            self.visible_target = 0.0
        if not self.mapped:
            return True

        self.vis = approach(self.vis, self.visible_target, dt, 16 if self.visible_target else 12)

        # waveform: one bar per BAR_STEP, using the loudest chunk since the last bar
        self.bar_t += dt
        while self.bar_t >= BAR_STEP:
            self.bar_t -= BAR_STEP
            db = 20 * math.log10(self.level_acc + 1e-6)
            self.levels.append(max(0.0, min(1.0, (db + 52) / 36)) if self.state == "listening" else 0.0)
            self.level_acc = 0.0

        for w in self.words:
            w.a = approach(w.a, 0.5 if w.live else 1.0, dt, 9)
        has_text = bool(self.words)
        show_hint = bool(self.hint) and not has_text and self.state == "listening"
        self.hint_a = approach(self.hint_a, 1.0 if show_hint else 0.0, dt, 12)
        card_on = (has_text or show_hint) and self.state not in ("cancel", "empty", "error")
        self.card_a = approach(self.card_a, 1.0 if card_on else 0.0, dt, 14)

        pill_target = {"listening": 222, "processing": 72, "done": 118, "cancel": 124,
                       "empty": 150, "error": 92}.get(self.state, 120)
        self.pill_w = approach(self.pill_w, pill_target, dt, 15)
        self.done_a = approach(self.done_a, 1.0 if self.state != "listening" else 0.0, dt, 14)

        if self.vis < 0.004 and self.visible_target == 0.0:
            self.hide()
            self.mapped = False
            return True
        self.queue_draw()
        return True

    # ------------------------------------------------------------------ drawing
    def draw(self, _w, cr):
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        v = self.vis
        if v < 0.004:
            return True
        ease = 1 - (1 - v) ** 3
        # whole HUD rises 8px and scales from 96% as it appears
        cx = WIN_W / 2
        anchor_y = WIN_H - 12 if POSITION == "bottom" else 12
        cr.translate(cx, anchor_y)
        s = 0.96 + 0.04 * ease
        cr.scale(s, s)
        cr.translate(-cx, -anchor_y + (1 - ease) * (8 if POSITION == "bottom" else -8))

        pill_y = WIN_H - 12 - PILL_H if POSITION == "bottom" else 12
        self.draw_pill(cr, pill_y, ease)
        self.draw_card(cr, pill_y, ease)
        return True

    def draw_pill(self, cr, y, alpha):
        w = self.pill_w
        x = (WIN_W - w) / 2
        surface(cr, x, y, w, PILL_H, PILL_H / 2, alpha)
        cy = y + PILL_H / 2
        now = time.monotonic()
        t = now - self.t_start
        listen_a = (1 - self.done_a) * alpha

        cr.save()
        rrect(cr, x, y, w, PILL_H, PILL_H / 2)
        cr.clip()

        if listen_a > 0.01:
            # recording dot
            dx = x + 18
            p = (math.sin(t * 3.6) + 1) / 2
            cr.set_source_rgba(*RED, 0.28 * (1 - p) * listen_a)
            cr.arc(dx, cy, 4 + 3.5 * p, 0, 2 * math.pi)
            cr.fill()
            cr.set_source_rgba(*RED, listen_a)
            cr.arc(dx, cy, 4, 0, 2 * math.pi)
            cr.fill()

            # waveform: newest bar on the right, older bars fade out to the left
            wx = x + 32
            frac = self.bar_t / BAR_STEP
            for i, lv in enumerate(self.levels):
                bx = wx + (i - frac) * (BAR_W + BAR_GAP)
                if bx < wx - 1:
                    continue
                h = 3 + lv * 20
                age = i / (N_BARS - 1)
                cr.set_source_rgba(1, 1, 1, (0.25 + 0.7 * age) * listen_a)
                rrect(cr, bx, cy - h / 2, BAR_W, h, BAR_W / 2)
                cr.fill()

            # timer
            el = int((self.t_stop or now) - self.t_start)
            lay = PangoCairo.create_layout(cr)
            lay.set_font_description(self.fd_small)
            lay.set_markup(f'<span font_features="tnum">{el // 60}:{el % 60:02d}</span>', -1)
            tw, th = lay.get_pixel_size()
            cr.move_to(x + w - 16 - tw, cy - th / 2)
            cr.set_source_rgba(1, 1, 1, 0.55 * listen_a)
            PangoCairo.show_layout(cr, lay)

        da = self.done_a * alpha
        if da > 0.01:
            st = self.state
            if st == "processing":
                for i in range(3):
                    ph = (math.sin(now * 7 - i * 0.9) + 1) / 2
                    cr.set_source_rgba(*AMBER, (0.35 + 0.65 * ph) * da)
                    cr.arc(WIN_W / 2 + (i - 1) * 11, cy - 2.5 * ph, 3, 0, 2 * math.pi)
                    cr.fill()
            else:
                label = {"done": "Inserted", "cancel": "Cancelled", "empty": "Didn't catch that",
                         "error": "Error"}.get(st, "")
                color = GREEN if st == "done" else (RED if st == "error" else GREY)
                lay = PangoCairo.create_layout(cr)
                lay.set_font_description(self.fd_small)
                lay.set_text(label, -1)
                tw, th = lay.get_pixel_size()
                icon_w = 14
                sx = WIN_W / 2 - (icon_w + 7 + tw) / 2
                cr.set_source_rgba(*color, da)
                cr.set_line_width(2)
                cr.set_line_cap(cairo.LINE_CAP_ROUND)
                cr.set_line_join(cairo.LINE_JOIN_ROUND)
                if st == "done":  # check mark draws itself in
                    pop = min(1.0, (now - self.state_t) / 0.22)
                    k1 = min(1.0, pop * 2)
                    cr.move_to(sx + 1, cy)
                    cr.line_to(sx + 1 + 4.5 * k1, cy + 4.5 * k1)
                    if pop > 0.5:
                        k = (pop - 0.5) * 2
                        cr.line_to(sx + 5.5 + 7.5 * k, cy + 4.5 - 9 * k)
                    cr.stroke()
                else:
                    cr.arc(sx + 6, cy, 3.5, 0, 2 * math.pi)
                    cr.fill()
                cr.move_to(sx + icon_w + 7, cy - th / 2)
                cr.set_source_rgba(1, 1, 1, 0.85 * da)
                PangoCairo.show_layout(cr, lay)
        cr.restore()

    def draw_card(self, cr, pill_y, alpha):
        a = self.card_a * alpha
        if a < 0.01:
            return
        lay = PangoCairo.create_layout(cr)
        lay.set_font_description(self.fd_main)
        lay.set_wrap(Pango.WrapMode.WORD_CHAR)
        lay.set_width((CARD_MAX_W - 2 * CARD_PAD_X) * Pango.SCALE)
        lay.set_spacing(2 * Pango.SCALE)
        if self.words:
            words = self.words[-90:]
            parts = [f'<span alpha="{max(1, int(w.a * 100))}%">{esc(w.text)}</span>' for w in words]
            lay.set_markup(("… " if len(self.words) > 90 else "") + " ".join(parts), -1)
        else:
            lay.set_markup(f'<span alpha="{max(1, int(self.hint_a * 45))}%">{esc(self.hint)}</span>', -1)

        _, logical = lay.get_pixel_extents()
        text_w, text_h = logical.width, logical.height
        lines = max(1, lay.get_line_count())
        line_h = text_h / lines
        vis_lines = min(lines, MAX_LINES)
        target_h = vis_lines * line_h + 2 * CARD_PAD_Y
        target_w = max(160, min(CARD_MAX_W, text_w + 2 * CARD_PAD_X + 2))
        dt = 1 / 60
        self.card_h = target_h if self.card_h == 0 else approach(self.card_h, target_h, dt, 14)
        self.card_w = approach(self.card_w, target_w, dt, 14)
        overflow = max(0.0, text_h - vis_lines * line_h)
        self.scroll = approach(self.scroll, overflow, dt, 12)

        w, h = self.card_w, self.card_h
        x = (WIN_W - w) / 2
        y = pill_y - GAP - h if POSITION == "bottom" else pill_y + PILL_H + GAP
        y += (1 - self.card_a) * (6 if POSITION == "bottom" else -6)  # slides toward the pill as it fades
        surface(cr, x, y, w, h, 14, a)

        cr.save()
        rrect(cr, x, y, w, h, 14)
        cr.clip()
        cr.push_group()
        cr.move_to(x + CARD_PAD_X, y + CARD_PAD_Y - self.scroll)
        cr.set_source_rgba(1, 1, 1, 0.95)
        PangoCairo.show_layout(cr, lay)
        cr.pop_group_to_source()
        if self.scroll > 1:  # fade the top edge when older lines scroll away
            m = cairo.LinearGradient(0, y + 2, 0, y + CARD_PAD_Y + line_h * 0.9)
            m.add_color_stop_rgba(0, 0, 0, 0, 0)
            m.add_color_stop_rgba(1, 0, 0, 0, a)
            cr.mask(m)
        else:
            cr.paint_with_alpha(a)
        cr.restore()


def main():
    hud = HUD()
    buf = b""

    def on_stdin(_ch, cond):
        nonlocal buf
        if cond & (GLib.IO_HUP | GLib.IO_ERR):
            Gtk.main_quit()
            return False
        data = os.read(0, 65536)
        if not data:
            Gtk.main_quit()
            return False
        buf += data
        *lines, buf = buf.split(b"\n")
        for line in lines:
            if line.strip():
                try:
                    hud.handle(json.loads(line))
                except Exception as e:
                    print(f"overlay: bad message: {e!r}", file=sys.stderr, flush=True)
        return True

    GLib.io_add_watch(GLib.IOChannel.unix_new(0), GLib.PRIORITY_DEFAULT,
                      GLib.IO_IN | GLib.IO_HUP | GLib.IO_ERR, on_stdin)
    Gtk.main()


if __name__ == "__main__":
    main()
