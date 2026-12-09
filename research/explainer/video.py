"""Explainer video for Directions 1-5 (Manim Community v0.22).

Render all scenes and join them:  bash render_video.sh   ->  research/explainer/explainer.mp4
Silent video with on-screen captions. Numbers come from research/d*/RESULTS.md (held-out results).
"""
from manim import *

BG = "#191919"
TXT = "#efefef"
MUTED = "#9c9c9c"
BRAKE = "#338ced"     # brake = blue (same as the HTML explainer)
VALUE = "#e76624"     # value head = orange
GOOD = "#0aac23"
BAD = "#eb6263"
GRID = "#3a3a3a"
FONT = "DejaVu Sans"

config.background_color = BG


def T(s, size=30, color=TXT, weight=NORMAL):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


def caption(scene, s, wait=2.5):
    """bottom caption, replaces the previous one"""
    c = T(s, 26, TXT).to_edge(DOWN, buff=0.45)
    if c.width > 12.8:
        c.scale_to_fit_width(12.8)
    old = getattr(scene, "_cap", None)
    if old is not None:
        scene.play(FadeOut(old, run_time=0.3), FadeIn(c, run_time=0.4))
    else:
        scene.play(FadeIn(c, run_time=0.4))
    scene._cap = c
    scene.wait(wait)
    return c


def header(scene, kicker, title):
    k = T(kicker.upper(), 20, MUTED).to_corner(UL, buff=0.5)
    t = T(title, 38, TXT, BOLD).next_to(k, DOWN, aligned_edge=LEFT, buff=0.15)
    scene.play(FadeIn(k), Write(t, run_time=0.8))
    return VGroup(k, t)


def clear(scene):
    scene.play(*[FadeOut(m) for m in scene.mobjects], run_time=0.6)
    scene._cap = None


def hbars(rows, maxv=1.0, width=7.0, fmt="{:.2f}", unit="", bar_h=0.32, gap=0.12, group_gap=0.35, ref=None):
    """rows: [(group label, [(value, color)])]. Returns (VGroup, list of bar rects, list of value labels, ref line)."""
    g = VGroup(); bars = []; labels = []
    y = 0
    for glab, items in rows:
        gl = T(glab, 24, TXT).move_to([0, y, 0], aligned_edge=LEFT)
        g.add(gl); y -= 0.38
        for v, col in items:
            w = max(0.02, v / maxv * width)
            r = Rectangle(width=w, height=bar_h, fill_color=col, fill_opacity=1, stroke_width=0)
            r.move_to([w / 2, y, 0])
            lab = T(fmt.format(v) + unit, 22, TXT).move_to([w + 0.15, y, 0], aligned_edge=LEFT)
            g.add(r, lab); bars.append(r); labels.append(lab)
            y -= bar_h + gap
        y -= group_gap
    refl = None
    if ref is not None:
        refl = DashedLine([ref / maxv * width, 0.2, 0], [ref / maxv * width, y + group_gap, 0], color=MUTED, dash_length=0.08)
        g.add(refl)
    return g, bars, labels, refl


def grow(bars, labels, run_time=1.2):
    anims = []
    for b, l in zip(bars, labels):
        anims.append(GrowFromEdge(b, LEFT))
        anims.append(FadeIn(l))
    return AnimationGroup(*anims, lag_ratio=0.08, run_time=run_time)


def legend(items):
    g = VGroup()
    for lab, col in items:
        g.add(VGroup(Square(0.22, fill_color=col, fill_opacity=1, stroke_width=0), T(lab, 22, MUTED)).arrange(RIGHT, buff=0.15))
    return g.arrange(RIGHT, buff=0.6)


# ---------------------------------------------------------------------------------------------
class S01Title(Scene):
    def construct(self):
        t = T("The brake inside Leela", 60, TXT, BOLD)
        s = T("How a chess AI talks itself out of brilliant moves,\nwhy it is usually right to, and where that habit comes from",
              28, MUTED).next_to(t, DOWN, buff=0.5)
        k = T("RESEARCH EXPLAINER · DIRECTIONS 1–5", 20, MUTED).next_to(t, UP, buff=0.6)
        self.play(FadeIn(k), Write(t), run_time=1.5)
        self.play(FadeIn(s, shift=UP * 0.2))
        self.wait(3)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S02HowLeelaThinks(Scene):
    def construct(self):
        header(self, "The basics", "How Leela picks a move")
        board = VGroup(*[Square(0.22, fill_color="#b58863" if (i + j) % 2 else "#f0d9b5", fill_opacity=1, stroke_width=0)
                         .move_to([j * 0.22, -i * 0.22, 0]) for i in range(8) for j in range(8)])
        board.move_to([-5.6, 0.2, 0])
        bl = T("position", 20, MUTED).next_to(board, DOWN, buff=0.2)
        layers = VGroup(*[RoundedRectangle(corner_radius=0.06, width=0.42, height=2.2, fill_color="#2f2f2f", fill_opacity=1,
                                           stroke_color=GRID, stroke_width=1.5) for _ in range(15)]).arrange(RIGHT, buff=0.1)
        layers.move_to([0.2, 0.2, 0])
        nums = VGroup(*[T(str(i), 14, MUTED).next_to(layers[i], DOWN, buff=0.1) for i in range(15)])
        ll = T("15 layers", 22, MUTED).next_to(nums, DOWN, buff=0.15)
        pol = RoundedRectangle(corner_radius=0.1, width=2.2, height=0.7, fill_color=BRAKE, fill_opacity=0.25, stroke_color=BRAKE).move_to([5.4, 0.9, 0])
        val = RoundedRectangle(corner_radius=0.1, width=2.2, height=0.7, fill_color=VALUE, fill_opacity=0.25, stroke_color=VALUE).move_to([5.4, -0.5, 0])
        polt = T("policy head", 22).move_to(pol); valt = T("value head", 22).move_to(val)
        pold = T("which moves look good?", 17, MUTED).next_to(pol, UP, buff=0.1)
        vald = T("who is winning?", 17, MUTED).next_to(val, DOWN, buff=0.1)
        a0 = Arrow(board.get_right(), layers.get_left(), buff=0.15, color=MUTED, stroke_width=3)
        a1 = Arrow(layers.get_right(), pol.get_left(), buff=0.1, color=MUTED, stroke_width=3)
        a2 = Arrow(layers.get_right(), val.get_left(), buff=0.1, color=MUTED, stroke_width=3)
        self.play(FadeIn(board), FadeIn(bl))
        self.play(GrowArrow(a0), LaggedStart(*[FadeIn(l) for l in layers], lag_ratio=0.05), FadeIn(nums), FadeIn(ll))
        caption(self, "Leela passes the position through 15 layers of computation.", 2)
        self.play(GrowArrow(a1), GrowArrow(a2), FadeIn(pol), FadeIn(val), Write(polt), Write(valt), FadeIn(pold), FadeIn(vald))
        caption(self, "Two heads read the result: the policy scores moves, the value head judges the position.", 3)

        # the last layer's FFN
        hl = SurroundingRectangle(layers[14], color=BRAKE, buff=0.06)
        ffn = T("layer 14 contains ~1,000 small units\n(“neurons”) in its FFN", 20, BRAKE).next_to(layers, UP, buff=0.5).shift(RIGHT * 2)
        self.play(Create(hl), FadeIn(ffn))
        caption(self, "Each layer has a bank of about 1,000 small units we call neurons.", 2.5)
        self.play(FadeOut(hl), FadeOut(ffn))

        # logit lens: right at layer 13, wrong at the output
        lens = Arrow(layers[13].get_top() + UP * 0.9, layers[13].get_top(), buff=0.05, color=GOOD)
        lt = T("read one layer early:\nthe RIGHT move ✓", 20, GOOD).next_to(lens, UP, buff=0.1).shift(LEFT * 1.4)
        out = T("final answer:\na WRONG move ✗", 20, BAD).next_to(pol, UP, buff=0.15)
        self.play(GrowArrow(lens), FadeIn(lt))
        caption(self, "A trick (the “logit lens”) lets us read the move the network would pick one layer early.", 2.5)
        self.play(FadeIn(out), FadeOut(pold))
        caption(self, "In many puzzles the answer is right one layer early, then lost at the last step.", 2.5)
        caption(self, "These are “forgotten puzzles”. Our question: what does the forgetting, and is it a mistake?", 3.5)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S03FindTheBrake(Scene):
    def construct(self):
        header(self, "Direction 1", "Finding the brake")
        dots = VGroup(*[Dot(radius=0.05, color="#555555") for _ in range(1024)]).arrange_in_grid(32, 32, buff=0.07)
        dots.scale_to_fit_height(3.9).move_to([-3.3, -0.35, 0])
        dl = T("1,024 neurons in the last layer", 20, MUTED).next_to(dots, UP, buff=0.2)
        self.play(FadeIn(dots, lag_ratio=0.001, run_time=1.2), FadeIn(dl))
        caption(self, "We ranked every last-layer neuron by how hard it pushes the right move down.", 2)
        import random
        random.seed(3)
        idx = random.sample(range(1024), 30)
        brake = VGroup(*[dots[i] for i in idx])
        self.play(*[d.animate.set_color(BRAKE).scale(1.8) for d in brake], run_time=1)
        bl = T("the top 30", 22, BRAKE).next_to(dots, DOWN, buff=0.2)
        self.play(FadeIn(bl))
        caption(self, "Then we switched off the top 30, and compared with switching off 30 random ones.", 2.5)

        rows = [("forgotten puzzles brought back", [(75, BRAKE), (2, MUTED)]),
                ("solved puzzles broken", [(0.0, BRAKE)])]
        g, bars, labels, _ = hbars(rows, maxv=100, width=4.2, fmt="{:.0f}", unit="%")
        g.move_to([3.4, 0.3, 0])
        lg = legend([("top-30 brake", BRAKE), ("30 random", MUTED)]).next_to(g, UP, buff=0.4)
        self.play(FadeIn(g[0]), FadeIn(g[5]), FadeIn(lg))
        self.play(grow(bars, labels))
        caption(self, "Switching off just 30 of 1,024 neurons brings back 75% of forgotten moves and breaks nothing.", 3)
        caption(self, "We call these 30 neurons the brake. The paper's own fix worked mainly by silencing them.", 3)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S04OneSquare(Scene):
    def construct(self):
        header(self, "Direction 1", "What the brake reacts to")
        s = 0.62
        board = VGroup(*[Square(s, fill_color="#b58863" if (i + j) % 2 else "#f0d9b5", fill_opacity=1, stroke_width=0)
                         .move_to([j * s, -i * s, 0]) for i in range(8) for j in range(8)])
        board.move_to([-3.2, -0.5, 0])
        sq = lambda c, r: board[(7 - r) * 8 + c].get_center()
        rook = T("♖", 40, "#ffffff").move_to(sq(3, 0)).set_stroke("#000000", 1.5, background=True)
        enemy = T("♟", 36, "#000000").move_to(sq(3, 6))
        ek = T("♚", 38, "#000000").move_to(sq(6, 7))
        guard = T("♞", 36, "#000000").move_to(sq(5, 5))
        self.play(FadeIn(board), FadeIn(rook), FadeIn(enemy), FadeIn(ek), FadeIn(guard))
        tgt = Square(s, stroke_color=BAD, stroke_width=6).move_to(sq(3, 6))
        mv = Arrow(sq(3, 0), sq(3, 6), buff=0.25, color=TXT, stroke_width=6)
        self.play(GrowArrow(mv), Create(tgt))
        caption(self, "A rook captures on a square the opponent guards: a sacrifice.", 2.5)

        brake = T("BRAKE\n“sacrifices like this\nusually fail”", 22, BRAKE).move_to([2.6, 1.3, 0])
        look = T("LOOK-AHEAD\n“it works a few\nmoves later”", 22, GOOD).move_to([2.6, -2.0, 0])
        ab = Arrow(brake.get_left(), tgt.get_right(), buff=0.15, color=BRAKE, stroke_width=5)
        al = Arrow(look.get_left(), tgt.get_right(), buff=0.15, color=GOOD, stroke_width=5)
        self.play(FadeIn(brake), GrowArrow(ab))
        caption(self, "The brake fires on the target square of our own capture or check, not on the opponent's threats.", 3)
        self.play(FadeIn(look), GrowArrow(al))
        caption(self, "Look-ahead parts of the network write “this works” into the same square.", 2.5)

        # tug of war
        bar = Rectangle(width=4, height=0.3, stroke_color=MUTED).move_to([2.6, -0.35, 0])
        mid = Line(bar.get_top(), bar.get_bottom(), color=TXT)
        knob = Dot(bar.get_center(), radius=0.13, color=TXT)
        self.play(FadeIn(bar), FadeIn(mid), FadeIn(knob))
        self.play(knob.animate.shift(RIGHT * 1.3), run_time=0.8)
        res1 = T("look-ahead wins → puzzle solved", 20, GOOD).next_to(bar, DOWN, buff=0.15)
        self.play(FadeIn(res1)); self.wait(1)
        self.play(knob.animate.shift(LEFT * 2.6), FadeOut(res1), run_time=0.8)
        res2 = T("brake wins → puzzle forgotten", 20, BRAKE).next_to(bar, DOWN, buff=0.15)
        self.play(FadeIn(res2))
        caption(self, "Two independent signals compete on one square. When the brake wins, the puzzle is forgotten.", 3.5)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S05IsItRight(Scene):
    def construct(self):
        header(self, "Direction 1 + 2", "Is the brake right?")
        caption(self, "We scored real sacrifices with Stockfish (good or bad) and asked how well each signal tells them apart.", 2.5)
        rows = [("Engine games", [(0.83, BRAKE), (0.63, VALUE)]),
                ("Human games", [(0.85, BRAKE), (0.49, VALUE)]),
                ("Hard puzzles", [(0.50, BRAKE), (0.93, VALUE)])]
        g, bars, labels, refl = hbars(rows, maxv=1.0, width=7.5, ref=0.5)
        g.scale(0.92).move_to([0.3, -0.55, 0])
        lg = legend([("the brake", BRAKE), ("the value head", VALUE)]).next_to(g, UP, buff=0.25)
        coin = T("coin flip (0.5)", 18, MUTED).next_to(refl, DOWN, buff=0.1)
        self.play(FadeIn(lg), *[FadeIn(m) for m in g if isinstance(m, Text) and m not in labels], Create(refl), FadeIn(coin))
        self.play(grow(bars[:2], labels[:2]))
        caption(self, "In engine games, the brake judges sacrifices better than Leela's own value head.", 2.5)
        self.play(grow(bars[2:4], labels[2:4]))
        caption(self, "Same in human games: the brake is a good judge, the value head a coin flip.", 2.5)
        self.play(grow(bars[4:], labels[4:]))
        caption(self, "On puzzles it flips: the brake is a coin flip, the value head is excellent.", 2.5)
        caption(self, "Puzzles are chosen because the sacrifice looks bad but works, so the brake's experience misleads it.", 3.5)
        caption(self, "So forgetting is not a bug: a specialist trained on real games meets unusual positions.", 3.5)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S06FiveNets(Scene):
    def construct(self):
        header(self, "Direction 1 + 3", "Every network has one")
        rows = [(n, [(a, BRAKE), (r, MUTED)]) for n, a, r in
                [("D1 net", 72, 9), ("BT3", 72, 10), ("T3", 77, 8), ("T1-512", 75, 2), ("T1-256", 71, 9)]]
        g, bars, labels, _ = hbars(rows, maxv=100, width=5.5, fmt="{:.0f}", unit="%", bar_h=0.22, gap=0.06, group_gap=0.12)
        g.scale(0.8).move_to([-2.9, -0.95, 0])
        lg = legend([("its 30 brake neurons off", BRAKE), ("30 random off", MUTED)]).scale(0.85).next_to(g, UP, buff=0.2)
        ttl = T("forgotten moves brought back", 22, MUTED).next_to(lg, UP, buff=0.12)
        self.play(FadeIn(ttl), FadeIn(lg), *[FadeIn(m) for m in g if isinstance(m, Text) and m not in labels])
        self.play(grow(bars, labels, run_time=1.6))
        caption(self, "Five different Leela networks: each has its own 30-neuron brake that works the same way.", 3)

        notes = VGroup(
            T("Do networks share neurons?", 26, TXT, BOLD),
            T("• ~1 in 4 last-layer neurons has a twin\n   in every other network", 22),
            T("• they are bookkeeping: “my knight\n   is on this square”", 22),
            T("• the brake is NOT one of them:\n   each network builds its own", 22, BRAKE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        notes.scale_to_fit_width(5.2).move_to([3.9, -0.4, 0])
        self.play(LaggedStart(*[FadeIn(n, shift=UP * 0.1) for n in notes], lag_ratio=0.5, run_time=2.5))
        caption(self, "Like different species evolving eyes separately: same job, different parts.", 3.5)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S07Origin(Scene):
    def construct(self):
        header(self, "Direction 4", "Where does the brake come from?")
        caption(self, "Test: fine-tune the network on puzzles, where sacrifices usually WORK. Does the brake change?", 3)
        rows = [("original network", [(0.52, BRAKE)]),
                ("0% puzzles in the mix", [(0.64, BRAKE)]),
                ("10% puzzles", [(0.93, BRAKE)]),
                ("30% puzzles", [(0.94, BRAKE)]),
                ("100% puzzles", [(0.94, BRAKE)])]
        g, bars, labels, refl = hbars(rows, maxv=1.0, width=5.0, bar_h=0.26, gap=0.05, group_gap=0.12, ref=0.5)
        g.move_to([-3.0, -0.6, 0])
        t1 = T("brake's skill on puzzle sacrifices", 22, MUTED).next_to(g, UP, buff=0.25)
        self.play(FadeIn(t1), Create(refl), *[FadeIn(m) for m in g if isinstance(m, Text) and m not in labels])
        self.play(grow(bars, labels, run_time=1.6))
        caption(self, "Just 10% puzzles turns the same 30 neurons from blind (0.52) into a good puzzle judge (0.93).", 3)

        rows2 = [("0% puzzles", [(4.5, VALUE)]), ("10% puzzles", [(5.5, VALUE)]), ("30% puzzles", [(6.5, VALUE)]), ("100% puzzles", [(33.3, VALUE)])]
        g2, b2, l2, _ = hbars(rows2, maxv=35, width=4.0, fmt="{:.1f}", unit=" cp", bar_h=0.26, gap=0.05, group_gap=0.12)
        g2.move_to([3.6, -0.5, 0])
        t2 = T("cost in normal games (per position)", 22, MUTED).next_to(g2, UP, buff=0.25)
        self.play(FadeIn(t2), *[FadeIn(m) for m in g2 if isinstance(m, Text) and m not in l2])
        self.play(grow(b2, l2, run_time=1.4))
        caption(self, "Keeping normal games in the mix keeps play almost as good. Only puzzles-only training is costly.", 3.5)
        caption(self, "Three random seeds agree within 0.02. The brake is learned from the training data.", 3)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S08FromScratch(Scene):
    def construct(self):
        header(self, "Direction 4", "Watching it form from scratch")
        caption(self, "Lc0 run 3 restarts from random weights. We followed 14 snapshots as it learned to play.", 3)
        nums = [15, 60, 105, 135, 150, 165, 180, 200, 225, 255, 285, 320, 370, 434]
        enrich = [0.93, 0.92, 1.01, 1.02, 1.02, 0.98, 1.10, 1.11, 1.54, 3.33, 3.37, 3.49, 3.65, 3.72]
        gauc = [0.54, 0.43, 0.51, 0.49, 0.67, 0.72, 0.69, 0.64, 0.50, 0.49, 0.54, 0.58, 0.56, 0.54]
        kw = dict(tips=False, x_length=8.6, y_length=1.75, axis_config={"color": MUTED, "stroke_width": 2})
        ax1 = Axes(x_range=[0, 450, 100], y_range=[0, 4, 1], **kw).move_to([1.4, 1.0, 0])
        ax2 = Axes(x_range=[0, 450, 100], y_range=[0.4, 0.8, 0.1], **kw).move_to([1.4, -1.15, 0])
        ax1.get_y_axis().add_numbers([1, 2, 3, 4], font_size=22); ax2.get_y_axis().add_numbers([0.5, 0.6, 0.7], num_decimal_places=1, font_size=22)
        ax2.get_x_axis().add_numbers([100, 200, 300, 400], font_size=22)
        ax = ax1
        y1 = T("brake aimed at the\nsacrifice square (×)", 18, BRAKE).next_to(ax1, LEFT, buff=0.55)
        y2 = T("skill judging game\nsacrifices (AUC)", 18, VALUE).next_to(ax2, LEFT, buff=0.55)
        xl = T("training progress (snapshot number − 900000)", 17, MUTED).next_to(ax2, DOWN, buff=0.3)
        l1 = ax1.plot_line_graph(nums, enrich, line_color=BRAKE, add_vertex_dots=True, vertex_dot_radius=0.05,
                                 vertex_dot_style={"fill_color": BRAKE}, stroke_width=3)
        l2 = ax2.plot_line_graph(nums, gauc, line_color=VALUE, add_vertex_dots=True, vertex_dot_radius=0.05,
                                 vertex_dot_style={"fill_color": VALUE}, stroke_width=3)
        coin = DashedLine(ax2.c2p(0, 0.5), ax2.c2p(450, 0.5), color=MUTED, dash_length=0.08)
        self.play(Create(ax1), Create(ax2), FadeIn(y1), FadeIn(y2), FadeIn(xl), Create(coin))
        top = ax1.c2p(0, 4)[1] + 0.45; bot = ax2.c2p(0, 0.4)[1]; hh = top - bot; cy = (top + bot) / 2
        x0 = ax1.c2p(0, 0)[0]; z1 = ax1.c2p(120, 0)[0]; z2 = ax1.c2p(212, 0)[0]; x3 = ax1.c2p(450, 0)[0]
        bands = VGroup(
            Rectangle(width=z1 - x0, height=hh, fill_color="#2a2a2a", fill_opacity=0.6, stroke_width=0).move_to([(x0 + z1) / 2, cy, 0]),
            Rectangle(width=z2 - z1, height=hh, fill_color="#20303f", fill_opacity=0.6, stroke_width=0).move_to([(z1 + z2) / 2, cy, 0]),
            Rectangle(width=x3 - z2, height=hh, fill_color="#1c3350", fill_opacity=0.6, stroke_width=0).move_to([(z2 + x3) / 2, cy, 0]),
        )
        for b in bands:
            b.set_z_index(-1)
        labs = VGroup(T("1 · no brake", 18, TXT, BOLD).move_to(bands[0].get_top() + DOWN * 0.22),
                      T("2 · rough veto", 18, TXT, BOLD).move_to(bands[1].get_top() + DOWN * 0.22),
                      T("3 · the real brake", 18, TXT, BOLD).move_to(bands[2].get_top() + DOWN * 0.22))
        self.play(FadeIn(bands[0]), FadeIn(labs[0]))
        self.play(Create(l1), Create(l2), run_time=2.5)
        caption(self, "At random play: no brake, nothing aimed at sacrifices, no judgement (coin flip).", 3)
        self.play(FadeIn(bands[1]), FadeIn(labs[1]))
        caption(self, "Then a rough veto appears: it already judges game sacrifices well, but isn't aimed at one square.", 3.5)
        self.play(FadeIn(bands[2]), FadeIn(labs[2]))
        caption(self, "Then the real brake forms: aimed at the sacrifice square, with its final neurons.", 3)
        caption(self, "It is learned, not built in, and it sharpens in two steps.", 3)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S09WhoDecides(Scene):
    def construct(self):
        header(self, "Direction 5 + fixes", "Who should decide the move?")
        caption(self, "Policy and value head disagree in about 1 of 4 positions. In puzzles the value head is right 97% of the time.", 3.5)
        caption(self, "We found no hidden “referee” signal inside the network. But a simple switch works:", 2.5)
        rule = T("use the value head's move only when it is clearly more confident", 28, VALUE).move_to([0, 1.3, 0])
        self.play(FadeIn(rule, shift=UP * 0.2))
        rows = [("always the policy", [(73.4, BRAKE)]), ("always the value check", [(96.3, VALUE)]), ("value check only when confident", [(96.1, GOOD)])]
        g, bars, labels, _ = hbars(rows, maxv=100, width=5.0, fmt="{:.1f}", unit="%", bar_h=0.3, gap=0.05, group_gap=0.15)
        g.move_to([-2.8, -1.0, 0])
        t1 = T("hard puzzles solved", 22, MUTED).next_to(g, UP, buff=0.2)
        self.play(FadeIn(t1), *[FadeIn(m) for m in g if isinstance(m, Text) and m not in labels])
        self.play(grow(bars, labels))
        costs = VGroup(T("normal-game cost per position", 22, MUTED),
                       T("always value:   3.8 cp worse", 24, BAD),
                       T("confident only: 0.2 cp better", 24, GOOD)).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.6, -1.0, 0])
        self.play(LaggedStart(*[FadeIn(c) for c in costs], lag_ratio=0.4))
        caption(self, "The confident-only switch keeps almost the whole puzzle gain at no cost in normal games.", 4)
        clear(self)


# ---------------------------------------------------------------------------------------------
class S10Takeaways(Scene):
    def construct(self):
        header(self, "Summary", "What we learned")
        pts = [("A brake of ~30 neurons", "makes Leela drop brilliant sacrifices", BRAKE),
               ("Usually right", "a good judge in engine and human games", GOOD),
               ("Blind on puzzles", "where the value head is excellent", VALUE),
               ("In every network", "each built from its own neurons", BRAKE),
               ("Learned from data", "absent at the start; 10% puzzles retrains it", BRAKE),
               ("A cheap fix", "trust the value head when it is confident", GOOD)]
        rows = VGroup(*[VGroup(Dot(radius=0.09, color=c), T(a, 28, TXT, BOLD), T("— " + b, 24, MUTED)).arrange(RIGHT, buff=0.25)
                        for a, b, c in pts]).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([0, -0.4, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.5, run_time=4))
        self.wait(4)
        end = T("Details: research/EXPLAINER.html", 22, MUTED).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(end)); self.wait(2.5)
        clear(self)
