from manim import *
import numpy as np

# Manim Community Edition
# Render examples:
#   manim -pql pareto.py Scene1_LagrangianLevelSets
#   manim -pql pareto.py Scene2_TangentXStar
#   manim -pql pareto.py Scene25_ConstructG
#   manim -pql pareto.py Scene3_OverlayGTrace
#   manim -pql pareto.py Scene4_PrimalDualSummary

# ----------------------------
# Helpers (shared geometry)
# ----------------------------

def tradeoff_curve_func(t):
    # v in [-2.8, 2.8]
    v = 2.8 * (2 * t - 1)

    # nonconvex / asymmetric example
    u = (
        2.6
        + 0.85 * np.cos(1.35 * v)      # non-convex wiggle
        + 0.35 * np.exp(-0.55 * v)     # asymmetry
    )

    # Convex example 1
    # u = (
    #     0.18 * (v**2)
    #     + 0.02 * (v**4)
    #     + 0.65 * np.exp(-0.5 * v)
    #     + 0.35
    # )

    # Convex example 2
    # u = (
    #     0.18 * (v**2)
    #     + 0.02 * (v**4)
    #     + 0.65 * np.exp(1.5 * v)
    #     + 0.35
    # )

    return v, u

def make_tradeoff_curve(axes, color=BLACK):
    ts = np.linspace(0, 1, 600)  # denser sampling helps the drawn curve look smooth
    pts = [axes.c2p(*tradeoff_curve_func(t)) for t in ts]
    return VMobject(color=color, stroke_width=5).set_points_smoothly(pts)

def level_line_through_point(axes, p, lam, length=12, color=YELLOW, stroke_width=4):
    """
    Level sets of u + lambda v = const are lines in (v,u):
      u = const - lambda v  => slope du/dv = -lambda
    """
    slope = -lam
    dir_axes = np.array([1.0, slope])

    a = axes.c2p(0, 0)
    b = axes.c2p(dir_axes[0], dir_axes[1])
    dir_scene = b - a
    dir_scene = dir_scene / np.linalg.norm(dir_scene)

    start = p - (length / 2) * dir_scene
    end = p + (length / 2) * dir_scene
    return Line(start, end, color=color, stroke_width=stroke_width)

# ---------------------------------------------------------
# NEW: Stable dual selection (removes g(lambda) "wiggles")
# ---------------------------------------------------------

def precompute_tradeoff_samples(N=12000):
    ts = np.linspace(0.0, 1.0, N)
    v = np.zeros(N)
    u = np.zeros(N)
    for i, t in enumerate(ts):
        vv, uu = tradeoff_curve_func(t)
        v[i] = vv
        u[i] = uu
    return ts, v, u

def argmin_with_continuation(vals, prev_idx=None, tie_tol=1e-10):
    """
    Approx argmin with tie-breaking: pick minimizer closest to prev_idx
    (continuation) to avoid jumping between multiple near-minimizers.
    """
    m = np.min(vals)
    idxs = np.where(vals <= m + tie_tol)[0]
    if len(idxs) == 1 or prev_idx is None:
        return int(idxs[len(idxs) // 2])
    return int(idxs[np.argmin(np.abs(idxs - prev_idx))])

def make_g_oracle(N=12000, tie_tol=1e-9):
    """
    Returns g_of_lam(lam, prev_idx=None) -> (idx, t, v, u, gval)
    computed by dense sampling: g(lam)=min_t u(t)+lam*v(t)
    plus continuation for smooth animations.
    """
    ts, v_arr, u_arr = precompute_tradeoff_samples(N=N)

    def g_of_lam(lam, prev_idx=None):
        vals = u_arr + lam * v_arr
        idx = argmin_with_continuation(vals, prev_idx=prev_idx, tie_tol=tie_tol)
        t = ts[idx]
        v = v_arr[idx]
        u = u_arr[idx]
        return idx, t, v, u, (u + lam * v)

    return g_of_lam

# ----------------------------
# SCENE 1
# 1) Write Lagrangian + draw level sets of u + λ v
# ----------------------------
class Scene1_LagrangianLevelSets(Scene):
    def construct(self):
        title = MathTex(r"L(x,\lambda)=f_0(x)+\lambda f_1(x)", font_size=60)
        title.to_edge(UP)

        axes = Axes(
            x_range=[-3.2, 3.2, 1],
            y_range=[-0.5, 7.0, 1],
            x_length=8.2,
            y_length=5.0,
            tips=True,
        )
        axes.move_to(DOWN * 0.35)

        xlab = axes.get_x_axis_label(MathTex("f_1(x)")).scale(0.95)
        ylab = axes.get_y_axis_label(MathTex("f_0(x)")).scale(0.95)

        curve = make_tradeoff_curve(axes, color=WHITE).set_stroke(width=6).set_z_index(5)

        self.play(Write(title))
        self.play(Create(axes), FadeIn(xlab), FadeIn(ylab))
        self.play(Create(curve))

        # pick a lambda, pick x* by minimizing u + lambda v (stable)
        lam = 1.1
        g_of_lam = make_g_oracle(N=12000, tie_tol=1e-9)
        _, t_star, v_star, u_star, _ = g_of_lam(lam, prev_idx=None)
        p_star = axes.c2p(v_star, u_star)

        anchor_dot = Dot(p_star, radius=0.07, color=RED).set_z_index(10)

        const_lines = VGroup()
        for sh in np.linspace(-2.0, 2.0, 5):
            p = p_star + sh * UP * 0.95
            line = level_line_through_point(
                axes, p, lam, length=14, color=YELLOW, stroke_width=4
            ).set_z_index(1)
            const_lines.add(line)

        note = MathTex(
            r"\text{level sets of } f_0(x)+\lambda f_1(x)",
            font_size=34,
            color=YELLOW,
        )
        note.next_to(ylab, LEFT, buff=0.6).shift(UP * 0.15)

        slope_note = MathTex(
            r"\text{slope}=-\lambda",
            font_size=32,
            color=YELLOW,
        )
        slope_note.next_to(note, DOWN, buff=0.12).align_to(note, LEFT)

        tangent_line = level_line_through_point(
            axes, p_star, lam, length=14, color=YELLOW, stroke_width=7
        ).set_z_index(3)

        xstar_dot = Dot(p_star, radius=0.07, color=WHITE).set_z_index(10)
        xstar_lab = MathTex(r"x^*", font_size=38, color=WHITE).next_to(
            xstar_dot, UP + RIGHT, buff=0.12
        )

        self.play(LaggedStart(*[Create(l) for l in const_lines], lag_ratio=0.12), run_time=1.0)
        self.play(Create(tangent_line), FadeIn(xstar_dot), Write(xstar_lab), run_time=0.8)
        self.play(FadeIn(anchor_dot), run_time=0.3)
        self.play(FadeIn(note), FadeIn(slope_note), run_time=0.6)
        self.wait(0.6)

# ----------------------------
# SCENE 2
# 2) Mark tangent point as x* and fade out non-tangent lines
# ----------------------------
class Scene2_TangentXStar(Scene):
    def construct(self):
        axes = Axes(
            x_range=[-3.2, 3.2, 1],
            y_range=[-0.5, 7.0, 1],
            x_length=8.2,
            y_length=5.0,
            tips=True,
        )
        axes.move_to(DOWN * 0.35)

        xlab = axes.get_x_axis_label(MathTex("f_1(x)")).scale(0.95)
        ylab = axes.get_y_axis_label(MathTex("f_0(x)")).scale(0.95)
        curve = make_tradeoff_curve(axes, color=WHITE).set_stroke(width=6).set_z_index(5)

        lam = 1.1
        g_of_lam = make_g_oracle(N=12000, tie_tol=1e-9)
        _, t_star, v_star, u_star, _ = g_of_lam(lam, prev_idx=None)
        p_star = axes.c2p(v_star, u_star)

        const_lines = VGroup()
        for sh in np.linspace(-2.0, 2.0, 5):
            p = p_star + sh * UP * 0.95
            const_lines.add(
                level_line_through_point(axes, p, lam, length=14, color=YELLOW, stroke_width=4)
                .set_z_index(1)
            )

        mid = len(const_lines) // 2
        tangent_line = level_line_through_point(
            axes, p_star, lam, length=14, color=YELLOW, stroke_width=7
        ).set_z_index(3)
        const_lines[mid].become(tangent_line)

        xstar_dot = Dot(p_star, radius=0.07, color=WHITE).set_z_index(10)
        xstar_lab = MathTex(r"x^*", font_size=40, color=WHITE).next_to(
            xstar_dot, UP + RIGHT, buff=0.15
        )

        self.add(axes, xlab, ylab, curve, const_lines, xstar_dot, xstar_lab)

        others = VGroup(*[l for i, l in enumerate(const_lines) if i != mid])
        self.play(FadeOut(others), run_time=0.45)

        argmin_text = MathTex(
            r"x^* \;=\; \arg\min_x\{\,f_0(x)+\lambda f_1(x)\,\}",
            font_size=34,
            color=YELLOW,
        )
        argmin_text.next_to(ylab, LEFT, buff=0.6).shift(UP * 0.15)

        self.play(FadeIn(argmin_text), run_time=0.5)
        self.wait(0.6)

# ----------------------------
# SCENE 2.5
# 2.5) From x*: draw f0(x*) and move down by λ f1 to get g(λ)
# ----------------------------
class Scene25_ConstructG(Scene):
    def construct(self):
        axes = Axes(
            x_range=[-3.2, 3.2, 1],
            y_range=[-0.5, 7.0, 1],
            x_length=8.2,
            y_length=5.0,
            tips=True,
        )
        axes.move_to(DOWN * 0.35)

        xlab = axes.get_x_axis_label(MathTex("f_1(x)")).scale(0.95)
        ylab = axes.get_y_axis_label(MathTex("f_0(x)")).scale(0.95)
        curve = make_tradeoff_curve(axes, color=WHITE).set_stroke(width=6)

        lam = 1.1
        g_of_lam = make_g_oracle(N=12000, tie_tol=1e-9)
        _, t_star, v_star, u_star, _ = g_of_lam(lam, prev_idx=None)
        p_star = axes.c2p(v_star, u_star)

        tangent_line = level_line_through_point(
            axes, p_star, lam, length=14, color=YELLOW, stroke_width=7
        )

        xstar_dot = Dot(p_star, radius=0.07, color=WHITE)
        xstar_lab = MathTex(r"x^*", font_size=40).next_to(
            xstar_dot, UP + RIGHT, buff=0.15
        )

        self.add(axes, xlab, ylab, curve, tangent_line, xstar_dot, xstar_lab)

        origin = axes.c2p(v_star, 0)
        p_f0 = axes.c2p(0, u_star)

        f0_arrow = Arrow(
            origin, p_star,
            buff=0,
            color=WHITE,
            stroke_width=5,
            max_tip_length_to_length_ratio=0.12
        )
        f0_label = MathTex(r"f_0(x^*)", font_size=34)
        f0_label.next_to(f0_arrow, LEFT, buff=0.18)

        self.play(GrowArrow(f0_arrow), FadeIn(f0_label), run_time=0.6)

        dashed = DashedLine(
            p_star, p_f0,
            dash_length=0.12,
            color=WHITE,
            stroke_width=2.5
        )
        self.play(Create(dashed), run_time=0.4)

        g_val = u_star + lam * v_star
        p_g = axes.c2p(0, g_val)

        drop_arrow = Arrow(
            p_f0, p_g,
            buff=0,
            color=BLUE,
            stroke_width=5,
            max_tip_length_to_length_ratio=0.12
        )

        lamf1_label = MathTex(r"\lambda f_1(x^*)", font_size=32, color=BLUE)
        lamf1_label.next_to(drop_arrow, RIGHT, buff=0.18)

        g_label = MathTex(r"g(\lambda)", font_size=36, color=RED)
        g_label.next_to(p_g, LEFT, buff=0.18)

        g_dot = Dot(p_g, radius=0.07, color=RED)

        self.play(GrowArrow(drop_arrow), FadeIn(lamf1_label), run_time=0.6)
        self.play(FadeIn(g_dot), run_time=0.3)
        self.play(FadeIn(g_label), run_time=0.3)

        self.wait(0.6)

# ----------------------------
# SCENE 3
# 3) Overlay plot of g(λ), fade-in trace, move around for values of λ
# ----------------------------
class Scene3_OverlayGTrace(Scene):
    def construct(self):
        lam_min, lam_max = 0.0, 2.6

        # Left: (f1, f0)
        axes = Axes(
            x_range=[-3.2, 3.2, 1],
            y_range=[-2.5, 7.0, 1],
            x_length=6.9,
            y_length=5.0,
            tips=True,
        )
        axes.move_to(LEFT * 3.15 + DOWN * 0.35)

        xlab = MathTex("f_1(x)").scale(0.95)
        xlab.next_to(axes.x_axis, DOWN, buff=0.35)
        xlab.shift(RIGHT * 2.5)
        xlab.shift(UP * .8)
        ylab = axes.get_y_axis_label(MathTex("f_0(x)")).scale(0.95)

        curve = make_tradeoff_curve(axes, color=WHITE).set_stroke(width=6).set_z_index(5)

        # Right: (lambda, g(lambda))
        gaxes = Axes(
            x_range=[lam_min, lam_max, 0.5],
            y_range=[-2.5, 7.0, 1],
            x_length=6.0,
            y_length=5.0,
            tips=True,
        )
        gaxes.move_to(RIGHT * 3.3 + DOWN * 0.35)

        glabx = gaxes.get_x_axis_label(MathTex(r"\lambda")).scale(0.95)
        glaby = gaxes.get_y_axis_label(MathTex(r"g(\lambda)")).scale(0.95)

        # Stable oracle for g(lambda) + continuation
        g_of_lam = make_g_oracle(N=12000, tie_tol=1e-9)

        # Precompute g-curve with continuation across lambda
        lam_samples = np.linspace(lam_min + 1e-3, lam_max, 220)
        g_pts, g_vals = [], []

        prev_idx = None
        for L in lam_samples:
            prev_idx, _, _, _, gval = g_of_lam(L, prev_idx=prev_idx)
            g_vals.append(gval)
            g_pts.append(gaxes.c2p(L, gval))

        lam_star = float(lam_samples[int(np.argmax(g_vals))])

        # Use corners to avoid spline overshoot wiggles
        g_curve = VMobject(color=RED, stroke_width=5).set_points_as_corners(g_pts).set_z_index(3)

        lam_tracker = ValueTracker(1.1)

        connector = Line(ORIGIN, ORIGIN, stroke_width=2, color=WHITE).set_z_index(1)

        # stateful continuation inside updaters
        prev_idx_state = {"idx": None}

        def g_at_tracker():
            L = lam_tracker.get_value()
            prev_idx_state["idx"], t, v, u, gval = g_of_lam(L, prev_idx=prev_idx_state["idx"])
            return t, v, u, gval

        def upd_connector(m):
            _, _, _, gval = g_at_tracker()
            L = lam_tracker.get_value()
            p_left = axes.c2p(0, gval)
            p_right = gaxes.c2p(L, gval)
            m.put_start_and_end_on(p_left, p_right)

        connector.add_updater(upd_connector)

        xdot = Dot(radius=0.07, color=WHITE).set_z_index(10)
        xlab_star = MathTex(r"x^*", font_size=40, color=WHITE).set_z_index(10)
        tangent_line = Line(ORIGIN, ORIGIN, color=YELLOW, stroke_width=7).set_z_index(4)
        intercept_dot = Dot(radius=0.07, color=RED).set_z_index(10)
        gdot = Dot(radius=0.07, color=RED).set_z_index(10)

        def upd_left(m):
            _, v, u, _ = g_at_tracker()
            m.move_to(axes.c2p(v, u))

        def upd_left_intercept(m):
            _, _, _, gval = g_at_tracker()
            m.move_to(axes.c2p(0, gval))

        def upd_left_label(m):
            m.next_to(xdot, UP + RIGHT, buff=0.15)

        def upd_tangent(m):
            _, v, u, _ = g_at_tracker()
            p = axes.c2p(v, u)
            L = lam_tracker.get_value()
            m.become(level_line_through_point(axes, p, L, length=14, color=YELLOW, stroke_width=7).set_z_index(4))

        def upd_gdot(m):
            _, _, _, gval = g_at_tracker()
            L = lam_tracker.get_value()
            m.move_to(gaxes.c2p(L, gval))

        xdot.add_updater(upd_left)
        xlab_star.add_updater(upd_left_label)
        tangent_line.add_updater(upd_tangent)
        gdot.add_updater(upd_gdot)
        intercept_dot.add_updater(upd_left_intercept)

        self.add(axes, xlab, ylab, curve)
        self.add(gaxes, glabx, glaby)

        self.play(Create(g_curve), run_time=0.9)

        self.add(connector)
        self.add(tangent_line, xdot, xlab_star, gdot, intercept_dot)

        self.play(lam_tracker.animate.set_value(0.3), run_time=1.0)
        self.play(lam_tracker.animate.set_value(2.4), run_time=1.4)
        self.play(lam_tracker.animate.set_value(lam_star), run_time=1.0)

        # Mark lambda*
        # (use the same oracle to get g(lam_star) consistently)
        idx_tmp = None
        idx_tmp, _, _, _, g_star = g_of_lam(lam_star, prev_idx=idx_tmp)

        lam_star_dot = Dot(gaxes.c2p(lam_star, g_star), radius=0.07, color=YELLOW).set_z_index(12)
        lam_star_lab = MathTex(r"\lambda^*", font_size=36, color=YELLOW).next_to(lam_star_dot, UP, buff=0.15)
        self.play(FadeIn(lam_star_dot), FadeIn(lam_star_lab), run_time=0.4)

        # Clean up updaters
        xdot.clear_updaters()
        xlab_star.clear_updaters()
        tangent_line.clear_updaters()
        gdot.clear_updaters()
        intercept_dot.clear_updaters()
        connector.clear_updaters()

        self.wait(0.6)

# ----------------------------
# SCENE 4
# 4) Show dual optimal point, primal optimal point, + key info (KKT)
# ----------------------------
class Scene4_PrimalDualSummary(Scene):
    def construct(self):
        lam_min, lam_max = 0.0, 2.6

        axes = Axes(
            x_range=[-3.2, 3.2, 1],
            y_range=[-2.5, 7.0, 1],
            x_length=6.9,
            y_length=5.0,
            tips=True,
        ).move_to(LEFT * 3.15 + DOWN * 0.35)

        xlab = MathTex("f_1(x)").scale(0.95)
        xlab.next_to(axes.x_axis, DOWN, buff=0.35)
        xlab.shift(RIGHT * 2.5)
        xlab.shift(UP * .4)
        ylab = axes.get_y_axis_label(MathTex("f_0(x)")).scale(0.95)

        curve = make_tradeoff_curve(axes, color=WHITE).set_stroke(width=6).set_z_index(5)

        gaxes = Axes(
            x_range=[lam_min, lam_max, 0.5],
            y_range=[-2.5, 7.0, 1],
            x_length=6.0,
            y_length=5.0,
            tips=True,
        ).move_to(RIGHT * 3.3 + DOWN * 0.35)

        glabx = gaxes.get_x_axis_label(MathTex(r"\lambda")).scale(0.95)
        glaby = MathTex(r"g(\lambda)").scale(0.95)
        glaby.next_to(gaxes.y_axis, LEFT, buff=0.35)
        glaby.shift(UP * 2.8)
        glaby.shift(RIGHT * .5)

        # Stable oracle
        g_of_lam = make_g_oracle(N=12000, tie_tol=1e-9)

        # Precompute g curve + lambda*
        lam_samples = np.linspace(lam_min + 1e-3, lam_max, 260)
        g_vals, g_pts = [], []

        prev_idx = None
        for L in lam_samples:
            prev_idx, _, _, _, gval = g_of_lam(L, prev_idx=prev_idx)
            g_vals.append(gval)
            g_pts.append(gaxes.c2p(L, gval))

        lam_star = float(lam_samples[int(np.argmax(g_vals))])

        # Evaluate at lambda* (consistent)
        idx = None
        idx, _, v_star, u_star, g_star = g_of_lam(lam_star, prev_idx=idx)
        p_star = axes.c2p(v_star, u_star)

        gcurve = VMobject(color=RED, stroke_width=5).set_points_as_corners(g_pts).set_z_index(3)

        self.add(axes, xlab, ylab, curve)
        self.add(gaxes, glabx, glaby, gcurve)

        dual_dot = Dot(gaxes.c2p(lam_star, g_star), radius=0.075, color=YELLOW).set_z_index(12)
        dual_lab = MathTex(r"(\lambda^*,\, g(\lambda^*))", font_size=32, color=YELLOW)
        dual_lab.next_to(dual_dot, UP + 0.5 * RIGHT, buff=0.15)
        self.add(dual_dot, dual_lab)

        # Primal feasible optimum (v <= 0)
        ts = np.linspace(0.0, 1.0, 16000)
        best = None
        for t in ts:
            v, u = tradeoff_curve_func(t)
            if v <= 1e-6:
                if best is None or u < best[2]:
                    best = (t, v, u)
        _, v_p, u_p = best

        p_primal_opt = axes.c2p(v_p, u_p)
        primal_opt_dot = Dot(p_primal_opt, radius=0.075, color=GREEN).set_z_index(12)
        primal_opt_lab = MathTex(r"x_p^*", font_size=40, color=GREEN).next_to(primal_opt_dot, UP + LEFT, buff=0.15)
        self.add(primal_opt_dot, primal_opt_lab)

        connector = DashedLine(
            p_primal_opt,
            gaxes.c2p(lam_star, g_star),
            dash_length=0.12,
            color=WHITE,
            stroke_width=2.5
        ).set_z_index(2)
        self.add(connector)

        tol = 5e-2
        f1_xstar = 0.0 if abs(v_star) <= tol else v_star
        lam_star_disp = 0.0 if abs(lam_star) <= tol else lam_star
        cs_val = lam_star_disp * f1_xstar

        gap_val_raw = u_p - g_star
        gap_val = 0.0 if abs(gap_val_raw) <= tol else gap_val_raw
        strong_duality = (gap_val == 0.0)
        comp_slackness = (cs_val == 0.0)

        lam_num = DecimalNumber(lam_star_disp, num_decimal_places=3, font_size=30, color=YELLOW)
        f1_num = DecimalNumber(f1_xstar, num_decimal_places=3, font_size=30, color=WHITE)
        cs_num = DecimalNumber(cs_val, num_decimal_places=3, font_size=30, color=WHITE)
        gap_num = DecimalNumber(gap_val, num_decimal_places=3, font_size=30, color=WHITE)

        line1 = VGroup(MathTex(r"\lambda^* =", font_size=30), lam_num).arrange(RIGHT, buff=0.15)
        line2 = VGroup(MathTex(r"f_1(x^*) =", font_size=30), f1_num).arrange(RIGHT, buff=0.15)
        line3 = VGroup(
            MathTex(r"\lambda^* f_1(x^*) =", font_size=30),
            cs_num,
            MathTex(r"\;\Rightarrow\;\text{comp. slackness holds}" if comp_slackness else
                     r"\;\Rightarrow\;\text{(comp. slackness fails)}"
                    , font_size=30, 
                    color=GREEN if comp_slackness else YELLOW,
                    ),
        ).arrange(RIGHT, buff=0.15)
        line4 = VGroup(
            MathTex(r"f_0(x_p^*)-g(\lambda^*) =", font_size=30),
            gap_num,
            MathTex(
                r"\;\Rightarrow\;\text{strong duality holds}" if strong_duality else
                r"\;\Rightarrow\;\text{(duality gap exists)}",
                font_size=30,
                color=GREEN if strong_duality else YELLOW,
            ),
        ).arrange(RIGHT, buff=0.15)

        panel = VGroup(
            Text("KKT / Duality check", font_size=30, weight=BOLD),
            line1, line2, line3, line4
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)

        panel_box = SurroundingRectangle(panel, buff=0.25, corner_radius=0.2, color=WHITE, stroke_width=2)
        panel_group = VGroup(panel_box, panel).scale(0.88).to_edge(RIGHT, buff=0.35).shift(UP * 2.0)

        self.add(panel_group)
        self.wait(1.2)
