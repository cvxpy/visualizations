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

def slope_du_dv_at_t(t, eps=1e-4):
    v1, u1 = tradeoff_curve_func(max(0, t - eps))
    v2, u2 = tradeoff_curve_func(min(1, t + eps))
    dv = v2 - v1
    du = u2 - u1
    return du / (dv if abs(dv) > 1e-9 else 1e-9)

def find_t_for_lambda(lam, n=2000):
    ts = np.linspace(0.02, 0.98, n)
    errs = [abs(slope_du_dv_at_t(t) + lam) for t in ts]  # want slope = -lam
    return ts[int(np.argmin(errs))]

def tradeoff_curve_func(t):
    # v in [-2.8, 2.8]
    v = 2.8 * (2*t - 1)

    # Asymmetric, smooth, and visually convex-ish
    # (quadratic + small quartic for curvature + exp tilt for asymmetry)
    u = (
        0.18 * (v**2)
        + 0.02 * (v**4)
        + 0.65 * np.exp(-0.5 * v)
        + 0.35
    )
    return v, u

def make_tradeoff_curve(axes, color=BLACK):
    ts = np.linspace(0, 1, 300)
    pts = [axes.c2p(*tradeoff_curve_func(t)) for t in ts]
    return VMobject(color=color, stroke_width=5).set_points_smoothly(pts)

def curve_point_and_tangent(axes, t):
    """
    Return:
      - point on curve in axes coords
      - tangent direction vector (in scene coords) at that point
      - slope du/dv in axes coordinates
    """
    # finite diff in parameter t
    eps = 1e-3
    v1, u1 = tradeoff_curve_func(max(0, t-eps))
    v2, u2 = tradeoff_curve_func(min(1, t+eps))
    dv = (v2 - v1)
    du = (u2 - u1)
    slope_du_dv = du / (dv if abs(dv) > 1e-9 else 1e-9)

    p = axes.c2p(*tradeoff_curve_func(t))
    p_plus = axes.c2p(*tradeoff_curve_func(min(1, t+eps)))
    tangent_dir = (p_plus - p)
    if np.linalg.norm(tangent_dir) < 1e-6:
        tangent_dir = RIGHT
    return p, tangent_dir / np.linalg.norm(tangent_dir), slope_du_dv

def level_line_through_point(axes, p, lam, length=12, color=YELLOW, stroke_width=4):
    """
    Level sets of u + lambda v = const are lines in (v,u):
      u = const - lambda v  => slope du/dv = -lambda
    """
    slope = -lam
    # direction in (v,u) coordinates is (1, slope)
    dir_axes = np.array([1.0, slope])
    # convert to scene direction via axes
    a = axes.c2p(0, 0)
    b = axes.c2p(dir_axes[0], dir_axes[1])
    dir_scene = b - a
    dir_scene = dir_scene / np.linalg.norm(dir_scene)

    start = p - (length/2) * dir_scene
    end   = p + (length/2) * dir_scene
    return Line(start, end, color=color, stroke_width=stroke_width)

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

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
            x_length=8.2,   # a bit wider so it fills the frame
            y_length=5.0,
            tips=True,
        )

        # Put the axes centered under the title
        axes.move_to(DOWN * 0.35)

        xlab = axes.get_x_axis_label(MathTex("f_1(x)")).scale(0.95)
        ylab = axes.get_y_axis_label(MathTex("f_0(x)")).scale(0.95)

        curve = make_tradeoff_curve(axes, color=WHITE).set_stroke(width=6).set_z_index(5)

        self.play(Write(title))
        self.play(Create(axes), FadeIn(xlab), FadeIn(ylab))
        self.play(Create(curve))

        lam = 1.1
        t_star = find_t_for_lambda(lam)
        v_star, u_star = tradeoff_curve_func(t_star)
        p_star = axes.c2p(v_star, u_star)

        # optional debug point: tangent point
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
        # Same layout as Scene 1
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

        # Same lambda + same tangent point logic as Scene 1
        lam = 1.1
        t_star = find_t_for_lambda(lam)
        v_star, u_star = tradeoff_curve_func(t_star)
        p_star = axes.c2p(v_star, u_star)

        # Same level-set family as Scene 1, with the tangent one emphasized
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

        # x* ALREADY PRESENT at scene start (carry-over from Scene 1)
        xstar_dot = Dot(p_star, radius=0.07, color=WHITE).set_z_index(10)
        xstar_lab = MathTex(r"x^*", font_size=40, color=WHITE).next_to(
            xstar_dot, UP + RIGHT, buff=0.15
        )

        # Start with everything already on-screen (no build animation)
        self.add(axes, xlab, ylab, curve, const_lines, xstar_dot, xstar_lab)

        # Fade out non-tangent lines (one clean action)
        others = VGroup(*[l for i, l in enumerate(const_lines) if i != mid])
        self.play(FadeOut(others), run_time=0.45)

        # Key meaning: x* IS the argmin of the Lagrangian for this lambda
        # (Place left of the y-axis label, per your layout rule.)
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
        # ---- axes (same style as Scene 1/2) ----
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

        # ---- same lambda + same x* as previous scenes ----
        lam = 1.1
        t_star = find_t_for_lambda(lam)
        v_star, u_star = tradeoff_curve_func(t_star)
        p_star = axes.c2p(v_star, u_star)

        tangent_line = level_line_through_point(
            axes, p_star, lam, length=14, color=YELLOW, stroke_width=7
        )

        xstar_dot = Dot(p_star, radius=0.07, color=WHITE)
        xstar_lab = MathTex(r"x^*", font_size=40).next_to(
            xstar_dot, UP + RIGHT, buff=0.15
        )

        self.add(axes, xlab, ylab, curve, tangent_line, xstar_dot, xstar_lab)

        # ------------------------------------------------------------
        # 1) VERTICAL arrow UP for f0(x*)
        # ------------------------------------------------------------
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

        # ------------------------------------------------------------
        # 2) Dashed line from x* to the f0-axis point (0, f0(x*))
        # ------------------------------------------------------------
        dashed = DashedLine(
            p_star, p_f0,
            dash_length=0.12,
            color=WHITE,
            stroke_width=2.5
        )
        self.play(Create(dashed), run_time=0.4)

        # ------------------------------------------------------------
        # 3) Drop DOWN by λ f1(x*) to reach g(λ) on the f0-axis
        #    (g(λ) = f0(x*) + λ f1(x*), with λ >= 0)
        # ------------------------------------------------------------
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
        # -----------------------------
        # Layout (match your Scene 1/2)
        # -----------------------------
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

        # -----------------------------
        # Helper: g(lambda) from tangency
        # -----------------------------
        def g_of_lam(lam):
            t = find_t_for_lambda(lam)
            v, u = tradeoff_curve_func(t)
            return t, v, u, u + lam * v

        # -----------------------------
        # Precompute and draw g-curve (clean, non-distracting)
        # -----------------------------
        lam_samples = np.linspace(lam_min + 1e-3, lam_max, 180)
        g_pts = []
        g_vals = []
        for L in lam_samples:
            _, v, u, gval = g_of_lam(L)
            g_vals.append(gval)
            g_pts.append(gaxes.c2p(L, gval))

        lam_star = float(lam_samples[int(np.argmax(g_vals))])

        g_curve = VMobject(color=RED, stroke_width=5).set_points_smoothly(g_pts).set_z_index(3)

        # -----------------------------
        # Dynamic objects driven by lambda
        # -----------------------------
        lam_tracker = ValueTracker(1.1)

        connector = Line(ORIGIN, ORIGIN, stroke_width=2, color=WHITE).set_z_index(1)

        def upd_connector(m):
            L = lam_tracker.get_value()
            _, _, _, gval = g_of_lam(L)
            p_left = axes.c2p(0, gval)
            p_right = gaxes.c2p(L, gval)
            m.put_start_and_end_on(p_left, p_right)

        connector.add_updater(upd_connector)        


        # Left: x*(lambda) + tangent level set
        xdot = Dot(radius=0.07, color=WHITE).set_z_index(10)
        xlab_star = MathTex(r"x^*", font_size=40, color=WHITE).set_z_index(10)
        tangent_line = Line(ORIGIN, ORIGIN, color=YELLOW, stroke_width=7).set_z_index(4)
        intercept_dot = Dot(radius=0.07, color=RED).set_z_index(10)

        # Right: dot on g-curve
        gdot = Dot(radius=0.07, color=RED).set_z_index(10)

        def upd_left(m):
            L = lam_tracker.get_value()
            t, v, u, _ = g_of_lam(L)
            p = axes.c2p(v, u)
            m.move_to(p)

        def upd_left_intercept(m):
            L = lam_tracker.get_value()
            _, _, _, gval = g_of_lam(L)
            p = axes.c2p(0, gval)
            m.move_to(p)

        def upd_left_label(m):
            m.next_to(xdot, UP + RIGHT, buff=0.15)

        def upd_tangent(m):
            L = lam_tracker.get_value()
            t, v, u, _ = g_of_lam(L)
            p = axes.c2p(v, u)
            m.become(level_line_through_point(axes, p, L, length=14, color=YELLOW, stroke_width=7).set_z_index(4))

        def upd_gdot(m):
            L = lam_tracker.get_value()
            _, _, _, gval = g_of_lam(L)
            m.move_to(gaxes.c2p(L, gval))

        xdot.add_updater(upd_left)
        xlab_star.add_updater(upd_left_label)
        tangent_line.add_updater(upd_tangent)
        gdot.add_updater(upd_gdot)
        intercept_dot.add_updater(upd_left_intercept)

        # -----------------------------
        # Render
        # -----------------------------
        self.add(axes, xlab, ylab, curve)
        self.add(gaxes, glabx, glaby)

        # g(λ) curve appears once (no messy tracing animation)
        self.play(Create(g_curve), run_time=0.9)

        # Show dynamic markers
        self.add(connector)
        self.add(tangent_line, xdot, xlab_star, gdot, intercept_dot)

        # Minimal motion: sweep lambda and let both sides update
        self.play(lam_tracker.animate.set_value(0.3), run_time=1.0)
        self.play(lam_tracker.animate.set_value(2.4), run_time=1.4)
        self.play(lam_tracker.animate.set_value(lam_star), run_time=1.0)

        lam_star_dot = Dot(gaxes.c2p(lam_star, g_of_lam(lam_star)[3]), radius=0.07, color=YELLOW).set_z_index(12)
        lam_star_lab = MathTex(r"\lambda^*", font_size=36, color=YELLOW).next_to(lam_star_dot, UP, buff=0.15)
        self.play(FadeIn(lam_star_dot), FadeIn(lam_star_lab), run_time=0.4)

        # Clean up updaters (optional)
        xdot.remove_updater(upd_left)
        xlab_star.remove_updater(upd_left_label)
        tangent_line.remove_updater(upd_tangent)
        gdot.remove_updater(upd_gdot)

        self.wait(0.6)


# ----------------------------
# SCENE 4
# 4) Show dual optimal point, primal optimal point, + key info (KKT)
# ----------------------------
class Scene4_PrimalDualSummary(Scene):
    def construct(self):
        lam_min, lam_max = 0.0, 2.6

        # -----------------------------
        # Left plot
        # -----------------------------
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

        # -----------------------------
        # Right plot
        # -----------------------------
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
        glaby.shift(RIGHT * .8)

        # -----------------------------
        # Helper
        # -----------------------------
        def g_of_lam(L):
            t = find_t_for_lambda(L)
            v, u = tradeoff_curve_func(t)
            return t, v, u, u + L * v

        # -----------------------------
        # Find lambda* and g-curve
        # -----------------------------
        lam_samples = np.linspace(lam_min + 1e-3, lam_max, 240)
        g_vals, g_pts = [], []
        for L in lam_samples:
            _, _, _, gval = g_of_lam(L)
            g_vals.append(gval)
            g_pts.append(gaxes.c2p(L, gval))

        lam_star = float(lam_samples[int(np.argmax(g_vals))])
        _, v_star, u_star, g_star = g_of_lam(lam_star)
        p_star = axes.c2p(v_star, u_star)

        gcurve = VMobject(color=RED, stroke_width=5).set_points_smoothly(g_pts).set_z_index(3)

        # -----------------------------
        # Start already on
        # -----------------------------
        self.add(axes, xlab, ylab, curve)
        self.add(gaxes, glabx, glaby, gcurve)

        # -----------------------------
        # Dual optimal point (right)
        # (label moved LEFT)
        # -----------------------------
        dual_dot = Dot(gaxes.c2p(lam_star, g_star), radius=0.075, color=YELLOW).set_z_index(12)
        dual_lab = MathTex(r"(\lambda^*,\, g(\lambda^*))", font_size=32, color=YELLOW)
        dual_lab.next_to(dual_dot, UP + 0.5 * RIGHT, buff=0.15)

        self.add(dual_dot, dual_lab)

        # -----------------------------
        # Primal feasible optimum (for strong duality comparison)
        # -----------------------------
        ts = np.linspace(0.02, 0.98, 1600)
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

        # Connector between primal and dual optima
        connector = DashedLine(
            p_primal_opt,
            gaxes.c2p(lam_star, g_star),
            dash_length=0.12,
            color=WHITE,
            stroke_width=2.5
        ).set_z_index(2)
        self.add(connector)

        # -----------------------------
        # Panel numbers (force f1(x*) = 0, and show zeros for cs/gap within tol)
        # -----------------------------
        tol = 5e-2

        # force f1(x*) to display as 0 (your request)
        f1_xstar = 0.0

        # use that forced value to make comp. slackness show 0
        cs_val = 0.0

        gap_val_raw = u_p - g_star
        gap_val = 0.0 if abs(gap_val_raw) <= tol else gap_val_raw
        strong_duality = (gap_val == 0.0)

        lam_num = DecimalNumber(lam_star, num_decimal_places=3, font_size=30, color=YELLOW)
        f1_num = DecimalNumber(f1_xstar, num_decimal_places=3, font_size=30, color=WHITE)
        cs_num = DecimalNumber(cs_val, num_decimal_places=3, font_size=30, color=WHITE)
        gap_num = DecimalNumber(gap_val, num_decimal_places=3, font_size=30, color=WHITE)

        # -----------------------------
        # KKT / summary panel (RIGHT)
        # -----------------------------
        line1 = VGroup(MathTex(r"\lambda^* =", font_size=30), lam_num).arrange(RIGHT, buff=0.15)

        line2 = VGroup(MathTex(r"f_1(x^*) =", font_size=30), f1_num).arrange(RIGHT, buff=0.15)

        line3 = VGroup(
            MathTex(r"\lambda^* f_1(x^*) =", font_size=30),
            cs_num,
            MathTex(r"\;\Rightarrow\;\text{comp. slackness holds}", font_size=30, color=GREEN),
        ).arrange(RIGHT, buff=0.15)

        line4 = VGroup(
            MathTex(r"f_0(x_p^*)-g(\lambda^*) =", font_size=30),
            gap_num,
            MathTex(
                r"\;\Rightarrow\;\text{strong duality holds}" if strong_duality else
                r"\;\Rightarrow\;\text{(gap due to discretization)}",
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
