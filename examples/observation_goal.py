"""Prefer a predicted observation using a named edge of a planning model."""

from cffg import Engine, build_gridworld, compile_template, goals


def main():
    model, arrays = build_gridworld(k=3, start=1, steps=1, acc=1.0, utility=0)
    position = goals.var("pos", labels={"left": 0, "middle": 1, "right": 2})
    plan, points = goals.lower(
        model, arrays,
        bindings={"pos": "x1"},
        goals={"destination": position.prefer_values({"right": 3.0}, otherwise=0.0)},
    )
    engine = Engine(compile_template(plan, arrays=points))
    state = engine.run(engine.init_state(), 100, tol=1e-5).require_converged()
    print("Action posterior (left, stay, right)", engine.marginals(state)["u1"])


if __name__ == "__main__":
    main()
