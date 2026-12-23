"""Run with the upstream example checkout on its own environment path."""

from pathlib import Path
import subprocess
import sys

PIN = "1ec05fb890b0b1f2cba1d930908d88d4cc9e22e7"


def export(root, folder):
    if subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip() != PIN or subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=root
    ):
        raise ValueError("need a clean hybrid-aif checkout at " + PIN)
    sys.path[:0] = [str(root / "src"), str(root / "examples")]
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import equinox as eqx
    import numpy as np
    from hybrid_aif import Categorical
    from hybrid_aif.objectives import total
    import survey_world as wd
    import survey_model as sm
    import survey_scheduler as ss
    import switching_filter as sf

    folder.mkdir(parents=True, exist_ok=True)
    arrays = dict(pin=PIN)
    for k in (8, 16):
        for info in (False, True):
            sys_b, params = sf.make_agent(k=k, epistemic=info)
            policies = sys_b.policies(params)
            tree = sys_b.score_policies(params, params.initial_state_prior, policies)
            arrays[f"boat{k}_{int(info)}"] = np.asarray(total(tree).midpoint)
            arrays["boat"] = np.asarray(policies)[..., -1]
    print("boat", arrays["boat"].shape, flush=True)
    grid, centres = sm.field_grid()
    agent, base = ss.scheduler(
        grid, centres, readings=True, durations=True, policy_len=3
    )
    engine = agent.compiled()
    zones = ss.cell_zones(centres)
    arrays.update(
        cells=centres,
        options=ss.OPTION_NAMES,
        sites=sm.charge_sites(),
        approach=ss.survey_travel(centres)[1],
        rover=agent.policies(base)[..., 0],
        travel=jnp.exp(base.transition["visit"].log_probs),
        counts=base.parameters["energy_table"].concentration,
        terminal=base.terminal_targets["energy"].log_probs,
        readings=base.readings["map"],
    )
    cases = []

    def point(n, i):
        return Categorical(logits=jnp.log(jnp.clip(jnp.eye(n)[i], 1e-6)))

    for xy in wd.STARTS:
        cell = np.argmin(np.linalg.norm(centres - xy, axis=1))
        for band in (1, 3, 7):
            for known in (False, True):
                field = (
                    base.parameters["field"].concentration
                    + 10 * known * jnp.array(zones == zones[cell])[None, :]
                )
                params = eqx.tree_at(
                    lambda p: p.parameters["field"].concentration, base, field
                )
                prior = dict(
                    params.initial_state_prior,
                    visit=point(len(centres), cell),
                    energy=point(sm.N_BANDS, band),
                )
                _, tree = engine.infer_policies(params, prior)
                i = len(cases)
                arrays[f"field{i}"] = field
                arrays[f"native{i}"] = total(tree).midpoint
                cases.append((cell, band, int(known)))
    arrays["cases"] = cases
    np.savez_compressed(folder / "reference.npz", **arrays)
    print("rover", len(cases), arrays["rover"].shape)


if __name__ == "__main__":
    export(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
