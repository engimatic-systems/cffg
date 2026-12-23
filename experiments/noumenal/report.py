"""Assemble inspectable data, a self-contained mobile field report and raw inputs."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = ["sensors", "banks", "boat", "rover", "robot", "rescue", "holdout"]


def verify(d):
    assert len(d["banks"]["rows"]) == 15
    for k, row in enumerate(d["banks"]["rows"], 2):
        assert row["k"] == k
        errors = abs(np.array(row["predictions"]) - d["banks"]["exact"])
        np.testing.assert_allclose(errors.mean((0, 1)), row["mae"], atol=0)
    assert len(d["rover"]["cases"]) == 12 and len(d["robot"]["rows"]) == 3
    assert len(d["boat"]["runs"]["mixed"]) == 32
    for name in ("rescue", "holdout"):
        sample = d[name]
        assert len(sample["target"]) == sample["n"] == 2000
        for r in sample["runs"].values():
            miss = abs(np.asarray(r["aim"]) - sample["target"])
            np.testing.assert_allclose(miss, r["miss"])
            np.testing.assert_array_equal(miss <= 0.45, r["success"])
            np.testing.assert_allclose(np.mean(miss <= 0.45), r["within"])
            np.testing.assert_allclose(np.mean(miss), r["mae"])


def records():
    def item(key, title, story, hidden, sense, action, measure, scope, body):
        return dict(
            id=key,
            title=title,
            story=story,
            hidden=hidden,
            observes=sense,
            acts=action,
            measure=measure,
            scope=scope,
            interpretation=body,
        )

    return [
        item(
            "rescue",
            "Which gate should the launch cover?",
            "A rescue launch has one chance to throw a line to a drifting float. A beacon flashes before the fog closes in. A noisy radio fix arrives later. Choose a gate and aim within 45 cm of the float.",
            "West or east gate at −3 or +3 m. Initial scatter SD 35 cm. A hidden current then shifts the float by ±50 cm.",
            "A camera score in 29 telemetry bins. Then a signed position fix with SD 2.1 m, taken before the drift.",
            "West or east gate plus a continuous trim of ±90 cm. One throw, no second attempt.",
            "Catch rate and absolute miss in metres",
            "Joint trial",
            "On this model, keeping both gate histories per current reduced average miss. The paired capture interval still includes zero. The simpler fixed aim was competitive. The two selected replays show opposite outcomes.",
        ),
        item(
            "sensors",
            "Can the camera forget its old harbor?",
            "At the training harbor, nine in ten beacons were east. Here only one in ten is east. A pilot wants to use the old camera without importing its expectations.",
            "Gate identity. In a second task the hidden position is continuous with unit variance.",
            "Stripe contrast with mean ±0.75 and unit noise, plus a nuisance channel. The position head sees two nonlinear features of a noisy fix.",
            "Send one likelihood to a binary DATA event or a Gaussian identity observation. Neither sensor steers.",
            "Log loss in nats and position RMSE",
            "Recognition · D22",
            "A posterior includes its training prior. Divide it out once, then apply the live prior. The result depends on calibration and unchanged sensor physics. The training image density is still needed for absolute evidence.",
        ),
        item(
            "banks",
            "What does an extra history buy?",
            "A survey boat records twelve fixes. The tide unexpectedly reverses twice. Its logbook has room for only K candidate histories across the two currents.",
            "Signed position and one of two current directions, with modeled persistence 99.75%. The actual flips occur after four and eight moves.",
            "One noisy position fix per tick, SD 0.30. The filter knows the previous command and never receives the flip schedule.",
            "A fixed script of anchor, drift and run. K sets total storage. No action is selected by the filter.",
            "Posterior error against enumeration and elapsed time",
            "Mixture reduction · D23",
            "More histories reproduce the model more closely. They cannot correct a bad tide model. Runnalls bounds local forward KL. A late observation may raise or lower the evidence score after compression.",
        ),
        item(
            "boat",
            "Can a boat divert to a rescue buoy?",
            "The original boat must hold station at zero. Now move the buoy to +3 and reverse the tide halfway through an eight-step approach. Can the pilot balance steering effort and drift?",
            "Position and hidden west or east tide. Each maneuver changes inertia, drift and disturbance.",
            "One fix per tick, SD 0.30. The pilot knows its last maneuver and thrust. It learns about the forced reversal through fixes.",
            "27 three-step maneuver sequences. Add a shared thrust from −0.8 to +0.8 over the forecast. Execute the first step and replan.",
            "Final distance in model units and sum of squared thrust",
            "Mixed search · D24",
            "Both active controls beat disabled thrust here. Finer settings saved effort but did not reduce mean miss relative to three settings. The field controller keeps one Gaussian per tide. Its world changes faster than assumed.",
        ),
        item(
            "rover",
            "Will the rover reach the sampling point?",
            "A solar rover chooses a survey region or a charging site. It then has 24 motor ticks to reach a point on a straight approach across ground with uncertain traction.",
            "16 × 16 cells, eight battery bands, three terrain classes. The extension draws full or 75% traction per approach.",
            "A near-point belief over the starting cell and charge band, plus local terrain counts. No traction readout or steering feedback during travel.",
            "Three options chosen from four sectors and three chargers. Drive from 0 to 1 on the first leg. Heading is already aligned.",
            "Arrival within 0.375 map units, one cell side",
            "Mixed search · D24",
            "The scheduler values learning and battery survival. The extension adds an arrival score with a drive cost. A separate distance controller is competitive. Battery transitions stay frozen while speed changes, so this cannot establish mission endurance.",
        ),
        item(
            "robot",
            "When should an actuator shift gear?",
            "A two-state carriage moves a load toward a requested position. An operator overrides commands and a reading goes missing. The controller must plan again using what actually happened.",
            "Position and velocity with coupled process noise. Two possible sensor biases and two terminal calibrations. Motor coefficients are learned.",
            "Target, second-step command limits, applied drive, and a noisy position or a missing value. The original replay restarts with a decision pending.",
            "Two drives in [−0.65, 0.65] then [−0.60, 0.35]. The extension permits unit or 1.7× gearing on each step.",
            "Predictive miss and probability within 0.5 position units",
            "Mixed search · D24",
            "The extension tests gear choices from three learned snapshots. It samples the same model used for prediction. The benefit is mainly from allowing boost. A coarse two-gear policy is very close to the refined one.",
        ),
    ]


def build(folder, dest):
    dest.mkdir(parents=True, exist_ok=True)
    paths = [folder / (key + ".json") for key in FILES] + [
        folder / "reference.npz",
        HERE / "promotion.txt",
    ]
    d = {k: json.loads(p.read_text()) for k, p in zip(FILES, paths)}
    verify(d)
    # Full histories remain in the archive. Keep all outcomes and a few explanatory states inline.
    for name in ("rescue", "holdout"):
        for r in d[name]["runs"].values():
            for field in ("weights", "locations", "variances", "mean"):
                r.pop(field)
    payload = dict(
        records=records(),
        measurements=d,
        hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    raw = json.dumps(
        payload, allow_nan=False, separators=(",", ":"), ensure_ascii=False
    )
    (dest / "evidence.json").write_text(raw + "\n")
    draft = (HERE / "promotion.txt").read_text()
    assert len(draft.splitlines()) == 40
    (dest / "promotion.txt").write_text(draft)
    with ZipFile(dest / "measurements.zip", "w", compression=ZIP_DEFLATED) as out:
        for p in paths:
            out.write(p, p.name)
    html = (
        (HERE / "report.html")
        .read_text()
        .replace("[[STYLE]]", (HERE / "report.css").read_text())
    )
    html = html.replace("[[SCRIPT]]", (HERE / "report.js").read_text()).replace(
        "[[DATA]]", raw.replace("</", "<\\/")
    )
    (dest / "index.html").write_text(html)
    print(dest / "index.html")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
