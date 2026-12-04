"""Write examples/example_case.json: 3 simulated views (120/180/240 deg), one ball missing and one false
detection per view, 0.5 px noise, with the true pose stored under "truth" (the solver ignores it)."""
import os
from micromate_reg import cli

here = os.path.dirname(os.path.abspath(__file__))
cli.main(["simulate", os.path.join(here, "example_case.json"), "--drop", "1", "--extra", "1",
          "--full-rotation", "--seed", "7"])
